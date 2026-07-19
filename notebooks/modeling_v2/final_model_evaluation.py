"""Final refit, threshold revalidation, and one-time sealed-Test evaluation.

The selected model family, features, hyperparameters, ensemble weights, and
calibration method are treated as frozen.  The base ensemble is refitted on
model-selection plus calibration rows, while threshold-validation remains
independent for policy re-estimation.  Sealed Test rows are loaded only by the
explicitly gated ``run_sealed_test_once`` function.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from baseline_cv import RANDOM_STATE, TARGET_COL, sha256_file
from group_cv_feature_selection import BASE_FEATURES
from hyperparameter_tuning import load_best_params
from probability_calibration import (
    fit_fixed_ensemble,
    load_calibrated_ensemble,
)
from roc_ensemble import load_ensemble_selection
from threshold_policy_analysis import (
    DEFAULT_TOP_K_RATES,
    evaluate_threshold,
    exact_threshold_curve,
    threshold_candidate_table,
    top_k_analysis,
)


FINAL_REFIT_VERSION = "v1_final_refit_raw_threshold_revalidation"
TEST_UNLOCK_PHRASE = "UNSEAL_TEST_ONCE"


def _row_id_hash(row_ids: pd.Series | np.ndarray) -> str:
    values = np.sort(np.asarray(row_ids, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(payload: object) -> str:
    text = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"필수 JSON 파일이 없습니다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_row_ids(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"partition 파일이 없습니다: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != ["row_id"]:
        raise ValueError(f"partition 파일 형식이 잘못되었습니다: {path}")
    return frame["row_id"].to_numpy(dtype=np.int64)


def _probability_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    probability = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-6,
        1 - 1e-6,
    )
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability)),
    }


def load_final_refit_partitions(
    development: pd.DataFrame,
    partition_output_dir: Path,
    calibration_output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load expanded-fit and threshold rows while keeping Test sealed."""
    required = {"_row_id", TARGET_COL, *BASE_FEATURES}
    missing = sorted(required.difference(development.columns))
    if missing:
        raise ValueError(f"Development 필수 컬럼 누락: {missing}")

    partition_manifest = _load_json(
        partition_output_dir / "stage_partition_manifest.json"
    )
    current_development_hash = _row_id_hash(development["_row_id"])
    if (
        partition_manifest.get("development_row_id_sha256")
        != current_development_hash
    ):
        raise RuntimeError("01 partition과 현재 Development가 다릅니다.")

    selection_ids = _load_row_ids(
        partition_output_dir / "model_selection_indices.csv"
    )
    calibration_ids = _load_row_ids(
        partition_output_dir / "calibration_indices_RESERVED.csv"
    )
    threshold_ids = _load_row_ids(
        partition_output_dir / "threshold_indices_RESERVED.csv"
    )
    id_sets = {
        "model_selection": set(map(int, selection_ids)),
        "calibration": set(map(int, calibration_ids)),
        "threshold_validation": set(map(int, threshold_ids)),
    }
    names = list(id_sets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            if id_sets[left] & id_sets[right]:
                raise RuntimeError(f"{left}/{right} partition 행이 겹칩니다.")
    development_ids = set(
        map(int, development["_row_id"].to_numpy(dtype=np.int64))
    )
    if set.union(*id_sets.values()) != development_ids:
        raise RuntimeError("01 partition이 Development 전체를 정확히 덮지 않습니다.")

    calibration_selection_path = (
        calibration_output_dir / "calibration_selection.json"
    )
    calibration_selection = _load_json(calibration_selection_path)
    selected_method = calibration_selection.get("selected_method")
    if selected_method != "raw":
        raise RuntimeError(
            "현재 최종 재학습 설계는 07에서 raw가 선택된 경우만 안전하게 "
            "지원합니다. 보정 모델이 선택됐다면 독립 calibration partition을 "
            "유지하는 별도 설계가 필요합니다."
        )

    expanded_ids = np.concatenate([selection_ids, calibration_ids])
    expanded_training = development[
        development["_row_id"].isin(expanded_ids)
    ].copy()
    threshold_validation = development[
        development["_row_id"].isin(threshold_ids)
    ].copy()
    report = pd.DataFrame(
        [
            {
                "partition": "model_selection",
                "rows": int(len(selection_ids)),
                "final_usage": "expanded base-model fit",
                "labels_used": True,
            },
            {
                "partition": "calibration",
                "rows": int(len(calibration_ids)),
                "final_usage": "expanded base-model fit; raw method frozen",
                "labels_used": True,
            },
            {
                "partition": "expanded_training",
                "rows": int(len(expanded_training)),
                "final_usage": "final three-model refit",
                "labels_used": True,
            },
            {
                "partition": "threshold_validation",
                "rows": int(len(threshold_validation)),
                "final_usage": "independent threshold revalidation",
                "labels_used": True,
            },
            {
                "partition": "sealed_Test",
                "rows": np.nan,
                "final_usage": "NOT LOADED / NOT USED",
                "labels_used": False,
            },
        ]
    )
    metadata = {
        "model_selection_rows": int(len(selection_ids)),
        "calibration_rows": int(len(calibration_ids)),
        "expanded_training_rows": int(len(expanded_training)),
        "threshold_rows": int(len(threshold_validation)),
        "development_row_id_sha256": current_development_hash,
        "model_selection_row_id_sha256": _row_id_hash(selection_ids),
        "calibration_row_id_sha256": _row_id_hash(calibration_ids),
        "expanded_training_row_id_sha256": _row_id_hash(expanded_ids),
        "threshold_row_id_sha256": _row_id_hash(threshold_ids),
        "calibration_selection_sha256": _file_hash(
            calibration_selection_path
        ),
        "calibration_method": selected_method,
    }
    return expanded_training, threshold_validation, report, metadata


def _final_refit_signature(
    partition_metadata: dict,
    tuning_output_dir: Path,
    ensemble_output_dir: Path,
    calibration_output_dir: Path,
    final_policy: str,
    top_k_rates: tuple[float, ...],
    random_state: int,
) -> tuple[str, dict]:
    source_paths = {
        "best_params": tuning_output_dir / "best_params.json",
        "ensemble_selection": ensemble_output_dir / "ensemble_selection.json",
        "calibration_selection": (
            calibration_output_dir / "calibration_selection.json"
        ),
    }
    source_hashes = {
        name: _file_hash(path) for name, path in source_paths.items()
    }
    payload = {
        "version": FINAL_REFIT_VERSION,
        "expanded_training_row_id_sha256": partition_metadata[
            "expanded_training_row_id_sha256"
        ],
        "threshold_row_id_sha256": partition_metadata[
            "threshold_row_id_sha256"
        ],
        "calibration_method": partition_metadata["calibration_method"],
        "source_hashes": source_hashes,
        "final_policy": final_policy,
        "top_k_rates": list(top_k_rates),
        "random_state": int(random_state),
    }
    return _json_hash(payload), payload


def run_final_refit_validation(
    expanded_training: pd.DataFrame,
    threshold_validation: pd.DataFrame,
    partition_metadata: dict,
    tuning_output_dir: Path,
    ensemble_output_dir: Path,
    calibration_output_dir: Path,
    output_dir: Path,
    final_policy: str = "recall_at_least_80",
    top_k_rates: Iterable[float] = DEFAULT_TOP_K_RATES,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    """Refit the frozen ensemble and re-estimate policy on threshold rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    top_k_rates = tuple(float(rate) for rate in top_k_rates)
    signature, signature_payload = _final_refit_signature(
        partition_metadata,
        tuning_output_dir,
        ensemble_output_dir,
        calibration_output_dir,
        final_policy,
        top_k_rates,
        random_state,
    )
    manifest_path = output_dir / "final_refit_manifest.json"
    complete_paths = [
        output_dir / "final_refit_ensemble.joblib",
        output_dir / "final_refit_metrics.csv",
        output_dir / "final_threshold_candidates.csv",
        output_dir / "final_top_k_analysis.csv",
        output_dir / "final_policy.json",
        output_dir / "final_refit_timing.csv",
        manifest_path,
    ]
    if resume and all(path.exists() for path in complete_paths):
        existing_manifest = _load_json(manifest_path)
        if existing_manifest.get("run_signature") != signature:
            raise RuntimeError(
                "기존 final-refit 결과와 현재 입력/설정이 다릅니다. "
                "기존 결과를 보관한 뒤 FINAL_OUTPUT_DIR을 명시적으로 정리하거나 "
                "resume=False로 다시 실행하세요."
            )
        if callback:
            callback("final_refit_resume", {"output_dir": str(output_dir)})
        return pd.read_csv(output_dir / "final_threshold_candidates.csv")

    calibration_selection = _load_json(
        calibration_output_dir / "calibration_selection.json"
    )
    if calibration_selection.get("selected_method") != "raw":
        raise RuntimeError("최종 재학습 전에 calibration method가 raw인지 확인하세요.")
    ensemble_selection = load_ensemble_selection(ensemble_output_dir)
    best_params = load_best_params(tuning_output_dir)
    weights = {
        "CatBoost": float(ensemble_selection["catboost_weight"]),
        "LightGBM": float(ensemble_selection["lightgbm_weight"]),
        "XGBoost": float(ensemble_selection["xgboost_weight"]),
    }
    expected_weights = calibration_selection.get("base_weights", {})
    for model_name, weight in weights.items():
        if not np.isclose(weight, float(expected_weights[model_name])):
            raise RuntimeError(
                f"06/07 {model_name} 가중치가 달라 최종 재학습을 중단합니다."
            )

    if callback:
        callback(
            "final_refit_start",
            {
                "training_rows": int(len(expanded_training)),
                "threshold_rows": int(len(threshold_validation)),
                "weights": weights,
            },
        )
    start = time.perf_counter()
    bundle, timing = fit_fixed_ensemble(
        expanded_training,
        best_params,
        catboost_weight=weights["CatBoost"],
        lightgbm_weight=weights["LightGBM"],
        xgboost_weight=weights["XGBoost"],
        random_state=random_state,
    )
    bundle.calibration_method = "raw"
    bundle.calibrator = None
    refit_seconds = time.perf_counter() - start

    X_threshold = threshold_validation[BASE_FEATURES].reset_index(drop=True)
    y_threshold = threshold_validation[TARGET_COL].astype(int).reset_index(drop=True)
    final_probability = bundle.predict_probability(X_threshold)
    old_bundle = load_calibrated_ensemble(calibration_output_dir)
    previous_probability = old_bundle.predict_probability(X_threshold)

    previous_metrics = _probability_metrics(y_threshold, previous_probability)
    final_metrics = _probability_metrics(y_threshold, final_probability)
    model_selection_rows = int(partition_metadata["model_selection_rows"])
    metrics = pd.DataFrame(
        [
            {
                "artifact": "stage07_model_selection_only",
                "training_rows": model_selection_rows,
                **previous_metrics,
            },
            {
                "artifact": "final_refit_selection_plus_calibration",
                "training_rows": int(len(expanded_training)),
                **final_metrics,
            },
        ]
    )
    for metric in ["roc_auc", "pr_auc", "brier_score", "log_loss"]:
        metrics[f"delta_vs_stage07_{metric}"] = (
            metrics[metric] - previous_metrics[metric]
        )

    curve = exact_threshold_curve(y_threshold, final_probability)
    candidates = threshold_candidate_table(
        y_threshold,
        final_probability,
        curve,
    )
    policy_rows = candidates[candidates["policy"].eq(final_policy)]
    if policy_rows.empty:
        raise RuntimeError(f"최종 threshold 정책을 찾지 못했습니다: {final_policy}")
    policy_row = policy_rows.iloc[0]
    top_k = top_k_analysis(y_threshold, final_probability, top_k_rates)

    artifact_path = output_dir / "final_refit_ensemble.joblib"
    joblib.dump(bundle, artifact_path)
    metrics.to_csv(output_dir / "final_refit_metrics.csv", index=False)
    candidates.to_csv(
        output_dir / "final_threshold_candidates.csv",
        index=False,
    )
    top_k.to_csv(output_dir / "final_top_k_analysis.csv", index=False)
    timing_row = {
        **timing,
        "wall_clock_refit_seconds": float(refit_seconds),
        "training_rows": int(len(expanded_training)),
        "threshold_rows": int(len(threshold_validation)),
    }
    pd.DataFrame([timing_row]).to_csv(
        output_dir / "final_refit_timing.csv",
        index=False,
    )
    policy = {
        "status": "FROZEN_FOR_ONE_TIME_TEST",
        "policy": final_policy,
        "threshold": float(policy_row["threshold"]),
        "threshold_validation_metrics": {
            key: float(policy_row[key])
            for key in [
                "selection_rate",
                "accuracy",
                "precision",
                "recall",
                "specificity",
                "f1",
                "f2",
                "tn",
                "fp",
                "fn",
                "tp",
            ]
        },
        "calibration_method": "raw",
        "note": (
            "Policy was re-estimated once on the reserved threshold-validation "
            "partition after the frozen final refit. Do not change it after "
            "opening Test."
        ),
    }
    (output_dir / "final_policy.json").write_text(
        json.dumps(policy, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        **signature_payload,
        "run_signature": signature,
        "created_at": datetime.now().astimezone().isoformat(),
        "training_rows": int(len(expanded_training)),
        "threshold_rows": int(len(threshold_validation)),
        "feature_names": list(BASE_FEATURES),
        "weights": weights,
        "final_artifact": artifact_path.name,
        "final_artifact_sha256": _file_hash(artifact_path),
        "test_policy": (
            "SEALED: Test may be opened once only after reviewing this manifest, "
            "final_refit_metrics.csv, and final_policy.json."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if callback:
        callback(
            "final_refit_complete",
            {
                **final_metrics,
                "policy": final_policy,
                "threshold": float(policy_row["threshold"]),
                "precision": float(policy_row["precision"]),
                "recall": float(policy_row["recall"]),
                "training_rows": int(len(expanded_training)),
                "refit_seconds": float(refit_seconds),
            },
        )
    return candidates


def sealed_test_status(output_dir: Path) -> dict:
    """Return status without loading raw data or sealed row IDs."""
    metrics_path = output_dir / "sealed_test_metrics.csv"
    manifest_path = output_dir / "sealed_test_manifest.json"
    top_k_path = output_dir / "sealed_test_top_k.csv"
    existing_count = sum(
        path.exists() for path in [metrics_path, manifest_path, top_k_path]
    )
    return {
        "evaluated": existing_count == 3,
        "incomplete": 0 < existing_count < 3,
        "metrics_path": str(metrics_path),
        "manifest_path": str(manifest_path),
        "top_k_path": str(top_k_path),
    }


def run_sealed_test_once(
    data_path: Path,
    partition_output_dir: Path,
    final_output_dir: Path,
    confirmation: str,
    top_k_rates: Iterable[float] = DEFAULT_TOP_K_RATES,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    """Evaluate the frozen artifact once; never use this result for retuning."""
    top_k_rates = tuple(float(rate) for rate in top_k_rates)
    if confirmation != TEST_UNLOCK_PHRASE:
        raise PermissionError(
            f"Test 봉인 해제 문구가 필요합니다: {TEST_UNLOCK_PHRASE}"
        )
    status = sealed_test_status(final_output_dir)
    if status["evaluated"]:
        if callback:
            callback("sealed_test_already_evaluated", status)
        return pd.read_csv(final_output_dir / "sealed_test_metrics.csv")
    if status["incomplete"]:
        raise RuntimeError(
            "이전 Test 평가가 중간에 중단된 흔적이 있습니다. 자동 재평가하지 "
            "않습니다. 저장된 파일 상태를 먼저 점검하세요."
        )

    final_manifest_path = final_output_dir / "final_refit_manifest.json"
    final_policy_path = final_output_dir / "final_policy.json"
    artifact_path = final_output_dir / "final_refit_ensemble.joblib"
    for path in [final_manifest_path, final_policy_path, artifact_path]:
        if not path.exists():
            raise FileNotFoundError(f"최종 재학습 산출물이 없습니다: {path}")
    final_manifest = _load_json(final_manifest_path)
    final_policy = _load_json(final_policy_path)
    if final_policy.get("status") != "FROZEN_FOR_ONE_TIME_TEST":
        raise RuntimeError("최종 threshold 정책이 Test 평가용으로 고정되지 않았습니다.")
    if final_manifest.get("final_artifact_sha256") != _file_hash(artifact_path):
        raise RuntimeError("최종 artifact 해시가 manifest와 다릅니다.")
    expected_top_k_rates = tuple(
        float(rate) for rate in final_manifest["top_k_rates"]
    )
    if (
        len(top_k_rates) != len(expected_top_k_rates)
        or not np.allclose(top_k_rates, expected_top_k_rates)
    ):
        raise RuntimeError(
            "Test 평가용 Top-k 비율이 최종 재학습 manifest와 다릅니다."
        )

    split_manifest = _load_json(partition_output_dir / "split_manifest.json")
    current_data_hash = sha256_file(data_path)
    if split_manifest.get("data_sha256") != current_data_hash:
        raise RuntimeError("01 분할 당시 데이터와 현재 원본 데이터가 다릅니다.")
    raw = pd.read_csv(data_path)
    if len(raw) != int(split_manifest["row_count"]):
        raise RuntimeError("원본 데이터 행 수가 01 split manifest와 다릅니다.")
    test_ids = _load_row_ids(
        partition_output_dir / "test_indices_SEALED.csv"
    )
    development_ids = _load_row_ids(
        partition_output_dir / "development_indices.csv"
    )
    if set(map(int, test_ids)) & set(map(int, development_ids)):
        raise RuntimeError("Development/Test 행이 겹칩니다.")
    if len(test_ids) + len(development_ids) != len(raw):
        raise RuntimeError("Development/Test가 원본 전체를 정확히 덮지 않습니다.")
    if len(test_ids) != int(split_manifest["test_rows"]):
        raise RuntimeError("Test 행 수가 split manifest와 다릅니다.")

    test = raw.iloc[test_ids].copy()
    required = {TARGET_COL, *BASE_FEATURES}
    missing = sorted(required.difference(test.columns))
    if missing:
        raise ValueError(f"Test 필수 컬럼 누락: {missing}")
    X_test = test[BASE_FEATURES].reset_index(drop=True)
    y_test = test[TARGET_COL].astype(int).reset_index(drop=True)
    bundle = joblib.load(artifact_path)
    probabilities = bundle.predict_probability(X_test)
    probability_metrics = _probability_metrics(y_test, probabilities)
    fixed_threshold = float(final_policy["threshold"])
    threshold_metrics = evaluate_threshold(
        y_test,
        probabilities,
        fixed_threshold,
    )
    metrics = pd.DataFrame(
        [
            {
                "rows": int(len(test)),
                "positive_rate": float(y_test.mean()),
                "policy": final_policy["policy"],
                **probability_metrics,
                **threshold_metrics,
            }
        ]
    )
    test_top_k = top_k_analysis(y_test, probabilities, top_k_rates)
    metrics.to_csv(final_output_dir / "sealed_test_metrics.csv", index=False)
    test_top_k.to_csv(
        final_output_dir / "sealed_test_top_k.csv",
        index=False,
    )
    test_manifest = {
        "evaluated_at": datetime.now().astimezone().isoformat(),
        "rows": int(len(test)),
        "test_row_id_sha256": _row_id_hash(test_ids),
        "source_data_sha256": current_data_hash,
        "final_refit_manifest_sha256": _file_hash(final_manifest_path),
        "final_artifact_sha256": _file_hash(artifact_path),
        "final_policy_sha256": _file_hash(final_policy_path),
        "policy": final_policy["policy"],
        "threshold": fixed_threshold,
        "rule": (
            "This is the one-time final estimate. Do not use Test metrics, "
            "subgroups, or errors for model, feature, parameter, calibration, "
            "threshold, or Top-k retuning."
        ),
    }
    (final_output_dir / "sealed_test_manifest.json").write_text(
        json.dumps(test_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if callback:
        callback(
            "sealed_test_complete",
            {
                **probability_metrics,
                "threshold": fixed_threshold,
                "precision": float(threshold_metrics["precision"]),
                "recall": float(threshold_metrics["recall"]),
                "f1": float(threshold_metrics["f1"]),
            },
        )
    return metrics
