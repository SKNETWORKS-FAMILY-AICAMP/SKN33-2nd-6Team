"""Stage 08 threshold, Top-k, ROI, and age-effect analysis.

Only the reserved threshold-validation partition is evaluated. The calibrated
ensemble fitted in stage 07 is treated as fixed. Sealed Test rows are not
loaded or accepted by this module.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from baseline_cv import RANDOM_STATE
from group_cv_feature_selection import BASE_FEATURES
from probability_calibration import load_calibrated_ensemble


THRESHOLD_VERSION = "v2_roc_auc_model_threshold_topk_roi_age"
DEFAULT_TOP_K_RATES = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
DEFAULT_ROI_SCENARIOS = [
    {
        "scenario": "conservative",
        "contact_cost": 10.0,
        "incentive_cost_per_saved": 50.0,
        "retention_success_rate": 0.10,
        "retained_customer_value": 300.0,
    },
    {
        "scenario": "base",
        "contact_cost": 10.0,
        "incentive_cost_per_saved": 50.0,
        "retention_success_rate": 0.20,
        "retained_customer_value": 500.0,
    },
    {
        "scenario": "optimistic",
        "contact_cost": 10.0,
        "incentive_cost_per_saved": 50.0,
        "retention_success_rate": 0.30,
        "retained_customer_value": 700.0,
    },
]
AGE_BINS = [17, 29, 39, 49, 59, 69, np.inf]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70+"]


def _row_id_hash(row_ids: pd.Series | np.ndarray) -> str:
    values = np.sort(np.asarray(row_ids, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _json_hash(payload: object) -> str:
    text = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_row_ids(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"partition 파일이 없습니다: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != ["row_id"]:
        raise ValueError(f"partition 파일 형식이 잘못되었습니다: {path}")
    return frame["row_id"].to_numpy(dtype=np.int64)


def load_threshold_partition(
    development: pd.DataFrame,
    partition_output_dir: Path,
    calibration_output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    required = {"_row_id", "Exited", *BASE_FEATURES}
    missing = sorted(required.difference(development.columns))
    if missing:
        raise ValueError(f"Development 필수 컬럼 누락: {missing}")

    threshold_ids = _load_row_ids(
        partition_output_dir / "threshold_indices_RESERVED.csv"
    )
    selection_ids = _load_row_ids(
        partition_output_dir / "model_selection_indices.csv"
    )
    calibration_ids = _load_row_ids(
        partition_output_dir / "calibration_indices_RESERVED.csv"
    )
    test_manifest_path = (
        calibration_output_dir / "run_manifest.json"
    )
    selection_path = (
        calibration_output_dir / "calibration_selection.json"
    )
    artifact_path = (
        calibration_output_dir / "calibrated_ensemble.joblib"
    )
    for path in [test_manifest_path, selection_path, artifact_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"07 완료 산출물이 없습니다: {path}"
            )
    calibration_manifest = json.loads(
        test_manifest_path.read_text(encoding="utf-8")
    )
    expected_threshold_hash = calibration_manifest.get(
        "threshold_row_id_sha256"
    )
    current_threshold_hash = _row_id_hash(threshold_ids)
    if expected_threshold_hash != current_threshold_hash:
        raise RuntimeError(
            "07이 봉인한 threshold partition과 현재 파일이 다릅니다."
        )

    id_sets = {
        "model_selection": set(map(int, selection_ids)),
        "calibration": set(map(int, calibration_ids)),
        "threshold": set(map(int, threshold_ids)),
    }
    if id_sets["model_selection"] & id_sets["calibration"]:
        raise RuntimeError("model-selection/calibration 행이 겹칩니다.")
    if id_sets["model_selection"] & id_sets["threshold"]:
        raise RuntimeError("model-selection/threshold 행이 겹칩니다.")
    if id_sets["calibration"] & id_sets["threshold"]:
        raise RuntimeError("calibration/threshold 행이 겹칩니다.")
    development_ids = set(
        map(int, development["_row_id"].to_numpy(dtype=np.int64))
    )
    if set.union(*id_sets.values()) != development_ids:
        raise RuntimeError("01 partition이 Development 전체를 덮지 않습니다.")

    threshold = development[
        development["_row_id"].isin(threshold_ids)
    ].copy()
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    report = pd.DataFrame(
        [
            {
                "partition": "model_selection",
                "rows": int(len(selection_ids)),
                "stage_08_usage": "fixed base model already fitted",
                "labels_used_now": False,
            },
            {
                "partition": "calibration",
                "rows": int(len(calibration_ids)),
                "stage_08_usage": "fixed calibrator already fitted",
                "labels_used_now": False,
            },
            {
                "partition": "threshold_validation",
                "rows": int(len(threshold)),
                "stage_08_usage": "policy selection and explanation",
                "labels_used_now": True,
            },
            {
                "partition": "sealed_Test",
                "rows": np.nan,
                "stage_08_usage": "NOT LOADED / NOT USED",
                "labels_used_now": False,
            },
        ]
    )
    metadata = {
        "threshold_row_id_sha256": current_threshold_hash,
        "calibration_manifest": calibration_manifest,
        "calibration_manifest_sha256": _json_hash(
            calibration_manifest
        ),
        "calibration_selection": selection,
        "artifact_path": str(artifact_path.resolve()),
        "artifact_sha256": _file_hash(artifact_path),
    }
    return threshold, report, metadata


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else np.nan


def _wilson_interval(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (
        proportion + z**2 / (2 * total)
    ) / denominator
    margin = (
        z
        * np.sqrt(
            proportion * (1 - proportion) / total
            + z**2 / (4 * total**2)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def evaluate_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    probability = np.asarray(probabilities, dtype=float)
    prediction = probability >= float(threshold)
    positive = y == 1
    negative = ~positive
    tp = int(np.sum(prediction & positive))
    fp = int(np.sum(prediction & negative))
    fn = int(np.sum(~prediction & positive))
    tn = int(np.sum(~prediction & negative))
    selected = tp + fp
    precision = _safe_divide(tp, selected)
    recall = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    npv = _safe_divide(tn, tn + fn)
    accuracy = _safe_divide(tp + tn, len(y))
    f1 = (
        _safe_divide(2 * precision * recall, precision + recall)
        if np.isfinite(precision) and np.isfinite(recall)
        else np.nan
    )
    beta2 = 4.0
    f2 = (
        _safe_divide(
            (1 + beta2) * precision * recall,
            beta2 * precision + recall,
        )
        if np.isfinite(precision) and np.isfinite(recall)
        else np.nan
    )
    precision_low, precision_high = _wilson_interval(tp, selected)
    recall_low, recall_high = _wilson_interval(tp, tp + fn)
    return {
        "threshold": float(threshold),
        "selected": selected,
        "selection_rate": _safe_divide(selected, len(y)),
        "accuracy": accuracy,
        "precision": precision,
        "precision_ci_lower": precision_low,
        "precision_ci_upper": precision_high,
        "recall": recall,
        "recall_ci_lower": recall_low,
        "recall_ci_upper": recall_high,
        "specificity": specificity,
        "npv": npv,
        "f1": f1,
        "f2": f2,
        "youden_j": (
            recall + specificity - 1
            if np.isfinite(recall) and np.isfinite(specificity)
            else np.nan
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cost_fp1_fn3": fp + 3 * fn,
        "cost_fp1_fn5": fp + 5 * fn,
    }


def exact_threshold_curve(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    probability = np.asarray(probabilities, dtype=float)
    order = np.argsort(-probability, kind="mergesort")
    sorted_probability = probability[order]
    sorted_y = y[order]
    last_index = np.r_[
        np.flatnonzero(
            sorted_probability[:-1] != sorted_probability[1:]
        ),
        len(sorted_probability) - 1,
    ]
    selected = last_index + 1
    cumulative_tp = np.cumsum(sorted_y)
    tp = cumulative_tp[last_index]
    fp = selected - tp
    total_positive = int(y.sum())
    total_negative = int(len(y) - total_positive)
    fn = total_positive - tp
    tn = total_negative - fp
    precision = tp / selected
    recall = tp / total_positive
    specificity = tn / total_negative
    accuracy = (tp + tn) / len(y)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=float),
        where=(precision + recall) > 0,
    )
    f2 = np.divide(
        5 * precision * recall,
        4 * precision + recall,
        out=np.zeros_like(precision, dtype=float),
        where=(4 * precision + recall) > 0,
    )
    curve = pd.DataFrame(
        {
            "threshold": sorted_probability[last_index],
            "selected": selected,
            "selection_rate": selected / len(y),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
            "f2": f2,
            "youden_j": recall + specificity - 1,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "cost_fp1_fn3": fp + 3 * fn,
            "cost_fp1_fn5": fp + 5 * fn,
        }
    )
    none_selected = evaluate_threshold(
        y,
        probability,
        np.nextafter(float(probability.max()), np.inf),
    )
    return pd.concat(
        [pd.DataFrame([none_selected]), curve],
        ignore_index=True,
    )


def _best_curve_row(
    curve: pd.DataFrame,
    sort_columns: list[str],
    ascending: list[bool],
) -> pd.Series:
    return curve.sort_values(
        sort_columns,
        ascending=ascending,
        kind="mergesort",
    ).iloc[0]


def threshold_candidate_table(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    curve: pd.DataFrame,
) -> pd.DataFrame:
    candidates: list[tuple[str, float, str]] = [
        (
            "default_0.5",
            0.5,
            "기본 확률 임계값; 최종 운영 기준으로 자동 채택하지 않음",
        )
    ]
    specifications = [
        (
            "f1_max",
            curve,
            ["f1", "precision", "threshold"],
            [False, False, False],
            "Precision과 Recall의 조화평균 최대",
        ),
        (
            "f2_max",
            curve,
            ["f2", "recall", "threshold"],
            [False, False, False],
            "Recall에 Precision보다 2배 가중한 F2 최대",
        ),
        (
            "youden_j_max",
            curve,
            ["youden_j", "threshold"],
            [False, False],
            "Recall+Specificity-1 최대",
        ),
        (
            "cost_fp1_fn3_min",
            curve,
            ["cost_fp1_fn3", "threshold"],
            [True, False],
            "False negative 비용을 false positive의 3배로 가정",
        ),
        (
            "cost_fp1_fn5_min",
            curve,
            ["cost_fp1_fn5", "threshold"],
            [True, False],
            "False negative 비용을 false positive의 5배로 가정",
        ),
    ]
    for name, source, columns, ascending, description in specifications:
        row = _best_curve_row(source, columns, ascending)
        candidates.append(
            (name, float(row["threshold"]), description)
        )

    for target in [0.70, 0.80]:
        eligible = curve[curve["recall"].ge(target)]
        if not eligible.empty:
            row = _best_curve_row(
                eligible,
                ["precision", "selected", "threshold"],
                [False, True, False],
            )
            candidates.append(
                (
                    f"recall_at_least_{int(target * 100)}",
                    float(row["threshold"]),
                    f"Recall {target:.0%} 이상 중 Precision 최대",
                )
            )
    eligible_precision = curve[curve["precision"].ge(0.70)]
    if not eligible_precision.empty:
        row = _best_curve_row(
            eligible_precision,
            ["recall", "selected", "threshold"],
            [False, True, False],
        )
        candidates.append(
            (
                "precision_at_least_70",
                float(row["threshold"]),
                "Precision 70% 이상 중 Recall 최대",
            )
        )

    rows = []
    for policy, threshold, description in candidates:
        rows.append(
            {
                "policy": policy,
                "description": description,
                **evaluate_threshold(
                    y_true,
                    probabilities,
                    threshold,
                ),
            }
        )
    return pd.DataFrame(rows).drop_duplicates(
        subset=["policy"],
        keep="first",
    )


def top_k_analysis(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    rates: Iterable[float] = DEFAULT_TOP_K_RATES,
) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    probability = np.asarray(probabilities, dtype=float)
    order = np.argsort(-probability, kind="mergesort")
    total_positive = int(y.sum())
    prevalence = float(y.mean())
    rows = []
    for rate in rates:
        if not 0 < rate <= 1:
            raise ValueError(f"Top-k rate 범위 오류: {rate}")
        selected = int(np.ceil(len(y) * rate))
        chosen = order[:selected]
        tp = int(y[chosen].sum())
        fp = selected - tp
        precision = tp / selected
        recall = tp / total_positive
        rows.append(
            {
                "top_k_rate": float(rate),
                "selected": selected,
                "boundary_probability": float(
                    probability[chosen].min()
                ),
                "tp": tp,
                "fp": fp,
                "precision_at_k": precision,
                "recall_at_k": recall,
                "lift_at_k": precision / prevalence,
                "cumulative_gain": recall,
                "captured_churners": tp,
                "total_churners": total_positive,
            }
        )
    return pd.DataFrame(rows)


def _validate_roi_scenarios(
    scenarios: Iterable[dict],
) -> list[dict]:
    required = {
        "scenario",
        "contact_cost",
        "incentive_cost_per_saved",
        "retention_success_rate",
        "retained_customer_value",
    }
    validated = []
    for scenario in scenarios:
        missing = sorted(required.difference(scenario))
        if missing:
            raise ValueError(f"ROI scenario 필드 누락: {missing}")
        current = dict(scenario)
        if current["contact_cost"] < 0:
            raise ValueError("contact_cost는 음수일 수 없습니다.")
        if current["incentive_cost_per_saved"] < 0:
            raise ValueError(
                "incentive_cost_per_saved는 음수일 수 없습니다."
            )
        if not 0 <= current["retention_success_rate"] <= 1:
            raise ValueError(
                "retention_success_rate는 0~1 범위여야 합니다."
            )
        validated.append(current)
    return validated


def roi_from_policy_rows(
    policy_rows: pd.DataFrame,
    roi_scenarios: Iterable[dict],
    policy_column: str,
) -> pd.DataFrame:
    scenarios = _validate_roi_scenarios(roi_scenarios)
    rows = []
    for scenario in scenarios:
        for _, policy in policy_rows.iterrows():
            selected = int(policy["selected"])
            tp = int(policy["tp"])
            expected_saved = (
                tp * scenario["retention_success_rate"]
            )
            protected_value = (
                expected_saved
                * scenario["retained_customer_value"]
            )
            campaign_cost = (
                selected * scenario["contact_cost"]
                + expected_saved
                * scenario["incentive_cost_per_saved"]
            )
            net_value = protected_value - campaign_cost
            rows.append(
                {
                    "scenario": scenario["scenario"],
                    "policy": policy[policy_column],
                    "threshold": policy.get("threshold", np.nan),
                    "selected": selected,
                    "tp": tp,
                    "precision": _safe_divide(tp, selected),
                    "recall": policy.get(
                        "recall",
                        policy.get("recall_at_k", np.nan),
                    ),
                    "contact_cost": scenario["contact_cost"],
                    "incentive_cost_per_saved": scenario[
                        "incentive_cost_per_saved"
                    ],
                    "retention_success_rate": scenario[
                        "retention_success_rate"
                    ],
                    "retained_customer_value": scenario[
                        "retained_customer_value"
                    ],
                    "expected_saved_customers": expected_saved,
                    "protected_value": protected_value,
                    "campaign_cost": campaign_cost,
                    "expected_net_value": net_value,
                    "roi": _safe_divide(net_value, campaign_cost),
                }
            )
    return pd.DataFrame(rows)


def roi_threshold_optima(
    curve: pd.DataFrame,
    roi_scenarios: Iterable[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve_for_roi = curve.copy()
    curve_for_roi["curve_policy"] = (
        "threshold_" + curve_for_roi["threshold"].round(8).astype(str)
    )
    all_rows = roi_from_policy_rows(
        curve_for_roi,
        roi_scenarios,
        policy_column="curve_policy",
    )
    optima = (
        all_rows.sort_values(
            [
                "scenario",
                "expected_net_value",
                "selected",
            ],
            ascending=[True, False, True],
            kind="mergesort",
        )
        .groupby("scenario", as_index=False)
        .first()
    )
    return all_rows, optima


def _age_band(age: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(age, errors="coerce"),
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
        right=True,
    )


def age_band_performance(
    threshold_frame: pd.DataFrame,
    analysis_threshold: float,
    top_k_rate: float = 0.20,
) -> pd.DataFrame:
    frame = threshold_frame.copy()
    frame["age_band"] = _age_band(frame["Age"])
    frame["prediction"] = (
        frame["probability"].ge(analysis_threshold)
    )
    top_count = int(np.ceil(len(frame) * top_k_rate))
    top_index = frame.nlargest(
        top_count,
        "probability",
        keep="first",
    ).index
    frame["top_k_selected"] = frame.index.isin(top_index)
    overall_rate = float(frame["y_true"].mean())
    rows = []
    for age_band, group in frame.groupby(
        "age_band",
        observed=True,
        sort=True,
    ):
        y = group["y_true"].to_numpy(dtype=int)
        prediction = group["prediction"].to_numpy(dtype=bool)
        positive = y == 1
        tp = int(np.sum(prediction & positive))
        fp = int(np.sum(prediction & ~positive))
        fn = int(np.sum(~prediction & positive))
        actual_positive = int(positive.sum())
        actual_rate = float(y.mean())
        actual_low, actual_high = _wilson_interval(
            actual_positive,
            len(group),
        )
        top_group = group[group["top_k_selected"]]
        rows.append(
            {
                "age_band": str(age_band),
                "rows": int(len(group)),
                "actual_churners": actual_positive,
                "actual_rate": actual_rate,
                "actual_rate_ci_lower": actual_low,
                "actual_rate_ci_upper": actual_high,
                "risk_ratio_vs_overall": actual_rate / overall_rate,
                "mean_probability": float(
                    group["probability"].mean()
                ),
                "median_probability": float(
                    group["probability"].median()
                ),
                "calibration_gap": float(
                    group["probability"].mean() - actual_rate
                ),
                "brier_score": float(
                    brier_score_loss(y, group["probability"])
                ),
                "pr_auc": (
                    float(
                        average_precision_score(
                            y,
                            group["probability"],
                        )
                    )
                    if len(np.unique(y)) > 1
                    else np.nan
                ),
                "analysis_threshold": analysis_threshold,
                "selected": int(prediction.sum()),
                "selection_rate": float(prediction.mean()),
                "precision": _safe_divide(tp, tp + fp),
                "recall": _safe_divide(tp, tp + fn),
                "top_k_selected": int(len(top_group)),
                "top_k_precision": (
                    float(top_group["y_true"].mean())
                    if len(top_group)
                    else np.nan
                ),
                "top_k_churners": int(top_group["y_true"].sum()),
                "small_sample_warning": bool(len(group) < 200),
            }
        )
    return pd.DataFrame(rows)


def age_year_profile(
    threshold_frame: pd.DataFrame,
    minimum_rows: int = 30,
) -> pd.DataFrame:
    profile = (
        threshold_frame.groupby("Age", as_index=False)
        .agg(
            rows=("y_true", "size"),
            actual_churners=("y_true", "sum"),
            actual_rate=("y_true", "mean"),
            mean_probability=("probability", "mean"),
        )
        .sort_values("Age")
        .reset_index(drop=True)
    )
    weights = profile["rows"].rolling(
        window=5,
        center=True,
        min_periods=2,
    ).sum()
    profile["actual_rate_5age_weighted"] = (
        (
            profile["actual_rate"]
            * profile["rows"]
        )
        .rolling(window=5, center=True, min_periods=2)
        .sum()
        / weights
    )
    profile["mean_probability_5age_weighted"] = (
        (
            profile["mean_probability"]
            * profile["rows"]
        )
        .rolling(window=5, center=True, min_periods=2)
        .sum()
        / weights
    )
    profile["enough_rows"] = profile["rows"].ge(minimum_rows)
    return profile


def age_accumulated_local_effect(
    bundle,
    X: pd.DataFrame,
    max_rows: int = 12000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Estimate a one-dimensional Age ALE curve without using target labels."""
    features = X[BASE_FEATURES].copy()
    if len(features) > max_rows:
        features = features.sample(
            n=max_rows,
            random_state=random_state,
        )
    age = pd.to_numeric(features["Age"], errors="coerce")
    valid = age.notna()
    features = features.loc[valid].reset_index(drop=True)
    age = age.loc[valid].reset_index(drop=True)
    observed_min = float(age.min())
    observed_max = float(age.max())
    meaningful_boundaries = [
        25,
        30,
        35,
        40,
        45,
        50,
        55,
        60,
        65,
        70,
        80,
    ]
    edges = np.asarray(
        [
            observed_min,
            *[
                value
                for value in meaningful_boundaries
                if observed_min < value < observed_max
            ],
            observed_max,
        ],
        dtype=float,
    )
    if len(edges) < 3:
        raise RuntimeError("Age ALE 구간을 만들 수 없습니다.")
    bin_number = np.clip(
        np.digitize(age, edges[1:-1], right=True),
        0,
        len(edges) - 2,
    )
    local_effects = []
    counts = []
    for index in range(len(edges) - 1):
        mask = bin_number == index
        count = int(mask.sum())
        counts.append(count)
        if not count:
            local_effects.append(np.nan)
            continue
        lower_frame = features.loc[mask].copy()
        upper_frame = features.loc[mask].copy()
        lower_frame["Age"] = float(edges[index])
        upper_frame["Age"] = float(edges[index + 1])
        difference = (
            bundle.predict_probability(upper_frame)
            - bundle.predict_probability(lower_frame)
        )
        local_effects.append(float(np.mean(difference)))
    effects = np.asarray(local_effects, dtype=float)
    effects = np.nan_to_num(effects, nan=0.0)
    cumulative = np.cumsum(effects)
    weights = np.asarray(counts, dtype=float)
    center = float(np.average(cumulative, weights=weights))
    return pd.DataFrame(
        {
            "age_lower": edges[:-1],
            "age_upper": edges[1:],
            "age_midpoint": (edges[:-1] + edges[1:]) / 2,
            "rows": counts,
            "mean_local_probability_change": effects,
            "ale_probability_effect": cumulative - center,
            "small_sample_warning": np.asarray(counts) < 100,
        }
    )


def permutation_importance_pr_auc(
    bundle,
    X: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    n_repeats: int = 5,
    random_state: int = RANDOM_STATE,
    callback: Callable[[str, dict], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_base = X[BASE_FEATURES].reset_index(drop=True)
    y = np.asarray(y_true, dtype=int)
    baseline_probability = bundle.predict_probability(X_base)
    baseline_pr_auc = float(average_precision_score(y, baseline_probability))
    baseline_roc_auc = float(roc_auc_score(y, baseline_probability))
    rng = np.random.default_rng(random_state)
    rows = []
    for feature_number, feature in enumerate(
        BASE_FEATURES,
        start=1,
    ):
        values = X_base[feature].to_numpy(copy=True)
        for repeat in range(1, n_repeats + 1):
            permuted = X_base.copy()
            permuted[feature] = values[
                rng.permutation(len(values))
            ]
            probability = bundle.predict_probability(permuted)
            pr_auc = float(average_precision_score(y, probability))
            roc_auc = float(roc_auc_score(y, probability))
            rows.append(
                {
                    "feature": feature,
                    "repeat": repeat,
                    "baseline_roc_auc": baseline_roc_auc,
                    "permuted_roc_auc": roc_auc,
                    "roc_auc_drop": baseline_roc_auc - roc_auc,
                    "baseline_pr_auc": baseline_pr_auc,
                    "permuted_pr_auc": pr_auc,
                    "pr_auc_drop": baseline_pr_auc - pr_auc,
                }
            )
        if callback:
            feature_rows = [
                row for row in rows if row["feature"] == feature
            ]
            callback(
                "permutation_feature_complete",
                {
                    "feature_number": feature_number,
                    "feature_total": len(BASE_FEATURES),
                    "feature": feature,
                    "mean_roc_auc_drop": float(
                        np.mean(
                            [
                                row["roc_auc_drop"]
                                for row in feature_rows
                            ]
                        )
                    ),
                },
            )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby("feature", as_index=False)
        .agg(
            mean_roc_auc_drop=("roc_auc_drop", "mean"),
            median_roc_auc_drop=("roc_auc_drop", "median"),
            min_roc_auc_drop=("roc_auc_drop", "min"),
            max_roc_auc_drop=("roc_auc_drop", "max"),
            mean_pr_auc_drop=("pr_auc_drop", "mean"),
            median_pr_auc_drop=("pr_auc_drop", "median"),
            min_pr_auc_drop=("pr_auc_drop", "min"),
            max_pr_auc_drop=("pr_auc_drop", "max"),
            positive_repeats=("pr_auc_drop", lambda x: int((x > 0).sum())),
        )
        .sort_values(
            ["mean_roc_auc_drop", "mean_pr_auc_drop"],
            ascending=False,
            ignore_index=True,
        )
    )
    return detail, summary


def _prediction_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    probability = np.asarray(probabilities, dtype=float)
    return {
        "rows": int(len(y)),
        "actual_rate": float(y.mean()),
        "mean_probability": float(probability.mean()),
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability)),
    }


def run_threshold_policy_analysis(
    threshold_validation: pd.DataFrame,
    partition_metadata: dict,
    calibration_output_dir: Path,
    output_dir: Path,
    provisional_policy: str = "f2_max",
    top_k_rates: Iterable[float] = DEFAULT_TOP_K_RATES,
    roi_scenarios: Iterable[dict] = DEFAULT_ROI_SCENARIOS,
    permutation_repeats: int = 5,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = _validate_roi_scenarios(roi_scenarios)
    top_rates = [float(value) for value in top_k_rates]
    manifest = {
        "threshold_version": THRESHOLD_VERSION,
        "threshold_row_id_sha256": partition_metadata[
            "threshold_row_id_sha256"
        ],
        "calibration_selection": partition_metadata[
            "calibration_selection"
        ],
        "calibration_manifest_sha256": partition_metadata[
            "calibration_manifest_sha256"
        ],
        "artifact_sha256": partition_metadata["artifact_sha256"],
        "provisional_policy": provisional_policy,
        "top_k_rates": top_rates,
        "roi_scenarios": scenarios,
        "permutation_repeats": int(permutation_repeats),
        "random_state": int(random_state),
        "policy": (
            "Only threshold-validation is used for operating-policy selection. "
            "ROI inputs are illustrative and must be replaced with business "
            "values. Sealed Test remains untouched."
        ),
    }
    manifest["configuration_sha256"] = _json_hash(manifest)
    manifest_path = output_dir / "run_manifest.json"
    complete_paths = [
        output_dir / "threshold_prediction_metrics.csv",
        output_dir / "threshold_curve.csv",
        output_dir / "threshold_candidates.csv",
        output_dir / "top_k_analysis.csv",
        output_dir / "roi_threshold_optima.csv",
        output_dir / "roi_policy_comparison.csv",
        output_dir / "age_band_performance.csv",
        output_dir / "age_year_profile.csv",
        output_dir / "age_ale.csv",
        output_dir / "permutation_importance_summary.csv",
        output_dir / "provisional_policy.json",
    ]
    if resume and manifest_path.exists() and all(
        path.exists() for path in complete_paths
    ):
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise RuntimeError(
                "기존 08 결과와 현재 데이터/정책 설정이 다릅니다. "
                "다른 output_dir를 사용하세요."
            )
        if callback:
            callback("threshold_resume", {"output_dir": str(output_dir)})
        return pd.read_csv(output_dir / "threshold_candidates.csv")

    bundle = load_calibrated_ensemble(calibration_output_dir)
    X = threshold_validation[BASE_FEATURES].reset_index(drop=True)
    y = threshold_validation["Exited"].astype(int).reset_index(drop=True)
    row_ids = threshold_validation["_row_id"].to_numpy(dtype=np.int64)
    predict_start = time.perf_counter()
    probabilities = bundle.predict_probability(X)
    predict_seconds = time.perf_counter() - predict_start
    prediction_frame = pd.DataFrame(
        {
            "row_id": row_ids,
            "y_true": y,
            "probability": probabilities,
            "Age": X["Age"].to_numpy(),
            "age_band": _age_band(X["Age"]).astype("string"),
        }
    )
    prediction_metrics = pd.DataFrame(
        [_prediction_metrics(y, probabilities)]
    )
    prediction_metrics["predict_seconds"] = predict_seconds
    if callback:
        callback(
            "threshold_prediction_complete",
            {
                **prediction_metrics.iloc[0].to_dict(),
                "calibration_method": bundle.calibration_method,
            },
        )

    curve = exact_threshold_curve(y, probabilities)
    candidates = threshold_candidate_table(
        y,
        probabilities,
        curve,
    )
    if provisional_policy not in set(candidates["policy"]):
        raise KeyError(
            f"provisional_policy가 후보에 없습니다: {provisional_policy}"
        )
    provisional = candidates[
        candidates["policy"].eq(provisional_policy)
    ].iloc[0]
    provisional_threshold = float(provisional["threshold"])

    top_k = top_k_analysis(y, probabilities, top_rates)
    top_k_for_roi = top_k.rename(
        columns={
            "top_k_rate": "top_k_policy",
            "precision_at_k": "precision",
            "recall_at_k": "recall",
        }
    ).copy()
    top_k_for_roi["top_k_policy"] = top_k_for_roi[
        "top_k_policy"
    ].map(lambda value: f"top_{value:.0%}")
    threshold_roi = roi_from_policy_rows(
        candidates,
        scenarios,
        policy_column="policy",
    )
    top_k_roi = roi_from_policy_rows(
        top_k_for_roi,
        scenarios,
        policy_column="top_k_policy",
    )
    roi_comparison = pd.concat(
        [
            threshold_roi.assign(policy_type="threshold"),
            top_k_roi.assign(policy_type="top_k"),
        ],
        ignore_index=True,
    )
    roi_curve, roi_optima = roi_threshold_optima(curve, scenarios)

    age_frame = prediction_frame[
        ["row_id", "y_true", "probability", "Age"]
    ].copy()
    age_bands = age_band_performance(
        age_frame,
        analysis_threshold=provisional_threshold,
        top_k_rate=0.20,
    )
    age_profile = age_year_profile(age_frame)
    age_ale = age_accumulated_local_effect(
        bundle,
        X,
        random_state=random_state,
    )
    importance_detail, importance_summary = (
        permutation_importance_pr_auc(
            bundle,
            X,
            y,
            n_repeats=permutation_repeats,
            random_state=random_state,
            callback=callback,
        )
    )

    prediction_frame.to_csv(
        output_dir / "threshold_predictions.csv",
        index=False,
    )
    prediction_metrics.to_csv(
        output_dir / "threshold_prediction_metrics.csv",
        index=False,
    )
    curve.to_csv(
        output_dir / "threshold_curve.csv",
        index=False,
    )
    candidates.to_csv(
        output_dir / "threshold_candidates.csv",
        index=False,
    )
    top_k.to_csv(
        output_dir / "top_k_analysis.csv",
        index=False,
    )
    roi_comparison.to_csv(
        output_dir / "roi_policy_comparison.csv",
        index=False,
    )
    roi_curve.to_csv(
        output_dir / "roi_threshold_curve.csv",
        index=False,
    )
    roi_optima.to_csv(
        output_dir / "roi_threshold_optima.csv",
        index=False,
    )
    age_bands.to_csv(
        output_dir / "age_band_performance.csv",
        index=False,
    )
    age_profile.to_csv(
        output_dir / "age_year_profile.csv",
        index=False,
    )
    age_ale.to_csv(
        output_dir / "age_ale.csv",
        index=False,
    )
    importance_detail.to_csv(
        output_dir / "permutation_importance_detail.csv",
        index=False,
    )
    importance_summary.to_csv(
        output_dir / "permutation_importance_summary.csv",
        index=False,
    )
    policy_record = {
        "status": "PROVISIONAL_NEEDS_BUSINESS_CONFIRMATION",
        "provisional_policy": provisional_policy,
        "provisional_threshold": provisional_threshold,
        "metrics": {
            key: (
                float(provisional[key])
                if np.issubdtype(type(provisional[key]), np.number)
                else provisional[key]
            )
            for key in [
                "selection_rate",
                "precision",
                "recall",
                "f1",
                "f2",
                "tn",
                "fp",
                "fn",
                "tp",
            ]
        },
        "reason": (
            f"{provisional_policy}를 잠정 분석 기준으로 사용했습니다. "
            "실제 비용과 캠페인 수용능력을 확인한 뒤 하나의 운영 정책으로 "
            "고정해야 합니다."
        ),
        "roi_warning": (
            "ROI 시나리오 값은 예시이며 실제 통화·고객가치·성공률로 "
            "교체하기 전에는 최종 의사결정 근거가 아닙니다."
        ),
        "test_policy": (
            "Sealed Test remains untouched until one threshold/Top-k policy "
            "and business scenario are fixed."
        ),
    }
    (output_dir / "provisional_policy.json").write_text(
        json.dumps(
            policy_record,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if callback:
        callback(
            "threshold_analysis_complete",
            {
                "provisional_policy": provisional_policy,
                "provisional_threshold": provisional_threshold,
                "precision": float(provisional["precision"]),
                "recall": float(provisional["recall"]),
                "f1": float(provisional["f1"]),
                "f2": float(provisional["f2"]),
                "top_feature": str(
                    importance_summary.iloc[0]["feature"]
                ),
                "top_feature_roc_auc_drop": float(
                    importance_summary.iloc[0]["mean_roc_auc_drop"]
                ),
            },
        )
    return candidates
