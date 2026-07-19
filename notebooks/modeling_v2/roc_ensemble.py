"""Repeated stratified validation for tuned three-model ROC-AUC ensembles."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from baseline_cv import CAT_COLS, RANDOM_STATE, make_preprocessor
from group_cv_feature_selection import BASE_FEATURES
from hyperparameter_tuning import load_best_params


BASE_MODELS = ["CatBoost", "LightGBM", "XGBoost"]
WEIGHT_COLUMNS = {
    "CatBoost": "catboost_weight",
    "LightGBM": "lightgbm_weight",
    "XGBoost": "xgboost_weight",
}
RUN_VERSION = "v3_catboost_repeated_stratified_roc_ensemble"


def _row_id_hash(row_ids: np.ndarray) -> str:
    values = np.sort(np.asarray(row_ids, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _base_data(
    model_selection: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    required = {"_row_id", "Exited", *BASE_FEATURES}
    missing = sorted(required.difference(model_selection.columns))
    if missing:
        raise ValueError(f"model-selection 필수 컬럼 누락: {missing}")
    return (
        model_selection[BASE_FEATURES].reset_index(drop=True),
        model_selection["Exited"].astype(int).reset_index(drop=True),
        model_selection["_row_id"].to_numpy(dtype=np.int64),
    )


def _resolved_iterations(model_entry: dict) -> int:
    iterations = [
        int(value) + 1
        for value in model_entry.get("fold_best_iteration", [])
        if value is not None and int(value) >= 0
    ]
    return int(round(float(np.median(iterations)))) if iterations else 300


def _make_fixed_estimator(
    model_name: str,
    model_entry: dict,
    random_state: int,
):
    params = dict(model_entry["params"])
    n_estimators = _resolved_iterations(model_entry)
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=n_estimators,
            objective="binary",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
            subsample_freq=1,
            **params,
        )
    if model_name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=n_estimators,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
    if model_name == "CatBoost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=n_estimators,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=random_state,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
            **params,
        )
    raise KeyError(f"지원하지 않는 base model: {model_name}")


def _catboost_fold_data(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = X_train.copy()
    valid = X_valid.copy()
    for column in CAT_COLS:
        mode = train[column].mode(dropna=True)
        fill_value = str(mode.iloc[0]) if not mode.empty else "__MISSING__"
        train[column] = (
            train[column].astype("string").fillna(fill_value).astype(str)
        )
        valid[column] = (
            valid[column].astype("string").fillna(fill_value).astype(str)
        )
    for column in [c for c in train.columns if c not in CAT_COLS]:
        median = pd.to_numeric(train[column], errors="coerce").median()
        train[column] = pd.to_numeric(
            train[column], errors="coerce"
        ).fillna(median)
        valid[column] = pd.to_numeric(
            valid[column], errors="coerce"
        ).fillna(median)
    return train, valid


def _fit_predict_base(
    model_name: str,
    model_entry: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    random_state: int,
) -> tuple[np.ndarray, float, float]:
    estimator = _make_fixed_estimator(model_name, model_entry, random_state)
    fit_start = time.perf_counter()
    if model_name == "CatBoost":
        train_fit, valid_fit = _catboost_fold_data(X_train, X_valid)
        estimator.fit(train_fit, y_train, cat_features=CAT_COLS)
    else:
        preprocessor = make_preprocessor(X_train, scaled_numeric=False)
        train_fit = preprocessor.fit_transform(X_train)
        valid_fit = preprocessor.transform(X_valid)
        estimator.fit(train_fit, y_train)
    fit_seconds = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    probabilities = np.asarray(estimator.predict_proba(valid_fit))[:, 1]
    predict_seconds = time.perf_counter() - predict_start
    return probabilities, fit_seconds, predict_seconds


def _metric_record(
    y_true: pd.Series | np.ndarray,
    scores: np.ndarray,
    probability_score: bool = True,
) -> dict:
    scores = np.asarray(scores, dtype=float)
    record = {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }
    if not probability_score:
        return {
            **record,
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "tn": np.nan,
            "fp": np.nan,
            "fn": np.nan,
            "tp": np.nan,
        }
    predictions = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()
    return {
        **record,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _weight_candidates(step: float) -> list[tuple[str, np.ndarray]]:
    units = int(round(1.0 / step))
    if units < 2 or not np.isclose(units * step, 1.0):
        raise ValueError("weight_step은 1을 정확히 나누는 값이어야 합니다.")

    def compositions(total: int, parts: int):
        if parts == 1:
            yield (total,)
            return
        for first in range(total + 1):
            for rest in compositions(total - first, parts - 1):
                yield (first, *rest)

    candidates = [
        ("equal_all_3", np.full(len(BASE_MODELS), 1 / len(BASE_MODELS)))
    ]
    for values in compositions(units, len(BASE_MODELS)):
        weights = np.asarray(values, dtype=float) / units
        if np.isclose(weights.max(), 1.0):
            name = f"single_{BASE_MODELS[int(np.argmax(weights))].lower()}"
        else:
            labels = [
                f"{model.lower()}_{weight:.2f}"
                for model, weight in zip(BASE_MODELS, weights)
            ]
            name = "probability_" + "_".join(labels)
        candidates.append((name, weights))
    return candidates


def summarize_candidates(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "fit_seconds",
    ]
    return (
        metrics.groupby(
            [
                "candidate",
                "score_type",
                "catboost_weight",
                "lightgbm_weight",
                "xgboost_weight",
            ],
            as_index=False,
            dropna=False,
        )[columns]
        .mean()
        .sort_values(["roc_auc", "pr_auc"], ascending=False)
        .reset_index(drop=True)
    )


def paired_candidate_comparison(
    metrics: pd.DataFrame,
    baseline_candidate: str = "equal_all_3",
) -> pd.DataFrame:
    baseline = metrics[metrics["candidate"].eq(baseline_candidate)][
        ["repeat", "fold", "roc_auc", "pr_auc"]
    ].rename(
        columns={
            "roc_auc": "baseline_roc_auc",
            "pr_auc": "baseline_pr_auc",
        }
    )
    merged = metrics.merge(baseline, on=["repeat", "fold"], how="left")
    rows = []
    for candidate, group in merged.groupby("candidate"):
        roc_delta = (
            group["roc_auc"].to_numpy(dtype=float)
            - group["baseline_roc_auc"].to_numpy(dtype=float)
        )
        pr_delta = (
            group["pr_auc"].to_numpy(dtype=float)
            - group["baseline_pr_auc"].to_numpy(dtype=float)
        )
        rows.append(
            {
                "candidate": candidate,
                "paired_folds": int(len(group)),
                "mean_roc_auc_delta": float(np.mean(roc_delta)),
                "median_roc_auc_delta": float(np.median(roc_delta)),
                "min_roc_auc_delta": float(np.min(roc_delta)),
                "max_roc_auc_delta": float(np.max(roc_delta)),
                "positive_roc_folds": int(np.sum(roc_delta > 0)),
                "mean_pr_auc_delta": float(np.mean(pr_delta)),
                "positive_pr_folds": int(np.sum(pr_delta > 0)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["mean_roc_auc_delta", "positive_roc_folds", "mean_pr_auc_delta"],
        ascending=False,
        ignore_index=True,
    )


def _select_probability_candidate(
    summary: pd.DataFrame,
    minimum_gain_over_single: float,
    minimum_gain_over_equal: float,
) -> dict:
    probability = summary[summary["score_type"].eq("probability")].copy()
    single = probability[
        probability["candidate"].str.startswith("single_")
    ].sort_values(["roc_auc", "pr_auc"], ascending=False).iloc[0]
    equal = probability[probability["candidate"].eq("equal_all_3")].iloc[0]
    probability["distance_from_equal"] = (
        (probability["catboost_weight"] - 1 / 3).abs()
        + (probability["lightgbm_weight"] - 1 / 3).abs()
        + (probability["xgboost_weight"] - 1 / 3).abs()
    )
    ensemble = probability[
        ~probability["candidate"].str.startswith("single_")
    ].copy()
    best = ensemble.sort_values(
        ["roc_auc", "distance_from_equal", "pr_auc"],
        ascending=[False, True, False],
    ).iloc[0]
    gain_over_single = float(best["roc_auc"] - single["roc_auc"])
    gain_over_equal = float(best["roc_auc"] - equal["roc_auc"])
    if gain_over_single < minimum_gain_over_single:
        selected = single
        reason = (
            f"최고 앙상블의 ROC-AUC 개선 {gain_over_single:+.6f}이 최고 단일 모델 대비 "
            f"사전 최소값 {minimum_gain_over_single:.6f}보다 작아 "
            f"{single['candidate']}를 유지합니다."
        )
    elif (
        str(best["candidate"]) != "equal_all_3"
        and gain_over_equal < minimum_gain_over_equal
    ):
        selected = equal
        reason = (
            f"앙상블은 최고 단일 모델보다 ROC-AUC {gain_over_single:+.6f} "
            f"개선됐지만, 최적 가중치의 단순 3모델 평균 대비 개선 "
            f"{gain_over_equal:+.6f}이 사전 최소값 "
            f"{minimum_gain_over_equal:.6f}보다 작아 equal_all_3를 "
            "유지합니다."
        )
    else:
        selected = best
        reason = (
            f"{best['candidate']}가 최고 단일 모델 대비 ROC-AUC "
            f"{gain_over_single:+.6f}, 단순 3모델 평균 대비 "
            f"{gain_over_equal:+.6f} 개선되어 채택합니다."
        )
    return {
        "selected_candidate": str(selected["candidate"]),
        "catboost_weight": float(selected["catboost_weight"]),
        "lightgbm_weight": float(selected["lightgbm_weight"]),
        "xgboost_weight": float(selected["xgboost_weight"]),
        "mean_roc_auc": float(selected["roc_auc"]),
        "mean_pr_auc": float(selected["pr_auc"]),
        "roc_auc_gain_vs_best_single": float(
            selected["roc_auc"] - single["roc_auc"]
        ),
        "roc_auc_gain_vs_equal_all_3": float(
            selected["roc_auc"] - equal["roc_auc"]
        ),
        "best_single_candidate": str(single["candidate"]),
        "best_ensemble_candidate": str(best["candidate"]),
        "best_ensemble_roc_auc": float(best["roc_auc"]),
        "best_ensemble_gain_vs_best_single": gain_over_single,
        "best_ensemble_gain_vs_equal_all_3": gain_over_equal,
        "minimum_gain_over_single": float(minimum_gain_over_single),
        "minimum_gain_over_equal": float(minimum_gain_over_equal),
        "reason": reason,
    }


def run_repeated_roc_ensemble(
    model_selection: pd.DataFrame,
    tuning_output_dir: Path,
    output_dir: Path,
    n_splits: int = 5,
    repeats: int = 2,
    weight_step: float = 0.10,
    minimum_gain_over_single: float = 0.0001,
    minimum_gain_over_equal: float = 0.0001,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    best_params = load_best_params(tuning_output_dir)
    missing = sorted(set(BASE_MODELS).difference(best_params))
    if missing:
        raise RuntimeError(f"05 best params 누락: {missing}")
    X, y, row_ids = _base_data(model_selection)
    candidates = _weight_candidates(weight_step)
    manifest = {
        "run_version": RUN_VERSION,
        "model_selection_rows": int(len(X)),
        "model_selection_row_id_sha256": _row_id_hash(row_ids),
        "n_splits": int(n_splits),
        "repeats": int(repeats),
        "weight_step": float(weight_step),
        "minimum_gain_over_single": float(minimum_gain_over_single),
        "minimum_gain_over_equal": float(minimum_gain_over_equal),
        "random_state": int(random_state),
        "fixed_iterations": {
            name: _resolved_iterations(best_params[name])
            for name in BASE_MODELS
        },
        "fixed_parameters": {
            name: best_params[name]["params"] for name in BASE_MODELS
        },
        "policy": (
            "Repeated StratifiedKFold on model-selection only. CustomerId is "
            "not a grouping key. Calibration, threshold, and Test are unused."
        ),
    }
    manifest_path = output_dir / "run_manifest.json"
    if resume and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise RuntimeError(
                "기존 06 결과와 현재 설정이 다릅니다. 다른 output_dir를 사용하세요."
            )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metrics_path = output_dir / "repeated_fold_metrics.csv"
    prediction_path = output_dir / "repeated_oof_predictions.csv"
    metrics_rows = (
        pd.read_csv(metrics_path).to_dict("records")
        if resume and metrics_path.exists()
        else []
    )
    prediction_rows = (
        pd.read_csv(prediction_path).to_dict("records")
        if resume and prediction_path.exists()
        else []
    )
    completed = {
        (int(row["repeat"]), int(row["fold"]))
        for row in metrics_rows
        if str(row["candidate"]) == "rank_average_3"
    }

    for repeat in range(1, repeats + 1):
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state + 1000 * repeat,
        )
        for fold, (train_idx, valid_idx) in enumerate(
            splitter.split(X, y),
            start=1,
        ):
            key = (repeat, fold)
            if key in completed:
                if callback:
                    callback(
                        "fold_skip",
                        {
                            "repeat": repeat,
                            "repeats": repeats,
                            "fold": fold,
                            "n_splits": n_splits,
                        },
                    )
                continue
            if callback:
                callback(
                    "fold_start",
                    {
                        "repeat": repeat,
                        "repeats": repeats,
                        "fold": fold,
                        "n_splits": n_splits,
                        "train_rows": int(len(train_idx)),
                        "valid_rows": int(len(valid_idx)),
                    },
                )
            fold_start = time.perf_counter()
            probabilities_by_model = {}
            fit_by_model = {}
            predict_by_model = {}
            for model_index, model_name in enumerate(BASE_MODELS, start=1):
                probability, fit_seconds, predict_seconds = _fit_predict_base(
                    model_name,
                    best_params[model_name],
                    X.iloc[train_idx],
                    y.iloc[train_idx],
                    X.iloc[valid_idx],
                    random_state
                    + model_index * 1000
                    + repeat * 100
                    + fold,
                )
                probabilities_by_model[model_name] = probability
                fit_by_model[model_name] = fit_seconds
                predict_by_model[model_name] = predict_seconds
            probability_matrix = np.column_stack(
                [probabilities_by_model[name] for name in BASE_MODELS]
            )
            fold_records = []
            for candidate, weights in candidates:
                probability = probability_matrix @ weights
                record = {
                    "repeat": repeat,
                    "fold": fold,
                    "candidate": candidate,
                    "score_type": "probability",
                    **{
                        WEIGHT_COLUMNS[name]: float(weight)
                        for name, weight in zip(BASE_MODELS, weights)
                    },
                    "train_rows": int(len(train_idx)),
                    "valid_rows": int(len(valid_idx)),
                    "fit_seconds": float(sum(fit_by_model.values())),
                    **_metric_record(y.iloc[valid_idx], probability),
                }
                metrics_rows.append(record)
                fold_records.append(record)
            rank_average = np.mean(
                [
                    rankdata(
                        probabilities_by_model[name],
                        method="average",
                    )
                    / len(valid_idx)
                    for name in BASE_MODELS
                ],
                axis=0,
            )
            rank_record = {
                "repeat": repeat,
                "fold": fold,
                "candidate": "rank_average_3",
                "score_type": "within_fold_rank",
                "catboost_weight": np.nan,
                "lightgbm_weight": np.nan,
                "xgboost_weight": np.nan,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "fit_seconds": float(sum(fit_by_model.values())),
                **_metric_record(
                    y.iloc[valid_idx],
                    rank_average,
                    probability_score=False,
                ),
            }
            metrics_rows.append(rank_record)
            fold_records.append(rank_record)
            for position, row_index in enumerate(valid_idx):
                prediction_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "row_id": int(row_ids[row_index]),
                        "y_true": int(y.iloc[row_index]),
                        **{
                            f"{name.lower()}_probability": float(
                                probabilities_by_model[name][position]
                            )
                            for name in BASE_MODELS
                        },
                    }
                )
            pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)
            pd.DataFrame(prediction_rows).to_csv(prediction_path, index=False)
            if callback:
                lookup = {
                    row["candidate"]: row["roc_auc"]
                    for row in fold_records
                }
                callback(
                    "fold_complete",
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "elapsed_seconds": time.perf_counter() - fold_start,
                        "catboost_roc_auc": lookup["single_catboost"],
                        "lightgbm_roc_auc": lookup["single_lightgbm"],
                        "xgboost_roc_auc": lookup["single_xgboost"],
                        "equal_roc_auc": lookup["equal_all_3"],
                        "rank_roc_auc": lookup["rank_average_3"],
                        **{
                            f"{name.lower()}_predict_seconds": seconds
                            for name, seconds in predict_by_model.items()
                        },
                    },
                )

    metrics = pd.DataFrame(metrics_rows)
    summary = summarize_candidates(metrics)
    paired = paired_candidate_comparison(metrics)
    selection = _select_probability_candidate(
        summary,
        minimum_gain_over_single=minimum_gain_over_single,
        minimum_gain_over_equal=minimum_gain_over_equal,
    )
    summary.to_csv(output_dir / "candidate_summary.csv", index=False)
    paired.to_csv(output_dir / "paired_comparison.csv", index=False)
    (output_dir / "ensemble_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if callback:
        callback("ensemble_selected", selection)
    return summary


def load_ensemble_selection(output_dir: Path) -> dict:
    path = output_dir / "ensemble_selection.json"
    if not path.exists():
        raise FileNotFoundError("06 ensemble_selection.json이 없습니다.")
    return json.loads(path.read_text(encoding="utf-8"))


def selection_brief(output_dir: Path) -> pd.DataFrame:
    summary_path = output_dir / "candidate_summary.csv"
    paired_path = output_dir / "paired_comparison.csv"
    if not summary_path.exists() or not paired_path.exists():
        raise FileNotFoundError("06 결과 파일이 아직 완성되지 않았습니다.")
    summary = pd.read_csv(summary_path)
    paired = pd.read_csv(paired_path)
    return summary.merge(paired, on="candidate", how="left").sort_values(
        ["roc_auc", "mean_roc_auc_delta", "positive_roc_folds"],
        ascending=False,
        ignore_index=True,
    )
