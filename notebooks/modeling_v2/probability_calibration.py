"""Leakage-safe probability calibration for the stage-06 ensemble.

The CatBoost/LightGBM/XGBoost candidate selected in stage 06 is trained on the
stage-05 model-selection partition. Calibration methods are compared by
cross-fitting inside the reserved calibration partition. Threshold-validation
and sealed Test rows are not accepted by this module.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from baseline_cv import CAT_COLS, RANDOM_STATE, make_preprocessor
from group_cv_feature_selection import BASE_FEATURES
from hyperparameter_tuning import load_best_params
from roc_ensemble import (
    BASE_MODELS,
    _make_fixed_estimator,
    _resolved_iterations,
    load_ensemble_selection,
)


CALIBRATION_METHODS = ["raw", "platt", "isotonic"]
CALIBRATION_VERSION = "v2_roc_auc_ensemble_cross_fitted_calibration"
DEFAULT_BINS = 15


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


def _load_row_ids(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"예약 partition 파일이 없습니다: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != ["row_id"]:
        raise ValueError(f"partition 파일 형식이 잘못되었습니다: {path}")
    return frame["row_id"].to_numpy(dtype=np.int64)


def load_calibration_partitions(
    development: pd.DataFrame,
    partition_output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load model-selection and calibration rows without opening threshold labels."""
    required = {"_row_id", "Exited", *BASE_FEATURES}
    missing = sorted(required.difference(development.columns))
    if missing:
        raise ValueError(f"Development 필수 컬럼 누락: {missing}")

    manifest_path = partition_output_dir / "stage_partition_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "01 partition manifest가 없습니다. 01 노트북의 분할 셀을 먼저 실행하세요."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current_hash = _row_id_hash(development["_row_id"])
    if manifest.get("development_row_id_sha256") != current_hash:
        raise RuntimeError(
            "01 partition과 현재 Development가 다릅니다. "
            "기존 분할을 그대로 재사용할 수 없습니다."
        )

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
        "threshold_reserved": set(map(int, threshold_ids)),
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

    model_selection = development[
        development["_row_id"].isin(selection_ids)
    ].copy()
    calibration = development[
        development["_row_id"].isin(calibration_ids)
    ].copy()
    report = pd.DataFrame(
        [
            {
                "partition": "model_selection",
                "rows": int(len(model_selection)),
                "row_rate": float(len(model_selection) / len(development)),
                "positive_rate": float(model_selection["Exited"].mean()),
                "stage_07_usage": "base model fit",
            },
            {
                "partition": "calibration",
                "rows": int(len(calibration)),
                "row_rate": float(len(calibration) / len(development)),
                "positive_rate": float(calibration["Exited"].mean()),
                "stage_07_usage": "cross-fitted calibrator selection",
            },
            {
                "partition": "threshold_RESERVED",
                "rows": int(len(threshold_ids)),
                "row_rate": float(len(threshold_ids) / len(development)),
                "positive_rate": np.nan,
                "stage_07_usage": "NOT LOADED / NOT USED",
            },
        ]
    )
    metadata = {
        "partition_manifest": manifest,
        "model_selection_row_id_sha256": _row_id_hash(selection_ids),
        "calibration_row_id_sha256": _row_id_hash(calibration_ids),
        "threshold_row_id_sha256": _row_id_hash(threshold_ids),
    }
    return model_selection, calibration, report, metadata


def _feature_target(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    required = {"_row_id", "Exited", *BASE_FEATURES}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"학습/평가 필수 컬럼 누락: {missing}")
    return (
        frame[BASE_FEATURES].reset_index(drop=True),
        frame["Exited"].astype(int).reset_index(drop=True),
        frame["_row_id"].to_numpy(dtype=np.int64),
    )


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _make_platt_model() -> LogisticRegression:
    return LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        tol=1e-8,
    )


def _make_isotonic_model() -> IsotonicRegression:
    return IsotonicRegression(
        y_min=1e-6,
        y_max=1 - 1e-6,
        out_of_bounds="clip",
    )


def fit_calibrator(
    method: str,
    raw_probabilities: np.ndarray,
    y: pd.Series | np.ndarray,
):
    if method == "raw":
        return None
    if method == "platt":
        model = _make_platt_model()
        model.fit(_logit(raw_probabilities).reshape(-1, 1), y)
        return model
    if method == "isotonic":
        model = _make_isotonic_model()
        model.fit(np.asarray(raw_probabilities, dtype=float), y)
        return model
    raise KeyError(f"알 수 없는 calibration method: {method}")


def apply_calibrator(
    method: str,
    calibrator,
    raw_probabilities: np.ndarray,
) -> np.ndarray:
    raw = np.asarray(raw_probabilities, dtype=float)
    if method == "raw":
        return np.clip(raw, 1e-6, 1 - 1e-6)
    if method == "platt":
        return np.asarray(
            calibrator.predict_proba(_logit(raw).reshape(-1, 1))
        )[:, 1]
    if method == "isotonic":
        return np.asarray(calibrator.predict(raw), dtype=float)
    raise KeyError(f"알 수 없는 calibration method: {method}")


@dataclass
class CalibratedEnsembleBundle:
    """Serializable fixed three-model ensemble and its selected calibrator."""

    preprocessor: object
    catboost: object
    lightgbm: object
    xgboost: object
    catboost_category_fill: dict[str, str]
    catboost_numeric_fill: dict[str, float]
    calibration_method: str = "raw"
    calibrator: object | None = None
    feature_names: tuple[str, ...] = tuple(BASE_FEATURES)
    catboost_weight: float = 1 / 3
    lightgbm_weight: float = 1 / 3
    xgboost_weight: float = 1 / 3

    def _catboost_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X[list(self.feature_names)].copy()
        for column in CAT_COLS:
            frame[column] = (
                frame[column]
                .astype("string")
                .fillna(self.catboost_category_fill[column])
                .astype(str)
            )
        for column in [c for c in self.feature_names if c not in CAT_COLS]:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            ).fillna(self.catboost_numeric_fill[column])
        return frame

    def raw_probability(self, X: pd.DataFrame) -> np.ndarray:
        missing = sorted(set(self.feature_names).difference(X.columns))
        if missing:
            raise ValueError(f"추론 피처 누락: {missing}")
        transformed = self.preprocessor.transform(X[list(self.feature_names)])
        catboost_probability = np.asarray(
            self.catboost.predict_proba(self._catboost_frame(X))
        )[:, 1]
        lightgbm_probability = np.asarray(
            self.lightgbm.predict_proba(transformed)
        )[:, 1]
        xgboost_probability = np.asarray(
            self.xgboost.predict_proba(transformed)
        )[:, 1]
        return (
            self.catboost_weight * catboost_probability
            + self.lightgbm_weight * lightgbm_probability
            + self.xgboost_weight * xgboost_probability
        )

    def predict_probability(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.raw_probability(X)
        return apply_calibrator(
            self.calibration_method,
            self.calibrator,
            raw,
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.predict_probability(X)
        return np.column_stack([1 - positive, positive])


def fit_fixed_ensemble(
    model_selection: pd.DataFrame,
    best_params: dict,
    catboost_weight: float = 1 / 3,
    lightgbm_weight: float = 1 / 3,
    xgboost_weight: float = 1 / 3,
    random_state: int = RANDOM_STATE,
) -> tuple[CalibratedEnsembleBundle, dict]:
    X_train, y_train, _ = _feature_target(model_selection)
    missing_models = sorted(set(BASE_MODELS).difference(best_params))
    if missing_models:
        raise RuntimeError(f"05 best params 누락: {missing_models}")

    preprocessor = make_preprocessor(X_train, scaled_numeric=False)
    transform_start = time.perf_counter()
    transformed = preprocessor.fit_transform(X_train)
    transform_seconds = time.perf_counter() - transform_start

    fitted: dict[str, object] = {}
    fit_seconds: dict[str, float] = {}
    for model_name in ["LightGBM", "XGBoost"]:
        estimator = _make_fixed_estimator(
            model_name,
            best_params[model_name],
            random_state,
        )
        start = time.perf_counter()
        estimator.fit(transformed, y_train)
        fit_seconds[model_name] = time.perf_counter() - start
        fitted[model_name] = estimator

    category_fill: dict[str, str] = {}
    numeric_fill: dict[str, float] = {}
    catboost_train = X_train.copy()
    for column in CAT_COLS:
        mode = catboost_train[column].mode(dropna=True)
        fill_value = str(mode.iloc[0]) if not mode.empty else "__MISSING__"
        category_fill[column] = fill_value
        catboost_train[column] = (
            catboost_train[column]
            .astype("string")
            .fillna(fill_value)
            .astype(str)
        )
    for column in [c for c in X_train.columns if c not in CAT_COLS]:
        median = float(
            pd.to_numeric(X_train[column], errors="coerce").median()
        )
        numeric_fill[column] = median
        catboost_train[column] = pd.to_numeric(
            catboost_train[column],
            errors="coerce",
        ).fillna(median)
    catboost = _make_fixed_estimator(
        "CatBoost",
        best_params["CatBoost"],
        random_state,
    )
    start = time.perf_counter()
    catboost.fit(catboost_train, y_train, cat_features=CAT_COLS)
    fit_seconds["CatBoost"] = time.perf_counter() - start
    fitted["CatBoost"] = catboost

    bundle = CalibratedEnsembleBundle(
        preprocessor=preprocessor,
        catboost=fitted["CatBoost"],
        lightgbm=fitted["LightGBM"],
        xgboost=fitted["XGBoost"],
        catboost_category_fill=category_fill,
        catboost_numeric_fill=numeric_fill,
        catboost_weight=float(catboost_weight),
        lightgbm_weight=float(lightgbm_weight),
        xgboost_weight=float(xgboost_weight),
    )
    timing = {
        "preprocessor_fit_seconds": transform_seconds,
        "catboost_fit_seconds": fit_seconds["CatBoost"],
        "lightgbm_fit_seconds": fit_seconds["LightGBM"],
        "xgboost_fit_seconds": fit_seconds["XGBoost"],
        "total_fit_seconds": (
            transform_seconds
            + fit_seconds["CatBoost"]
            + fit_seconds["LightGBM"]
            + fit_seconds["XGBoost"]
        ),
    }
    return bundle, timing


def reliability_table(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    method: str,
    n_bins: int = DEFAULT_BINS,
) -> pd.DataFrame:
    y_array = np.asarray(y_true, dtype=float)
    probability = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_number = np.clip(
        np.digitize(probability, edges[1:-1], right=True),
        0,
        n_bins - 1,
    )
    rows = []
    for index in range(n_bins):
        mask = bin_number == index
        count = int(mask.sum())
        if count:
            predicted = float(probability[mask].mean())
            observed = float(y_array[mask].mean())
            standard_error = float(
                np.sqrt(observed * (1 - observed) / count)
            )
        else:
            predicted = np.nan
            observed = np.nan
            standard_error = np.nan
        rows.append(
            {
                "method": method,
                "bin": index + 1,
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "count": count,
                "mean_predicted": predicted,
                "observed_rate": observed,
                "observed_ci_lower": (
                    max(0.0, observed - 1.96 * standard_error)
                    if count
                    else np.nan
                ),
                "observed_ci_upper": (
                    min(1.0, observed + 1.96 * standard_error)
                    if count
                    else np.nan
                ),
                "absolute_gap": (
                    abs(observed - predicted) if count else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    reliability: pd.DataFrame,
) -> float:
    nonempty = reliability[reliability["count"].gt(0)]
    total = nonempty["count"].sum()
    if total == 0:
        return np.nan
    return float(
        (
            nonempty["count"]
            / total
            * nonempty["absolute_gap"]
        ).sum()
    )


def _calibration_intercept_slope(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    model = _make_platt_model()
    model.fit(_logit(probabilities).reshape(-1, 1), y_true)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def calibration_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    method: str,
    n_bins: int = DEFAULT_BINS,
) -> tuple[dict, pd.DataFrame]:
    probability = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-6,
        1 - 1e-6,
    )
    y_array = np.asarray(y_true, dtype=int)
    reliability = reliability_table(
        y_array,
        probability,
        method=method,
        n_bins=n_bins,
    )
    intercept, slope = _calibration_intercept_slope(
        y_array,
        probability,
    )
    prevalence = float(y_array.mean())
    brier = float(brier_score_loss(y_array, probability))
    null_brier = prevalence * (1 - prevalence)
    metrics = {
        "method": method,
        "rows": int(len(y_array)),
        "actual_rate": prevalence,
        "mean_probability": float(probability.mean()),
        "brier_score": brier,
        "brier_skill_score": float(1 - brier / null_brier),
        "log_loss": float(log_loss(y_array, probability)),
        "ece_15bin": expected_calibration_error(reliability),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "pr_auc": float(average_precision_score(y_array, probability)),
        "roc_auc": float(roc_auc_score(y_array, probability)),
    }
    return metrics, reliability


def cross_fit_calibrators(
    raw_probabilities: np.ndarray,
    y: pd.Series,
    row_ids: np.ndarray,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    callback: Callable[[str, dict], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if n_splits < 3:
        raise ValueError("calibration cross-fitting은 최소 3-fold가 필요합니다.")
    raw = np.asarray(raw_probabilities, dtype=float)
    if len(raw) != len(y) or len(raw) != len(row_ids):
        raise ValueError("raw probability, y, row_id 길이가 다릅니다.")

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    oof = {
        method: np.full(len(y), np.nan, dtype=float)
        for method in CALIBRATION_METHODS
    }
    oof["raw"] = np.clip(raw, 1e-6, 1 - 1e-6)
    fold_rows = []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(raw, y),
        start=1,
    ):
        for method in ["platt", "isotonic"]:
            calibrator = fit_calibrator(
                method,
                raw[train_idx],
                y.iloc[train_idx],
            )
            oof[method][valid_idx] = apply_calibrator(
                method,
                calibrator,
                raw[valid_idx],
            )
        for method in CALIBRATION_METHODS:
            metrics, _ = calibration_metrics(
                y.iloc[valid_idx],
                oof[method][valid_idx],
                method=method,
            )
            fold_rows.append(
                {
                    "fold": fold,
                    "train_rows": int(len(train_idx)),
                    "valid_rows": int(len(valid_idx)),
                    **metrics,
                }
            )
        if callback:
            lookup = {
                row["method"]: row
                for row in fold_rows
                if row["fold"] == fold
            }
            callback(
                "calibration_fold_complete",
                {
                    "fold": fold,
                    "n_splits": n_splits,
                    "raw_brier": lookup["raw"]["brier_score"],
                    "platt_brier": lookup["platt"]["brier_score"],
                    "isotonic_brier": lookup["isotonic"]["brier_score"],
                    "raw_log_loss": lookup["raw"]["log_loss"],
                    "platt_log_loss": lookup["platt"]["log_loss"],
                    "isotonic_log_loss": lookup["isotonic"]["log_loss"],
                },
            )

    for method, probabilities in oof.items():
        if np.isnan(probabilities).any():
            raise RuntimeError(f"{method} calibration OOF 예측에 빈 행이 있습니다.")

    prediction_frame = pd.DataFrame(
        {
            "row_id": row_ids,
            "y_true": y.to_numpy(dtype=int),
            **{
                f"probability_{method}": probabilities
                for method, probabilities in oof.items()
            },
        }
    )
    summary_rows = []
    reliability_parts = []
    for method in CALIBRATION_METHODS:
        metrics, reliability = calibration_metrics(
            y,
            oof[method],
            method=method,
        )
        summary_rows.append(metrics)
        reliability_parts.append(reliability)
    summary = pd.DataFrame(summary_rows).sort_values(
        ["brier_score", "log_loss"],
        ignore_index=True,
    )
    folds = pd.DataFrame(fold_rows)
    reliability = pd.concat(reliability_parts, ignore_index=True)
    return prediction_frame, folds, summary, reliability


def compare_calibration_methods(
    prediction_frame: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    minimum_brier_improvement: float = 0.0001,
    minimum_positive_folds: int = 4,
    max_log_loss_degradation: float = 0.0001,
    max_pr_auc_degradation: float = 0.0002,
    max_roc_auc_degradation: float = 0.0001,
) -> pd.DataFrame:
    raw_summary = summary[summary["method"].eq("raw")].iloc[0]
    raw_brier_loss = (
        prediction_frame["probability_raw"]
        - prediction_frame["y_true"]
    ).pow(2)
    raw_log_loss = -(
        prediction_frame["y_true"]
        * np.log(
            np.clip(
                prediction_frame["probability_raw"],
                1e-6,
                1 - 1e-6,
            )
        )
        + (1 - prediction_frame["y_true"])
        * np.log(
            np.clip(
                1 - prediction_frame["probability_raw"],
                1e-6,
                1 - 1e-6,
            )
        )
    )
    fold_pivot = fold_metrics.pivot(
        index="fold",
        columns="method",
        values="brier_score",
    )
    fold_pr_auc = fold_metrics.groupby("method")["pr_auc"].mean()
    raw_fold_pr_auc = float(fold_pr_auc["raw"])
    fold_roc_auc = fold_metrics.groupby("method")["roc_auc"].mean()
    raw_fold_roc_auc = float(fold_roc_auc["raw"])
    rows = []
    for _, method_summary in summary.iterrows():
        method = str(method_summary["method"])
        probability = prediction_frame[f"probability_{method}"]
        brier_loss = (
            probability - prediction_frame["y_true"]
        ).pow(2)
        method_log_loss = -(
            prediction_frame["y_true"]
            * np.log(np.clip(probability, 1e-6, 1 - 1e-6))
            + (1 - prediction_frame["y_true"])
            * np.log(np.clip(1 - probability, 1e-6, 1 - 1e-6))
        )
        brier_difference = raw_brier_loss - brier_loss
        log_loss_difference = raw_log_loss - method_log_loss
        brier_se = float(
            brier_difference.std(ddof=1) / np.sqrt(len(brier_difference))
        )
        mean_brier_improvement = float(brier_difference.mean())
        if method == "raw":
            positive_folds = 0
            passes_rule = True
        else:
            positive_folds = int(
                (fold_pivot["raw"] - fold_pivot[method]).gt(0).sum()
            )
            passes_rule = bool(
                mean_brier_improvement >= minimum_brier_improvement
                and positive_folds >= minimum_positive_folds
                and (
                    float(raw_summary["log_loss"])
                    - float(method_summary["log_loss"])
                )
                >= -max_log_loss_degradation
                and (
                    float(fold_pr_auc[method]) - raw_fold_pr_auc
                ) >= -max_pr_auc_degradation
                and (
                    float(fold_roc_auc[method]) - raw_fold_roc_auc
                ) >= -max_roc_auc_degradation
            )
        rows.append(
            {
                "method": method,
                "brier_score": float(method_summary["brier_score"]),
                "brier_improvement_vs_raw": mean_brier_improvement,
                "brier_improvement_ci_lower": (
                    mean_brier_improvement - 1.96 * brier_se
                ),
                "brier_improvement_ci_upper": (
                    mean_brier_improvement + 1.96 * brier_se
                ),
                "positive_brier_folds": positive_folds,
                "log_loss": float(method_summary["log_loss"]),
                "log_loss_improvement_vs_raw": float(
                    log_loss_difference.mean()
                ),
                "ece_15bin": float(method_summary["ece_15bin"]),
                "pr_auc": float(method_summary["pr_auc"]),
                "fold_mean_pr_auc": float(fold_pr_auc[method]),
                "pr_auc_delta_vs_raw": float(
                    fold_pr_auc[method] - raw_fold_pr_auc
                ),
                "roc_auc": float(method_summary["roc_auc"]),
                "fold_mean_roc_auc": float(fold_roc_auc[method]),
                "roc_auc_delta_vs_raw": float(
                    fold_roc_auc[method] - raw_fold_roc_auc
                ),
                "passes_calibration_rule": passes_rule,
            }
        )
    return pd.DataFrame(rows).sort_values(
        [
            "passes_calibration_rule",
            "brier_score",
            "log_loss",
        ],
        ascending=[False, True, True],
        ignore_index=True,
    )


def select_calibration_method(comparison: pd.DataFrame) -> tuple[str, str]:
    eligible = comparison[
        comparison["passes_calibration_rule"]
        & comparison["method"].ne("raw")
    ]
    if eligible.empty:
        return (
            "raw",
            "보정법이 최소 Brier 개선·fold 일관성·Log loss와 ROC/PR-AUC "
            "guardrail을 동시에 통과하지 못해 원시 확률을 유지합니다.",
        )
    selected = str(
        eligible.sort_values(
            ["brier_score", "log_loss"],
            ascending=True,
        ).iloc[0]["method"]
    )
    return (
        selected,
        f"{selected}가 사전 정의한 calibration 채택 기준을 통과하고 "
        "통과 후보 중 Brier score가 가장 낮습니다.",
    )


def _manifest_payload(
    partition_metadata: dict,
    best_params: dict,
    ensemble_selection: dict,
    n_splits: int,
    random_state: int,
    selection_rule: dict,
) -> dict:
    fixed_parameters = {
        name: best_params[name]["params"] for name in BASE_MODELS
    }
    return {
        "calibration_version": CALIBRATION_VERSION,
        "model_selection_row_id_sha256": partition_metadata[
            "model_selection_row_id_sha256"
        ],
        "calibration_row_id_sha256": partition_metadata[
            "calibration_row_id_sha256"
        ],
        "threshold_row_id_sha256": partition_metadata[
            "threshold_row_id_sha256"
        ],
        "n_splits": int(n_splits),
        "random_state": int(random_state),
        "base_candidate": ensemble_selection["selected_candidate"],
        "base_weights": {
            "CatBoost": ensemble_selection["catboost_weight"],
            "LightGBM": ensemble_selection["lightgbm_weight"],
            "XGBoost": ensemble_selection["xgboost_weight"],
        },
        "fixed_iterations": {
            name: _resolved_iterations(best_params[name])
            for name in BASE_MODELS
        },
        "fixed_parameters": fixed_parameters,
        "best_params_sha256": _json_hash(fixed_parameters),
        "calibration_methods": CALIBRATION_METHODS,
        "selection_rule": selection_rule,
        "policy": (
            "Base models fit on model_selection only. Calibrators are selected "
            "with cross-fitted predictions inside calibration only. Threshold "
            "and sealed Test labels/features are not used."
        ),
    }


def run_probability_calibration(
    model_selection: pd.DataFrame,
    calibration: pd.DataFrame,
    partition_metadata: dict,
    tuning_output_dir: Path,
    ensemble_output_dir: Path,
    output_dir: Path,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    minimum_brier_improvement: float = 0.0001,
    minimum_positive_folds: int = 4,
    max_log_loss_degradation: float = 0.0001,
    max_pr_auc_degradation: float = 0.0002,
    max_roc_auc_degradation: float = 0.0001,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    best_params = load_best_params(tuning_output_dir)
    ensemble_selection = load_ensemble_selection(ensemble_output_dir)
    selection_rule = {
        "minimum_brier_improvement": minimum_brier_improvement,
        "minimum_positive_folds": minimum_positive_folds,
        "max_log_loss_degradation": max_log_loss_degradation,
        "max_pr_auc_degradation": max_pr_auc_degradation,
        "max_roc_auc_degradation": max_roc_auc_degradation,
    }
    manifest = _manifest_payload(
        partition_metadata,
        best_params,
        ensemble_selection,
        n_splits,
        random_state,
        selection_rule,
    )
    manifest_path = output_dir / "run_manifest.json"
    complete_paths = [
        output_dir / "calibration_summary.csv",
        output_dir / "calibration_method_comparison.csv",
        output_dir / "calibration_selection.json",
        output_dir / "calibrated_ensemble.joblib",
    ]
    if resume and manifest_path.exists() and all(
        path.exists() for path in complete_paths
    ):
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise RuntimeError(
                "기존 07 결과와 현재 데이터/파라미터/선택 규칙이 다릅니다. "
                "다른 output_dir를 사용하세요."
            )
        if callback:
            callback("calibration_resume", {"output_dir": str(output_dir)})
        return pd.read_csv(output_dir / "calibration_summary.csv")

    if callback:
        callback(
            "base_fit_start",
            {
                "train_rows": len(model_selection),
                "calibration_rows": len(calibration),
            },
        )
    bundle, timing = fit_fixed_ensemble(
        model_selection,
        best_params,
        catboost_weight=ensemble_selection["catboost_weight"],
        lightgbm_weight=ensemble_selection["lightgbm_weight"],
        xgboost_weight=ensemble_selection["xgboost_weight"],
        random_state=random_state,
    )
    X_calibration, y_calibration, row_ids = _feature_target(calibration)
    predict_start = time.perf_counter()
    raw_probabilities = bundle.raw_probability(X_calibration)
    timing["calibration_predict_seconds"] = (
        time.perf_counter() - predict_start
    )
    if callback:
        callback("base_fit_complete", timing)

    predictions, fold_metrics, summary, reliability = (
        cross_fit_calibrators(
            raw_probabilities,
            y_calibration,
            row_ids,
            n_splits=n_splits,
            random_state=random_state,
            callback=callback,
        )
    )
    comparison = compare_calibration_methods(
        predictions,
        fold_metrics,
        summary,
        minimum_brier_improvement=minimum_brier_improvement,
        minimum_positive_folds=minimum_positive_folds,
        max_log_loss_degradation=max_log_loss_degradation,
        max_pr_auc_degradation=max_pr_auc_degradation,
        max_roc_auc_degradation=max_roc_auc_degradation,
    )
    selected_method, reason = select_calibration_method(comparison)
    final_calibrator = fit_calibrator(
        selected_method,
        raw_probabilities,
        y_calibration,
    )
    bundle.calibration_method = selected_method
    bundle.calibrator = final_calibrator

    predictions.to_csv(
        output_dir / "calibration_oof_predictions.csv",
        index=False,
    )
    fold_metrics.to_csv(
        output_dir / "calibration_fold_metrics.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "calibration_summary.csv",
        index=False,
    )
    comparison.to_csv(
        output_dir / "calibration_method_comparison.csv",
        index=False,
    )
    reliability.to_csv(
        output_dir / "reliability_bins.csv",
        index=False,
    )
    pd.DataFrame([timing]).to_csv(
        output_dir / "base_model_timing.csv",
        index=False,
    )
    selection = {
        "selected_method": selected_method,
        "reason": reason,
        "base_candidate": ensemble_selection["selected_candidate"],
        "base_weights": {
            "CatBoost": ensemble_selection["catboost_weight"],
            "LightGBM": ensemble_selection["lightgbm_weight"],
            "XGBoost": ensemble_selection["xgboost_weight"],
        },
        "selection_rule": selection_rule,
        "threshold_policy": (
            "Threshold partition remains untouched. Threshold selection is "
            "deferred to stage 08."
        ),
    }
    (output_dir / "calibration_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    joblib.dump(bundle, output_dir / "calibrated_ensemble.joblib")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if callback:
        callback(
            "calibration_selected",
            {
                "selected_method": selected_method,
                "reason": reason,
                "raw_brier": float(
                    summary.loc[
                        summary["method"].eq("raw"), "brier_score"
                    ].iloc[0]
                ),
                "selected_brier": float(
                    summary.loc[
                        summary["method"].eq(selected_method), "brier_score"
                    ].iloc[0]
                ),
            },
        )
    return summary


def load_calibrated_ensemble(output_dir: Path) -> CalibratedEnsembleBundle:
    path = output_dir / "calibrated_ensemble.joblib"
    if not path.exists():
        raise FileNotFoundError("07 calibrated ensemble artifact가 없습니다.")
    return joblib.load(path)
