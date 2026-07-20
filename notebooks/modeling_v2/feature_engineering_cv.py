"""ROC-AUC-first feature ablation on the model-selection partition only."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from baseline_cv import CAT_COLS, RANDOM_STATE, feature_target, get_model_specs


TOP_MODELS = ["CatBoost", "LightGBM", "XGBoost"]
ENGINEERED_CATEGORICALS = [
    "AgeBand",
    "ProductGroup",
    "ProductActivity",
    "AgeProductGroup",
    "GeoGender",
    "AgeActiveGroup",
]

FEATURE_SET_GROUPS = {
    "baseline": (),
    "nonlinear_bins": ("nonlinear",),
    "interactions": ("interactions",),
    "ratios_logs": ("ratios_logs",),
    "all_engineered": ("nonlinear", "interactions", "ratios_logs"),
}

FEATURE_SET_DESCRIPTIONS = {
    "baseline": "원본 피처만 사용",
    "nonlinear_bins": "연령·상품수 구간, 잔액 0 여부 등 비선형 경계",
    "interactions": "상품수×활동성, 연령대×상품수, 국가×성별 등 상호작용",
    "ratios_logs": "잔액/상품수, 잔액/연봉, 거래기간/나이 및 로그 변환",
    "all_engineered": "위 세 묶음을 모두 결합",
}


def _age_band(age: pd.Series) -> pd.Series:
    return pd.cut(
        age,
        bins=[17, 29, 39, 49, 59, np.inf],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    ).astype("string")


def _product_group(products: pd.Series) -> pd.Series:
    return pd.Series(
        np.select(
            [products.eq(1), products.eq(2), products.ge(3)],
            ["1", "2", "3+"],
            default="unknown",
        ),
        index=products.index,
        dtype="string",
    )


def engineer_features(X: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Create deterministic features without target information or fitted statistics."""
    if feature_set not in FEATURE_SET_GROUPS:
        raise KeyError(f"알 수 없는 feature_set: {feature_set}")

    result = X.copy()
    groups = FEATURE_SET_GROUPS[feature_set]
    if not groups:
        return result

    age_band = _age_band(result["Age"])
    product_group = _product_group(result["NumOfProducts"])
    active = result["IsActiveMember"].fillna(0).round().astype("Int64").astype("string")

    if "nonlinear" in groups:
        result["AgeBand"] = age_band
        result["ProductGroup"] = product_group
        result["IsYoung"] = result["Age"].lt(30).astype("int8")
        result["IsRiskAge40to59"] = result["Age"].between(40, 59, inclusive="both").astype("int8")
        result["IsSenior"] = result["Age"].ge(60).astype("int8")
        result["IsZeroBalance"] = result["Balance"].eq(0).astype("int8")
        result["HasManyProducts"] = result["NumOfProducts"].ge(3).astype("int8")

    if "interactions" in groups:
        result["ProductActivity"] = (
            "products_" + product_group.fillna("missing") + "_active_" + active.fillna("missing")
        )
        result["HighProductInactive"] = (
            result["NumOfProducts"].ge(3) & result["IsActiveMember"].eq(0)
        ).astype("int8")
        result["AgeProductGroup"] = age_band.fillna("missing") + "_products_" + product_group.fillna("missing")
        result["GeoGender"] = (
            result["Geography"].astype("string").fillna("missing")
            + "_"
            + result["Gender"].astype("string").fillna("missing")
        )
        result["GermanyInactive"] = (
            result["Geography"].eq("Germany") & result["IsActiveMember"].eq(0)
        ).astype("int8")
        result["AgeActiveGroup"] = age_band.fillna("missing") + "_active_" + active.fillna("missing")

    if "ratios_logs" in groups:
        products_safe = result["NumOfProducts"].replace(0, np.nan)
        salary_safe = result["EstimatedSalary"].abs().add(1.0)
        age_safe = result["Age"].replace(0, np.nan)
        result["BalancePerProduct"] = result["Balance"] / products_safe
        result["SalaryPerProduct"] = result["EstimatedSalary"] / products_safe
        result["BalanceSalaryRatio"] = result["Balance"] / salary_safe
        result["TenureAgeRatio"] = result["Tenure"] / age_safe
        result["LogBalance"] = np.log1p(result["Balance"].clip(lower=0))
        result["LogEstimatedSalary"] = np.log1p(result["EstimatedSalary"].clip(lower=0))

    numeric_cols = result.select_dtypes(include=[np.number]).columns
    result[numeric_cols] = result[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return result


def feature_catalog() -> pd.DataFrame:
    rows = [
        ("nonlinear_bins", "AgeBand", "연령의 비선형 위험 구간"),
        ("nonlinear_bins", "ProductGroup", "상품 1개/2개/3개 이상 구분"),
        ("nonlinear_bins", "IsYoung", "30세 미만 여부"),
        ("nonlinear_bins", "IsRiskAge40to59", "40~59세 여부"),
        ("nonlinear_bins", "IsSenior", "60세 이상 여부"),
        ("nonlinear_bins", "IsZeroBalance", "계좌 잔액 0 여부"),
        ("nonlinear_bins", "HasManyProducts", "상품 3개 이상 여부"),
        ("interactions", "ProductActivity", "상품 그룹×활동 회원"),
        ("interactions", "HighProductInactive", "상품 3개 이상×비활동"),
        ("interactions", "AgeProductGroup", "연령대×상품 그룹"),
        ("interactions", "GeoGender", "국가×성별"),
        ("interactions", "GermanyInactive", "독일×비활동"),
        ("interactions", "AgeActiveGroup", "연령대×활동 회원"),
        ("ratios_logs", "BalancePerProduct", "상품당 잔액"),
        ("ratios_logs", "SalaryPerProduct", "상품당 추정 연봉"),
        ("ratios_logs", "BalanceSalaryRatio", "연봉 대비 잔액"),
        ("ratios_logs", "TenureAgeRatio", "나이 대비 거래기간"),
        ("ratios_logs", "LogBalance", "잔액 로그 변환"),
        ("ratios_logs", "LogEstimatedSalary", "추정 연봉 로그 변환"),
    ]
    return pd.DataFrame(rows, columns=["feature_set", "feature", "reason"])


def _categorical_columns(X: pd.DataFrame) -> list[str]:
    candidates = [*CAT_COLS, *ENGINEERED_CATEGORICALS]
    return [col for col in candidates if col in X.columns]


def _make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = _categorical_columns(X)
    num_cols = [col for col in X.columns if col not in cat_cols]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, num_cols), ("categorical", categorical, cat_cols)],
        remainder="drop",
    )


def _catboost_fold_data(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train = X_train.copy()
    valid = X_valid.copy()
    cat_cols = _categorical_columns(train)
    for col in cat_cols:
        mode = train[col].mode(dropna=True)
        fill_value = str(mode.iloc[0]) if not mode.empty else "__MISSING__"
        train[col] = train[col].fillna(fill_value).astype(str)
        valid[col] = valid[col].fillna(fill_value).astype(str)
    for col in [c for c in train.columns if c not in cat_cols]:
        median = train[col].median()
        train[col] = train[col].fillna(median)
        valid[col] = valid[col].fillna(median)
    return train, valid, cat_cols


def _scores(model: object, X_valid: pd.DataFrame | np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(X_valid))[:, 1]


def summarize_feature_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    if fold_results.empty:
        return pd.DataFrame()
    metric_cols = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "fit_seconds",
        "predict_seconds",
        "feature_count",
    ]
    summary = (
        fold_results.groupby(["feature_set", "model"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["roc_auc", "pr_auc", "f1"], ascending=False)
        .reset_index(drop=True)
    )
    return summary


def compare_to_baseline(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    metric_names = ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    baseline = summary[summary["feature_set"].eq("baseline")][
        ["model", *metric_names]
    ].copy()
    baseline = baseline.rename(
        columns={metric: f"{metric}_baseline" for metric in metric_names}
    )
    comparison = summary.merge(baseline, on="model", how="left")
    for metric in metric_names:
        comparison[f"{metric}_delta"] = (
            comparison[metric] - comparison[f"{metric}_baseline"]
        )
    return comparison.sort_values(
        ["roc_auc_delta", "pr_auc_delta"],
        ascending=False,
    ).reset_index(drop=True)


def paired_fold_comparison(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Summarize same-fold deltas against each model's baseline."""
    if fold_results.empty:
        return pd.DataFrame()
    baseline = fold_results[fold_results["feature_set"].eq("baseline")][
        ["model", "fold", "roc_auc", "pr_auc"]
    ].rename(
        columns={
            "roc_auc": "baseline_roc_auc",
            "pr_auc": "baseline_pr_auc",
        }
    )
    merged = fold_results.merge(baseline, on=["model", "fold"], how="left")
    merged["roc_auc_delta"] = merged["roc_auc"] - merged["baseline_roc_auc"]
    merged["pr_auc_delta"] = merged["pr_auc"] - merged["baseline_pr_auc"]
    rows = []
    for (feature_set, model), group in merged.groupby(["feature_set", "model"]):
        roc_delta = group["roc_auc_delta"].to_numpy(dtype=float)
        pr_delta = group["pr_auc_delta"].to_numpy(dtype=float)
        rows.append(
            {
                "feature_set": feature_set,
                "model": model,
                "paired_folds": int(len(group)),
                "mean_roc_auc_delta": float(np.mean(roc_delta)),
                "median_roc_auc_delta": float(np.median(roc_delta)),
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


def _paths(output_dir: Path) -> tuple[Path, Path, Path, Path]:
    return (
        output_dir / "feature_engineering_cv_folds.csv",
        output_dir / "feature_engineering_confusion_matrices.csv",
        output_dir / "feature_engineering_cv_summary.csv",
        output_dir / "feature_engineering_comparison.csv",
    )


def _write_checkpoint(rows: list[dict], confusion_rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_path, confusion_path, summary_path, comparison_path = _paths(output_dir)
    folds = pd.DataFrame(rows)
    confusions = pd.DataFrame(confusion_rows)
    summary = summarize_feature_results(folds)
    folds.to_csv(fold_path, index=False)
    confusions.to_csv(confusion_path, index=False)
    summary.to_csv(summary_path, index=False)
    compare_to_baseline(summary).to_csv(comparison_path, index=False)
    paired_fold_comparison(folds).to_csv(
        output_dir / "feature_engineering_paired_deltas.csv",
        index=False,
    )


def load_feature_results(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_path, confusion_path, _, _ = _paths(output_dir)
    folds = pd.read_csv(fold_path) if fold_path.exists() else pd.DataFrame()
    confusions = pd.read_csv(confusion_path) if confusion_path.exists() else pd.DataFrame()
    return folds, confusions


def seed_baseline_results(
    baseline_output_dir: Path,
    feature_output_dir: Path,
    model_names: Iterable[str] = TOP_MODELS,
) -> None:
    """Copy matching baseline fold results into the feature experiment checkpoint."""
    feature_output_dir.mkdir(parents=True, exist_ok=True)
    baseline_folds = pd.read_csv(baseline_output_dir / "baseline_cv_folds.csv")
    baseline_confusions = pd.read_csv(baseline_output_dir / "baseline_confusion_matrices.csv")
    wanted = set(model_names)
    baseline_folds = baseline_folds[baseline_folds["model"].isin(wanted)].copy()
    baseline_confusions = baseline_confusions[baseline_confusions["model"].isin(wanted)].copy()
    if baseline_folds.empty:
        raise RuntimeError("상위 모델의 baseline 결과를 찾지 못했습니다.")

    baseline_folds.insert(0, "feature_set", "baseline")
    baseline_folds["feature_count"] = 10
    baseline_confusions.insert(0, "feature_set", "baseline")

    existing_folds, existing_confusions = load_feature_results(feature_output_dir)
    if not existing_folds.empty:
        existing_folds = existing_folds[existing_folds["feature_set"].ne("baseline")]
    if not existing_confusions.empty:
        existing_confusions = existing_confusions[existing_confusions["feature_set"].ne("baseline")]

    folds = pd.concat([baseline_folds, existing_folds], ignore_index=True)
    confusions = pd.concat([baseline_confusions, existing_confusions], ignore_index=True)
    _write_checkpoint(folds.to_dict("records"), confusions.to_dict("records"), feature_output_dir)


def run_feature_engineering_cv(
    development: pd.DataFrame,
    output_dir: Path,
    feature_sets: Iterable[str],
    model_names: Iterable[str] = TOP_MODELS,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_sets = list(feature_sets)
    unknown_sets = sorted(set(requested_sets).difference(FEATURE_SET_GROUPS))
    if unknown_sets:
        raise KeyError(f"알 수 없는 feature_set: {unknown_sets}")

    specs = get_model_specs(random_state)
    requested_models = list(model_names)
    unknown_models = sorted(set(requested_models).difference(specs))
    if unknown_models:
        raise KeyError(f"알 수 없는 모델: {unknown_models}")

    X, y = feature_target(development)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(X, y))
    saved_folds, saved_confusions = load_feature_results(output_dir)
    rows = saved_folds.to_dict("records") if resume and not saved_folds.empty else []
    confusion_rows = (
        saved_confusions.to_dict("records") if resume and not saved_confusions.empty else []
    )
    completed = {
        (str(row["feature_set"]), str(row["model"]), int(row["fold"])) for row in rows
    }

    for feature_set in requested_sets:
        for model_name in requested_models:
            spec = specs[model_name]
            for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
                key = (feature_set, model_name, fold_number)
                if key in completed:
                    if callback:
                        callback(
                            "skip",
                            {
                                "feature_set": feature_set,
                                "model": model_name,
                                "fold": fold_number,
                                "n_splits": n_splits,
                            },
                        )
                    continue

                # Split first, then create deterministic features independently on each side.
                X_train = engineer_features(X.iloc[train_idx], feature_set)
                X_valid = engineer_features(X.iloc[valid_idx], feature_set)
                y_train = y.iloc[train_idx]
                y_valid = y.iloc[valid_idx]
                feature_count = X_train.shape[1]

                if callback:
                    callback(
                        "start",
                        {
                            "feature_set": feature_set,
                            "model": model_name,
                            "fold": fold_number,
                            "n_splits": n_splits,
                            "train_rows": len(train_idx),
                            "valid_rows": len(valid_idx),
                            "feature_count": feature_count,
                        },
                    )

                if spec.native_catboost:
                    X_train_fit, X_valid_fit, cat_cols = _catboost_fold_data(X_train, X_valid)
                    model = clone(spec.estimator)
                    fit_start = time.perf_counter()
                    model.fit(X_train_fit, y_train, cat_features=cat_cols)
                    fit_seconds = time.perf_counter() - fit_start
                else:
                    preprocessor = _make_preprocessor(X_train)
                    model = Pipeline(
                        [("preprocessor", preprocessor), ("model", clone(spec.estimator))]
                    )
                    fit_start = time.perf_counter()
                    model.fit(X_train, y_train)
                    fit_seconds = time.perf_counter() - fit_start
                    X_valid_fit = X_valid

                predict_start = time.perf_counter()
                predictions = np.asarray(model.predict(X_valid_fit)).astype(int).ravel()
                scores = _scores(model, X_valid_fit)
                predict_seconds = time.perf_counter() - predict_start
                tn, fp, fn, tp = confusion_matrix(
                    y_valid, predictions, labels=[0, 1]
                ).ravel()

                result = {
                    "feature_set": feature_set,
                    "model": model_name,
                    "fold": fold_number,
                    "train_rows": len(train_idx),
                    "valid_rows": len(valid_idx),
                    "positive_rate": float(y_valid.mean()),
                    "feature_count": feature_count,
                    "accuracy": accuracy_score(y_valid, predictions),
                    "precision": precision_score(y_valid, predictions, zero_division=0),
                    "recall": recall_score(y_valid, predictions, zero_division=0),
                    "f1": f1_score(y_valid, predictions, zero_division=0),
                    "pr_auc": average_precision_score(y_valid, scores),
                    "roc_auc": roc_auc_score(y_valid, scores),
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                }
                rows.append(result)
                confusion_rows.append(
                    {
                        "feature_set": feature_set,
                        "model": model_name,
                        "fold": fold_number,
                        "tn": int(tn),
                        "fp": int(fp),
                        "fn": int(fn),
                        "tp": int(tp),
                    }
                )
                _write_checkpoint(rows, confusion_rows, output_dir)
                if callback:
                    callback(
                        "complete",
                        {**result, "tn": tn, "fp": fp, "fn": fn, "tp": tp},
                    )

    return summarize_feature_results(pd.DataFrame(rows))
