"""Production-safe feature engineering and stratified fold-safe selection.

The filename is retained for compatibility with the existing stage-04
notebook. CustomerId and Surname are excluded from model features and
CustomerId is not used as a grouping key in the primary validation design.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, mannwhitneyu
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_classif

from baseline_cv import RANDOM_STATE, get_model_specs


BASE_FEATURES = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

AGE_FEATURES = [
    "AgeBand",
    "AgeSquared",
    "AgeActiveGroup",
    "IsYoung",
    "IsRiskAge40to59",
    "IsSenior",
]

ACTIVITY_FEATURES = [
    "ProductActivity",
    "InactiveWithBalance",
    "GermanyInactive",
    "HasCardInactive",
]

PRODUCT_FINANCE_FEATURES = [
    "ProductGroup",
    "ProductsSquared",
    "IsZeroBalance",
    "HasManyProducts",
    "BalancePerProduct",
    "SalaryPerProduct",
    "BalanceSalaryRatio",
    "TenureAgeRatio",
    "LogBalance",
    "LogEstimatedSalary",
]

GEOGRAPHY_FEATURES = [
    "GeoGender",
    "GeographyAgeBand",
    "GeographyActivity",
    "GenderAgeBand",
]

ALL_SAFE_ENGINEERED = [
    *AGE_FEATURES,
    *ACTIVITY_FEATURES,
    *PRODUCT_FINANCE_FEATURES,
    *GEOGRAPHY_FEATURES,
]
ALL_SAFE_FEATURES = [*BASE_FEATURES, *ALL_SAFE_ENGINEERED]

CATEGORICAL_FEATURES = [
    "Geography",
    "Gender",
    "AgeBand",
    "AgeActiveGroup",
    "ProductActivity",
    "ProductGroup",
    "GeoGender",
    "GeographyAgeBand",
    "GeographyActivity",
    "GenderAgeBand",
]

FEATURE_SET_FEATURES = {
    "baseline": BASE_FEATURES,
    "age_nonlinear": [*BASE_FEATURES, *AGE_FEATURES],
    "activity_behavior": [*BASE_FEATURES, *AGE_FEATURES, *ACTIVITY_FEATURES],
    "product_finance": [*BASE_FEATURES, *PRODUCT_FINANCE_FEATURES],
    "geography_demographic": [
        *BASE_FEATURES,
        "AgeBand",
        "ProductGroup",
        *GEOGRAPHY_FEATURES,
    ],
    "all_safe": ALL_SAFE_FEATURES,
}

FEATURE_SET_DESCRIPTIONS = {
    "baseline": "원본 10개 피처",
    "age_nonlinear": "연령 구간·제곱·활동성 결합",
    "activity_behavior": "활동성×상품·잔액·국가·카드 상호작용",
    "product_finance": "상품수 비선형 및 잔액·연봉 비율/로그",
    "geography_demographic": "국가×연령·성별·활동성 상호작용",
    "all_safe": "Surname 없이 모든 안전한 파생 피처 결합",
}

BOOSTING_MODELS = ["CatBoost", "LightGBM", "XGBoost"]

REGULARIZED_CONFIGS = [
    {"name": "Ridge_L2_C0.03", "penalty": "l2", "C": 0.03, "l1_ratio": None},
    {"name": "Ridge_L2_C0.10", "penalty": "l2", "C": 0.10, "l1_ratio": None},
    {"name": "Ridge_L2_C1.00", "penalty": "l2", "C": 1.00, "l1_ratio": None},
    {"name": "Lasso_L1_C0.003", "penalty": "l1", "C": 0.003, "l1_ratio": None},
    {"name": "Lasso_L1_C0.010", "penalty": "l1", "C": 0.010, "l1_ratio": None},
    {"name": "Lasso_L1_C0.030", "penalty": "l1", "C": 0.030, "l1_ratio": None},
    {
        "name": "Elastic_C0.010_L10.50",
        "penalty": "elasticnet",
        "C": 0.010,
        "l1_ratio": 0.50,
    },
    {
        "name": "Elastic_C0.030_L10.80",
        "penalty": "elasticnet",
        "C": 0.030,
        "l1_ratio": 0.80,
    },
]

L1_INNER_GRID = [
    {"C": 0.003, "l1_ratio": None},
    {"C": 0.010, "l1_ratio": None},
    {"C": 0.030, "l1_ratio": None},
]

ELASTIC_INNER_GRID = [
    {"C": 0.003, "l1_ratio": 0.50},
    {"C": 0.010, "l1_ratio": 0.50},
    {"C": 0.030, "l1_ratio": 0.50},
    {"C": 0.003, "l1_ratio": 0.80},
    {"C": 0.010, "l1_ratio": 0.80},
    {"C": 0.030, "l1_ratio": 0.80},
]


def prepare_group_data(
    development: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return raw features, target, and CustomerId groups from Development only."""
    data = development.drop(columns=["_row_id"]).copy()
    required = {"Exited", "CustomerId", *BASE_FEATURES}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"필수 컬럼 누락: {missing}")
    y = data["Exited"].astype(int)
    groups = data["CustomerId"].astype("string").fillna("__MISSING_CUSTOMER__")
    X = data.drop(columns=["Exited"])
    return X, y, groups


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


def engineer_safe_features(
    X: pd.DataFrame,
    feature_set: str = "all_safe",
) -> pd.DataFrame:
    """Create deterministic domain features without identifiers or target data."""
    if feature_set not in FEATURE_SET_FEATURES:
        raise KeyError(f"알 수 없는 feature_set: {feature_set}")
    missing = sorted(set(BASE_FEATURES).difference(X.columns))
    if missing:
        raise ValueError(f"기본 피처 누락: {missing}")

    result = X[BASE_FEATURES].copy()
    age_band = _age_band(result["Age"])
    product_group = _product_group(result["NumOfProducts"])
    active = (
        result["IsActiveMember"]
        .fillna(0)
        .round()
        .astype("Int64")
        .astype("string")
    )

    result["AgeBand"] = age_band
    result["AgeSquared"] = result["Age"].astype(float).pow(2)
    result["AgeActiveGroup"] = (
        age_band.fillna("missing") + "_active_" + active.fillna("missing")
    )
    result["IsYoung"] = result["Age"].lt(30).astype("int8")
    result["IsRiskAge40to59"] = (
        result["Age"].between(40, 59, inclusive="both").astype("int8")
    )
    result["IsSenior"] = result["Age"].ge(60).astype("int8")

    result["ProductGroup"] = product_group
    result["ProductActivity"] = (
        "products_"
        + product_group.fillna("missing")
        + "_active_"
        + active.fillna("missing")
    )
    result["InactiveWithBalance"] = (
        result["IsActiveMember"].eq(0) & result["Balance"].gt(0)
    ).astype("int8")
    result["GermanyInactive"] = (
        result["Geography"].eq("Germany") & result["IsActiveMember"].eq(0)
    ).astype("int8")
    result["HasCardInactive"] = (
        result["HasCrCard"].eq(1) & result["IsActiveMember"].eq(0)
    ).astype("int8")

    result["ProductsSquared"] = result["NumOfProducts"].astype(float).pow(2)
    result["IsZeroBalance"] = result["Balance"].eq(0).astype("int8")
    result["HasManyProducts"] = result["NumOfProducts"].ge(3).astype("int8")
    products_safe = result["NumOfProducts"].replace(0, np.nan)
    result["BalancePerProduct"] = result["Balance"] / products_safe
    result["SalaryPerProduct"] = result["EstimatedSalary"] / products_safe
    result["BalanceSalaryRatio"] = (
        result["Balance"] / result["EstimatedSalary"].abs().add(1.0)
    )
    result["TenureAgeRatio"] = result["Tenure"] / result["Age"].replace(0, np.nan)
    result["LogBalance"] = np.log1p(result["Balance"].clip(lower=0))
    result["LogEstimatedSalary"] = np.log1p(
        result["EstimatedSalary"].clip(lower=0)
    )

    geography = result["Geography"].astype("string").fillna("missing")
    gender = result["Gender"].astype("string").fillna("missing")
    result["GeoGender"] = geography + "_" + gender
    result["GeographyAgeBand"] = geography + "_age_" + age_band.fillna("missing")
    result["GeographyActivity"] = (
        geography + "_active_" + active.fillna("missing")
    )
    result["GenderAgeBand"] = gender + "_age_" + age_band.fillna("missing")

    numeric_cols = result.select_dtypes(include=[np.number]).columns
    result[numeric_cols] = result[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return result[FEATURE_SET_FEATURES[feature_set]].copy()


def feature_catalog() -> pd.DataFrame:
    rows = []
    for feature_set, features in FEATURE_SET_FEATURES.items():
        for feature in features:
            if feature not in BASE_FEATURES:
                rows.append(
                    {
                        "feature_set": feature_set,
                        "feature": feature,
                        "description": FEATURE_SET_DESCRIPTIONS[feature_set],
                    }
                )
    return pd.DataFrame(rows).drop_duplicates(["feature_set", "feature"])


def make_group_splits(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Compatibility wrapper returning ordinary stratified folds.

    ``groups`` is accepted so older callers still run, but is intentionally
    ignored. Duplicate CustomerId values were not shown to represent repeated
    observations of one real customer.
    """
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    return list(splitter.split(X, y))


def stratified_split_diagnostics(
    development: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    X, y, groups = prepare_group_data(development)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(
        make_group_splits(X, y, groups, n_splits, random_state),
        start=1,
    ):
        rows.append(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "train_positive_rate": float(y.iloc[train_idx].mean()),
                "valid_positive_rate": float(y.iloc[valid_idx].mean()),
            }
        )
    return pd.DataFrame(rows)


def group_split_diagnostics(
    development: pd.DataFrame,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    X, y, groups = prepare_group_data(development)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(
        make_group_splits(X, y, groups, n_splits, random_state),
        start=1,
    ):
        train_groups = set(groups.iloc[train_idx])
        valid_groups = set(groups.iloc[valid_idx])
        rows.append(
            {
                "fold": fold,
                "train_rows": len(train_idx),
                "valid_rows": len(valid_idx),
                "train_positive_rate": float(y.iloc[train_idx].mean()),
                "valid_positive_rate": float(y.iloc[valid_idx].mean()),
                "train_customers": len(train_groups),
                "valid_customers": len(valid_groups),
                "customer_overlap": len(train_groups.intersection(valid_groups)),
            }
        )
    return pd.DataFrame(rows)


def _cramers_v(table: pd.DataFrame) -> float:
    if min(table.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    if n <= 1:
        return 0.0
    phi2 = chi2 / n
    rows, cols = table.shape
    phi2_corrected = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1))
    rows_corrected = rows - ((rows - 1) ** 2) / (n - 1)
    cols_corrected = cols - ((cols - 1) ** 2) / (n - 1)
    denominator = min(cols_corrected - 1, rows_corrected - 1)
    return float(np.sqrt(phi2_corrected / denominator)) if denominator > 0 else 0.0


def univariate_statistics(development: pd.DataFrame) -> pd.DataFrame:
    """Descriptive full-Development statistics; never use these rows as CV scores."""
    X_raw, y, _ = prepare_group_data(development)
    X = engineer_safe_features(X_raw, "all_safe")
    rows = []
    for feature in X.columns:
        series = X[feature]
        if feature in CATEGORICAL_FEATURES or not pd.api.types.is_numeric_dtype(series):
            values = series.astype("string").fillna("__MISSING__")
            table = pd.crosstab(values, y)
            if table.shape[1] < 2:
                continue
            chi2, p_value, _, _ = chi2_contingency(table, correction=False)
            rates = pd.DataFrame({"value": values, "target": y}).groupby(
                "value", observed=True
            )["target"].mean()
            rows.append(
                {
                    "feature": feature,
                    "kind": "categorical",
                    "test": "chi_square",
                    "statistic": float(chi2),
                    "p_value": float(p_value),
                    "effect_size": _cramers_v(table),
                    "target_rate_range": float(rates.max() - rates.min()),
                }
            )
        else:
            negative = series[y.eq(0)].dropna().astype(float)
            positive = series[y.eq(1)].dropna().astype(float)
            if negative.empty or positive.empty:
                continue
            mw = mannwhitneyu(positive, negative, alternative="two-sided")
            ks = ks_2samp(positive, negative, alternative="two-sided")
            rank_biserial = 2 * float(mw.statistic) / (
                len(positive) * len(negative)
            ) - 1
            rows.append(
                {
                    "feature": feature,
                    "kind": "numeric",
                    "test": "mann_whitney_and_ks",
                    "statistic": float(ks.statistic),
                    "p_value": float(min(mw.pvalue, ks.pvalue)),
                    "effect_size": abs(float(rank_biserial)),
                    "target_rate_range": np.nan,
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["effect_size", "statistic"], ascending=False)
        .reset_index(drop=True)
    )


def _mutual_information_scores(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
) -> pd.DataFrame:
    categorical = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    encoded = pd.DataFrame(index=X.index)
    if numeric:
        numeric_values = SimpleImputer(strategy="median").fit_transform(X[numeric])
        encoded[numeric] = numeric_values
    if categorical:
        categorical_values = X[categorical].astype("string").fillna("__MISSING__")
        encoded[categorical] = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ).fit_transform(categorical_values)
    encoded = encoded[X.columns]
    discrete_mask = np.array([col in categorical for col in encoded.columns])
    scores = mutual_info_classif(
        encoded,
        y,
        discrete_features=discrete_mask,
        random_state=random_state,
    )
    return pd.DataFrame(
        {"feature": encoded.columns, "mutual_information": scores}
    ).sort_values("mutual_information", ascending=False, ignore_index=True)


def mutual_information_report(
    development: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    X_raw, y, _ = prepare_group_data(development)
    X = engineer_safe_features(X_raw, "all_safe")
    return _mutual_information_scores(X, y, random_state)


def _make_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool,
) -> ColumnTransformer:
    categorical = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=True,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def _make_model_pipeline(
    X: pd.DataFrame,
    estimator: object,
    scale_numeric: bool = False,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", _make_preprocessor(X, scale_numeric)),
            ("model", estimator),
        ]
    )


def _catboost_fold_data(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train = X_train.copy()
    valid = X_valid.copy()
    categorical = [c for c in CATEGORICAL_FEATURES if c in train.columns]
    for column in categorical:
        mode = train[column].mode(dropna=True)
        fill_value = str(mode.iloc[0]) if not mode.empty else "__MISSING__"
        train[column] = (
            train[column].astype("string").fillna(fill_value).astype(str)
        )
        valid[column] = (
            valid[column].astype("string").fillna(fill_value).astype(str)
        )
    for column in [c for c in train.columns if c not in categorical]:
        median = pd.to_numeric(train[column], errors="coerce").median()
        train[column] = pd.to_numeric(
            train[column], errors="coerce"
        ).fillna(median)
        valid[column] = pd.to_numeric(
            valid[column], errors="coerce"
        ).fillna(median)
    return train, valid, categorical


def _fit_predict_boosting(
    model_name: str,
    estimator: object,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
) -> tuple[np.ndarray, float, float]:
    if model_name == "CatBoost":
        train_fit, valid_fit, categorical = _catboost_fold_data(
            X_train, X_valid
        )
        start = time.perf_counter()
        estimator.fit(train_fit, y_train, cat_features=categorical)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        probabilities = estimator.predict_proba(valid_fit)[:, 1]
        predict_seconds = time.perf_counter() - start
        return probabilities, fit_seconds, predict_seconds
    pipeline = _make_model_pipeline(
        X_train,
        estimator,
        scale_numeric=False,
    )
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    probabilities = pipeline.predict_proba(X_valid)[:, 1]
    predict_seconds = time.perf_counter() - start
    return probabilities, fit_seconds, predict_seconds


def _make_logistic_pipeline(
    X: pd.DataFrame,
    penalty: str,
    C: float,
    l1_ratio: float | None,
    random_state: int,
) -> Pipeline:
    if penalty == "l2":
        resolved_l1_ratio = 0.0
    elif penalty == "l1":
        resolved_l1_ratio = 1.0
    elif penalty == "elasticnet":
        resolved_l1_ratio = float(l1_ratio)
    else:
        raise KeyError(f"지원하지 않는 penalty: {penalty}")
    kwargs = {
        "C": C,
        "solver": "saga",
        "l1_ratio": resolved_l1_ratio,
        "max_iter": 600,
        "tol": 0.001,
        "random_state": random_state,
    }
    estimator = LogisticRegression(**kwargs)
    return _make_model_pipeline(X, estimator, scale_numeric=True)


def _metric_record(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _mean_summary(
    frame: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    metrics = [
        "feature_count",
        "nonzero_source_features",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "fit_seconds",
        "predict_seconds",
    ]
    existing = [col for col in metrics if col in frame.columns]
    return (
        frame.groupby(group_columns, as_index=False, dropna=False)[existing]
        .mean()
        .sort_values(["roc_auc", "pr_auc", "f1"], ascending=False)
        .reset_index(drop=True)
    )


def summarize_feature_ablation(frame: pd.DataFrame) -> pd.DataFrame:
    summary = _mean_summary(frame, ["feature_set", "model"])
    if summary.empty:
        return summary
    baseline = summary[summary["feature_set"].eq("baseline")][
        ["model", "pr_auc", "roc_auc", "f1"]
    ].rename(
        columns={
            "pr_auc": "baseline_pr_auc",
            "roc_auc": "baseline_roc_auc",
            "f1": "baseline_f1",
        }
    )
    summary = summary.merge(baseline, on="model", how="left")
    summary["pr_auc_delta"] = summary["pr_auc"] - summary["baseline_pr_auc"]
    summary["roc_auc_delta"] = summary["roc_auc"] - summary["baseline_roc_auc"]
    summary["f1_delta"] = summary["f1"] - summary["baseline_f1"]
    return summary.sort_values(["roc_auc", "pr_auc", "f1"], ascending=False).reset_index(
        drop=True
    )


def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def run_group_feature_ablation(
    development: pd.DataFrame,
    output_dir: Path,
    feature_sets: Iterable[str],
    model_names: Iterable[str] = BOOSTING_MODELS,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_path = output_dir / "group_feature_cv_folds.csv"
    summary_path = output_dir / "group_feature_cv_summary.csv"
    requested_sets = list(feature_sets)
    unknown_sets = sorted(set(requested_sets).difference(FEATURE_SET_FEATURES))
    if unknown_sets:
        raise KeyError(f"알 수 없는 feature_set: {unknown_sets}")

    specs = get_model_specs(random_state)
    requested_models = list(model_names)
    X_raw, y, groups = prepare_group_data(development)
    splits = make_group_splits(X_raw, y, groups, n_splits, random_state)
    saved = _load_csv(fold_path)
    rows = saved.to_dict("records") if resume and not saved.empty else []
    completed = {
        (str(row["feature_set"]), str(row["model"]), int(row["fold"]))
        for row in rows
    }

    for feature_set in requested_sets:
        for model_name in requested_models:
            spec = specs[model_name]
            for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
                key = (feature_set, model_name, fold)
                if key in completed:
                    if callback:
                        callback(
                            "skip",
                            {
                                "stage": "feature_ablation",
                                "feature_set": feature_set,
                                "model": model_name,
                                "fold": fold,
                                "n_splits": n_splits,
                            },
                        )
                    continue
                X_train = engineer_safe_features(
                    X_raw.iloc[train_idx], feature_set
                )
                X_valid = engineer_safe_features(
                    X_raw.iloc[valid_idx], feature_set
                )
                y_train = y.iloc[train_idx]
                y_valid = y.iloc[valid_idx]
                if callback:
                    callback(
                        "start",
                        {
                            "stage": "feature_ablation",
                            "feature_set": feature_set,
                            "model": model_name,
                            "fold": fold,
                            "n_splits": n_splits,
                            "feature_count": X_train.shape[1],
                        },
                    )
                probabilities, fit_seconds, predict_seconds = (
                    _fit_predict_boosting(
                        model_name,
                        clone(spec.estimator),
                        X_train,
                        y_train,
                        X_valid,
                    )
                )
                record = {
                    "feature_set": feature_set,
                    "model": model_name,
                    "fold": fold,
                    "feature_count": X_train.shape[1],
                    "train_rows": len(train_idx),
                    "valid_rows": len(valid_idx),
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    **_metric_record(y_valid, probabilities),
                }
                rows.append(record)
                folds = pd.DataFrame(rows)
                folds.to_csv(fold_path, index=False)
                summarize_feature_ablation(folds).to_csv(
                    summary_path, index=False
                )
                if callback:
                    callback("complete", {"stage": "feature_ablation", **record})
    return summarize_feature_ablation(pd.DataFrame(rows))


def _encoded_source_feature(
    encoded_name: str,
    source_features: Iterable[str],
) -> str:
    remainder = encoded_name.split("__", 1)[-1]
    for feature in sorted(source_features, key=len, reverse=True):
        if remainder == feature or remainder.startswith(feature + "_"):
            return feature
    return remainder


def _coefficient_table(
    fitted_pipeline: Pipeline,
    source_features: list[str],
) -> pd.DataFrame:
    names = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = np.abs(
        fitted_pipeline.named_steps["model"].coef_.reshape(-1)
    )
    encoded = pd.DataFrame(
        {
            "encoded_feature": names,
            "source_feature": [
                _encoded_source_feature(name, source_features) for name in names
            ],
            "abs_coefficient": coefficients,
        }
    )
    return (
        encoded.groupby("source_feature", as_index=False)["abs_coefficient"]
        .max()
        .sort_values("abs_coefficient", ascending=False, ignore_index=True)
    )


def summarize_regularized(frame: pd.DataFrame) -> pd.DataFrame:
    return _mean_summary(frame, ["config", "penalty", "C", "l1_ratio"])


def run_regularized_group_cv(
    development: pd.DataFrame,
    output_dir: Path,
    configs: Iterable[dict] = REGULARIZED_CONFIGS,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_path = output_dir / "regularized_group_cv_folds.csv"
    summary_path = output_dir / "regularized_group_cv_summary.csv"
    X_raw, y, groups = prepare_group_data(development)
    X = engineer_safe_features(X_raw, "all_safe")
    splits = make_group_splits(X, y, groups, n_splits, random_state)
    saved = _load_csv(fold_path)
    rows = saved.to_dict("records") if resume and not saved.empty else []
    completed = {
        (str(row["config"]), int(row["fold"])) for row in rows
    }

    for config in configs:
        for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
            key = (str(config["name"]), fold)
            if key in completed:
                if callback:
                    callback(
                        "skip",
                        {
                            "stage": "regularized_models",
                            "config": config["name"],
                            "fold": fold,
                            "n_splits": n_splits,
                        },
                    )
                continue
            X_train = X.iloc[train_idx]
            X_valid = X.iloc[valid_idx]
            y_train = y.iloc[train_idx]
            y_valid = y.iloc[valid_idx]
            if callback:
                callback(
                    "start",
                    {
                        "stage": "regularized_models",
                        "config": config["name"],
                        "fold": fold,
                        "n_splits": n_splits,
                        "feature_count": X.shape[1],
                    },
                )
            pipeline = _make_logistic_pipeline(
                X_train,
                penalty=config["penalty"],
                C=float(config["C"]),
                l1_ratio=config.get("l1_ratio"),
                random_state=random_state,
            )
            start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            probabilities = pipeline.predict_proba(X_valid)[:, 1]
            predict_seconds = time.perf_counter() - start
            coefficients = _coefficient_table(pipeline, list(X.columns))
            nonzero = coefficients[coefficients["abs_coefficient"].gt(1e-8)]
            record = {
                "config": config["name"],
                "penalty": config["penalty"],
                "C": float(config["C"]),
                "l1_ratio": config.get("l1_ratio"),
                "fold": fold,
                "feature_count": X.shape[1],
                "nonzero_source_features": len(nonzero),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
                **_metric_record(y_valid, probabilities),
            }
            rows.append(record)
            folds = pd.DataFrame(rows)
            folds.to_csv(fold_path, index=False)
            summarize_regularized(folds).to_csv(summary_path, index=False)
            if callback:
                callback(
                    "complete",
                    {"stage": "regularized_models", **record},
                )
    return summarize_regularized(pd.DataFrame(rows))


def _select_regularized_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    method: str,
    inner_splits: int,
    random_state: int,
) -> tuple[list[str], dict, pd.DataFrame]:
    if method == "l1":
        grid = L1_INNER_GRID
        penalty = "l1"
    elif method == "elastic":
        grid = ELASTIC_INNER_GRID
        penalty = "elasticnet"
    else:
        raise KeyError(method)

    inner = make_group_splits(
        X_train,
        y_train,
        groups_train,
        n_splits=inner_splits,
        random_state=random_state,
    )
    search_rows = []
    for params in grid:
        scores = []
        for train_idx, valid_idx in inner:
            pipeline = _make_logistic_pipeline(
                X_train.iloc[train_idx],
                penalty=penalty,
                C=float(params["C"]),
                l1_ratio=params.get("l1_ratio"),
                random_state=random_state,
            )
            pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            probabilities = pipeline.predict_proba(X_train.iloc[valid_idx])[:, 1]
            scores.append(roc_auc_score(y_train.iloc[valid_idx], probabilities))
        search_rows.append(
            {
                "method": method,
                "C": float(params["C"]),
                "l1_ratio": params.get("l1_ratio"),
                "inner_roc_auc": float(np.mean(scores)),
            }
        )
    search = pd.DataFrame(search_rows).sort_values(
        "inner_roc_auc", ascending=False, ignore_index=True
    )
    best = search.iloc[0].to_dict()
    fitted = _make_logistic_pipeline(
        X_train,
        penalty=penalty,
        C=float(best["C"]),
        l1_ratio=best.get("l1_ratio"),
        random_state=random_state,
    )
    fitted.fit(X_train, y_train)
    coefficients = _coefficient_table(fitted, list(X_train.columns))
    selected = coefficients.loc[
        coefficients["abs_coefficient"].gt(1e-8), "source_feature"
    ].tolist()
    if len(selected) < 5:
        selected = coefficients.head(min(10, len(coefficients)))[
            "source_feature"
        ].tolist()
    selected_set = set(selected)
    selected = [feature for feature in X_train.columns if feature in selected_set]
    return selected, best, search


def _select_mutual_information_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    top_k: int,
    random_state: int,
) -> tuple[list[str], pd.DataFrame]:
    scores = _mutual_information_scores(X_train, y_train, random_state)
    selected_set = set(scores.head(top_k)["feature"])
    selected = [feature for feature in X_train.columns if feature in selected_set]
    return selected, scores


def summarize_selected_feature_results(frame: pd.DataFrame) -> pd.DataFrame:
    summary = _mean_summary(frame, ["selection_method", "model"])
    if summary.empty:
        return summary
    all_safe = summary[summary["selection_method"].eq("all_safe")][
        ["model", "pr_auc", "roc_auc", "f1"]
    ].rename(
        columns={
            "pr_auc": "all_safe_pr_auc",
            "roc_auc": "all_safe_roc_auc",
            "f1": "all_safe_f1",
        }
    )
    summary = summary.merge(all_safe, on="model", how="left")
    summary["pr_auc_delta"] = summary["pr_auc"] - summary["all_safe_pr_auc"]
    summary["roc_auc_delta"] = summary["roc_auc"] - summary["all_safe_roc_auc"]
    summary["f1_delta"] = summary["f1"] - summary["all_safe_f1"]
    return summary.sort_values(["roc_auc", "pr_auc", "f1"], ascending=False).reset_index(
        drop=True
    )


def run_nested_group_feature_selection(
    development: pd.DataFrame,
    output_dir: Path,
    model_names: Iterable[str] = BOOSTING_MODELS,
    outer_splits: int = 3,
    inner_splits: int = 3,
    mutual_info_top_k: int = 15,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_path = output_dir / "selected_feature_group_cv_folds.csv"
    selection_path = output_dir / "selected_features_by_fold.csv"
    inner_path = output_dir / "regularized_inner_search.csv"
    summary_path = output_dir / "selected_feature_group_cv_summary.csv"

    X_raw, y, groups = prepare_group_data(development)
    X = engineer_safe_features(X_raw, "all_safe")
    outer = make_group_splits(X, y, groups, outer_splits, random_state)
    specs = get_model_specs(random_state)
    requested_models = list(model_names)

    saved_folds = _load_csv(fold_path)
    saved_selections = _load_csv(selection_path)
    saved_inner = _load_csv(inner_path)
    fold_rows = (
        saved_folds.to_dict("records")
        if resume and not saved_folds.empty
        else []
    )
    selection_rows = (
        saved_selections.to_dict("records")
        if resume and not saved_selections.empty
        else []
    )
    inner_rows = (
        saved_inner.to_dict("records")
        if resume and not saved_inner.empty
        else []
    )
    completed = {
        (
            str(row["selection_method"]),
            str(row["model"]),
            int(row["outer_fold"]),
        )
        for row in fold_rows
    }

    for outer_fold, (train_idx, valid_idx) in enumerate(outer, start=1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]
        groups_train = groups.iloc[train_idx]

        saved_fold_selection = (
            saved_selections[
                saved_selections["outer_fold"].eq(outer_fold)
            ]
            if not saved_selections.empty
            else pd.DataFrame()
        )
        if not saved_fold_selection.empty:
            selected_sets = {
                str(row["selection_method"]): json.loads(row["features"])
                for _, row in saved_fold_selection.iterrows()
            }
        else:
            selected_sets = {"all_safe": list(X.columns)}
            l1_features, l1_best, l1_search = _select_regularized_features(
                X_train,
                y_train,
                groups_train,
                method="l1",
                inner_splits=inner_splits,
                random_state=random_state + outer_fold,
            )
            elastic_features, elastic_best, elastic_search = (
                _select_regularized_features(
                    X_train,
                    y_train,
                    groups_train,
                    method="elastic",
                    inner_splits=inner_splits,
                    random_state=random_state + outer_fold,
                )
            )
            mi_features, mi_scores = _select_mutual_information_features(
                X_train,
                y_train,
                top_k=mutual_info_top_k,
                random_state=random_state + outer_fold,
            )
            selected_sets.update(
                {
                    "l1_selected": l1_features,
                    "elastic_selected": elastic_features,
                    "mutual_info_top": mi_features,
                }
            )
            for method, features, best in [
                ("all_safe", list(X.columns), {}),
                ("l1_selected", l1_features, l1_best),
                ("elastic_selected", elastic_features, elastic_best),
                (
                    "mutual_info_top",
                    mi_features,
                    {"top_k": mutual_info_top_k},
                ),
            ]:
                selection_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "selection_method": method,
                        "feature_count": len(features),
                        "features": json.dumps(features, ensure_ascii=False),
                        "best_params": json.dumps(best, ensure_ascii=False),
                    }
                )
            for search in [l1_search, elastic_search]:
                for record in search.to_dict("records"):
                    inner_rows.append({"outer_fold": outer_fold, **record})
            for rank, record in enumerate(mi_scores.to_dict("records"), start=1):
                inner_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "method": "mutual_info",
                        "C": np.nan,
                        "l1_ratio": np.nan,
                        "inner_roc_auc": np.nan,
                        "feature": record["feature"],
                        "mutual_information": record["mutual_information"],
                        "rank": rank,
                    }
                )
            pd.DataFrame(selection_rows).to_csv(selection_path, index=False)
            pd.DataFrame(inner_rows).to_csv(inner_path, index=False)
            if callback:
                callback(
                    "selection_complete",
                    {
                        "stage": "nested_selection",
                        "outer_fold": outer_fold,
                        "selected_counts": {
                            method: len(features)
                            for method, features in selected_sets.items()
                        },
                    },
                )

        for method, features in selected_sets.items():
            for model_name in requested_models:
                key = (method, model_name, outer_fold)
                if key in completed:
                    if callback:
                        callback(
                            "skip",
                            {
                                "stage": "nested_selection",
                                "selection_method": method,
                                "model": model_name,
                                "fold": outer_fold,
                                "n_splits": outer_splits,
                            },
                        )
                    continue
                if callback:
                    callback(
                        "start",
                        {
                            "stage": "nested_selection",
                            "selection_method": method,
                            "model": model_name,
                            "fold": outer_fold,
                            "n_splits": outer_splits,
                            "feature_count": len(features),
                        },
                    )
                probabilities, fit_seconds, predict_seconds = (
                    _fit_predict_boosting(
                        model_name,
                        clone(specs[model_name].estimator),
                        X_train[features],
                        y_train,
                        X_valid[features],
                    )
                )
                record = {
                    "outer_fold": outer_fold,
                    "selection_method": method,
                    "model": model_name,
                    "feature_count": len(features),
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    **_metric_record(y_valid, probabilities),
                }
                fold_rows.append(record)
                folds = pd.DataFrame(fold_rows)
                folds.to_csv(fold_path, index=False)
                summarize_selected_feature_results(folds).to_csv(
                    summary_path, index=False
                )
                if callback:
                    callback(
                        "complete",
                        {"stage": "nested_selection", **record},
                    )
    return summarize_selected_feature_results(pd.DataFrame(fold_rows))


def selection_frequency(output_dir: Path) -> pd.DataFrame:
    selections = _load_csv(output_dir / "selected_features_by_fold.csv")
    if selections.empty:
        return pd.DataFrame()
    rows = []
    for _, record in selections.iterrows():
        for feature in json.loads(record["features"]):
            rows.append(
                {
                    "selection_method": record["selection_method"],
                    "feature": feature,
                    "outer_fold": int(record["outer_fold"]),
                }
            )
    frequency = (
        pd.DataFrame(rows)
        .groupby(["selection_method", "feature"], as_index=False)["outer_fold"]
        .nunique()
        .rename(columns={"outer_fold": "selected_folds"})
    )
    max_folds = int(selections["outer_fold"].max())
    frequency["selection_rate"] = frequency["selected_folds"] / max_folds
    return frequency.sort_values(
        ["selection_method", "selected_folds", "feature"],
        ascending=[True, False, True],
        ignore_index=True,
    )
