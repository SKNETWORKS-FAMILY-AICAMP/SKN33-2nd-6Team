"""Nested-CV variable selection without access to the sealed test partition."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
NONLINEAR_FEATURES = [
    "AgeBand",
    "ProductGroup",
    "IsYoung",
    "IsRiskAge40to59",
    "IsSenior",
    "IsZeroBalance",
    "HasManyProducts",
]
INTERACTION_FEATURES = [
    "ProductActivity",
    "HighProductInactive",
    "AgeProductGroup",
    "GeoGender",
    "GermanyInactive",
    "AgeActiveGroup",
]
RATIO_LOG_FEATURES = [
    "BalancePerProduct",
    "SalaryPerProduct",
    "BalanceSalaryRatio",
    "TenureAgeRatio",
    "LogBalance",
    "LogEstimatedSalary",
]
FEATURE_POOL = [
    *BASE_FEATURES,
    *NONLINEAR_FEATURES,
    *INTERACTION_FEATURES,
    *RATIO_LOG_FEATURES,
]
CATEGORICAL_FEATURES = [
    "Geography",
    "Gender",
    "AgeBand",
    "ProductGroup",
    "ProductActivity",
    "AgeProductGroup",
    "GeoGender",
    "AgeActiveGroup",
]
ENGINEERED_FEATURE_SET = [
    *BASE_FEATURES,
    *NONLINEAR_FEATURES,
    *INTERACTION_FEATURES,
    *RATIO_LOG_FEATURES,
]

ELASTIC_GRID = [
    {"C": 0.03, "l1_ratio": 0.50},
    {"C": 0.10, "l1_ratio": 0.50},
    {"C": 0.30, "l1_ratio": 0.50},
    {"C": 0.10, "l1_ratio": 0.80},
]
EVALUATION_MODELS = ["CatBoost", "LightGBM", "XGBoost"]


class FoldSafeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic production-safe engineering without identifiers."""

    def __init__(self, rare_threshold: int = 4):
        self.rare_threshold = rare_threshold

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        self._validate_input(X)
        self.fit_row_count_ = len(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_input(X)
        result = X[BASE_FEATURES].copy()

        age_band = pd.cut(
            result["Age"],
            bins=[17, 29, 39, 49, 59, np.inf],
            labels=["18-29", "30-39", "40-49", "50-59", "60+"],
        ).astype("string")
        product_group = pd.Series(
            np.select(
                [
                    result["NumOfProducts"].eq(1),
                    result["NumOfProducts"].eq(2),
                    result["NumOfProducts"].ge(3),
                ],
                ["1", "2", "3+"],
                default="unknown",
            ),
            index=result.index,
            dtype="string",
        )
        active = (
            result["IsActiveMember"]
            .fillna(0)
            .round()
            .astype("Int64")
            .astype("string")
        )

        result["AgeBand"] = age_band
        result["ProductGroup"] = product_group
        result["IsYoung"] = result["Age"].lt(30).astype("int8")
        result["IsRiskAge40to59"] = result["Age"].between(40, 59, inclusive="both").astype("int8")
        result["IsSenior"] = result["Age"].ge(60).astype("int8")
        result["IsZeroBalance"] = result["Balance"].eq(0).astype("int8")
        result["HasManyProducts"] = result["NumOfProducts"].ge(3).astype("int8")

        result["ProductActivity"] = (
            "products_"
            + product_group.fillna("missing")
            + "_active_"
            + active.fillna("missing")
        )
        result["HighProductInactive"] = (
            result["NumOfProducts"].ge(3) & result["IsActiveMember"].eq(0)
        ).astype("int8")
        result["AgeProductGroup"] = (
            age_band.fillna("missing")
            + "_products_"
            + product_group.fillna("missing")
        )
        result["GeoGender"] = (
            result["Geography"].astype("string").fillna("missing")
            + "_"
            + result["Gender"].astype("string").fillna("missing")
        )
        result["GermanyInactive"] = (
            result["Geography"].eq("Germany") & result["IsActiveMember"].eq(0)
        ).astype("int8")
        result["AgeActiveGroup"] = (
            age_band.fillna("missing") + "_active_" + active.fillna("missing")
        )

        products_safe = result["NumOfProducts"].replace(0, np.nan)
        result["BalancePerProduct"] = result["Balance"] / products_safe
        result["SalaryPerProduct"] = result["EstimatedSalary"] / products_safe
        result["BalanceSalaryRatio"] = result["Balance"] / result["EstimatedSalary"].abs().add(1.0)
        result["TenureAgeRatio"] = result["Tenure"] / result["Age"].replace(0, np.nan)
        result["LogBalance"] = np.log1p(result["Balance"].clip(lower=0))
        result["LogEstimatedSalary"] = np.log1p(
            result["EstimatedSalary"].clip(lower=0)
        )

        numeric_cols = result.select_dtypes(include=[np.number]).columns
        result[numeric_cols] = result[numeric_cols].replace(
            [np.inf, -np.inf], np.nan
        )
        return result[FEATURE_POOL]

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        required = set(BASE_FEATURES)
        missing = sorted(required.difference(X.columns))
        if missing:
            raise ValueError(f"Feature Engineering 입력 컬럼 누락: {missing}")


class NativeCategoricalPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-fitted imputation that preserves DataFrame categorical columns."""

    def __init__(self, selected_features: Iterable[str]):
        self.selected_features = selected_features

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        selected = list(self.selected_features)
        missing = sorted(set(selected).difference(X.columns))
        if missing:
            raise ValueError(f"CatBoost 선택 피처 누락: {missing}")
        self.categorical_features_ = [
            feature for feature in CATEGORICAL_FEATURES if feature in selected
        ]
        self.numeric_features_ = [
            feature for feature in selected
            if feature not in self.categorical_features_
        ]
        self.category_fill_ = {}
        for feature in self.categorical_features_:
            mode = X[feature].mode(dropna=True)
            self.category_fill_[feature] = (
                str(mode.iloc[0]) if not mode.empty else "__MISSING__"
            )
        self.numeric_fill_ = {
            feature: float(pd.to_numeric(X[feature], errors="coerce").median())
            for feature in self.numeric_features_
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X[list(self.selected_features)].copy()
        for feature, fill_value in self.category_fill_.items():
            result[feature] = (
                result[feature].astype("string").fillna(fill_value).astype(str)
            )
        for feature, fill_value in self.numeric_fill_.items():
            result[feature] = pd.to_numeric(
                result[feature], errors="coerce"
            ).fillna(fill_value)
        return result


def development_raw_features(
    development: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    data = development.drop(columns=["_row_id"])
    y = data["Exited"].astype(int)
    X = data.drop(columns=["Exited"])
    return X, y


def make_preprocessor(
    selected_features: Iterable[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    selected = list(selected_features)
    cat_cols = [col for col in CATEGORICAL_FEATURES if col in selected]
    num_cols = [col for col in selected if col not in cat_cols]
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, num_cols),
            ("categorical", categorical, cat_cols),
        ],
        remainder="drop",
    )


def make_model_pipeline(
    estimator: object,
    selected_features: Iterable[str],
    scale_numeric: bool = False,
) -> Pipeline:
    selected = list(selected_features)
    return Pipeline(
        [
            ("feature_engineer", FoldSafeFeatureEngineer()),
            ("preprocessor", make_preprocessor(selected, scale_numeric)),
            ("model", estimator),
        ]
    )


def make_native_catboost_pipeline(
    estimator: object,
    selected_features: Iterable[str],
) -> Pipeline:
    selected = list(selected_features)
    return Pipeline(
        [
            ("feature_engineer", FoldSafeFeatureEngineer()),
            (
                "native_preprocessor",
                NativeCategoricalPreprocessor(selected),
            ),
            ("model", estimator),
        ]
    )


def make_elastic_pipeline(
    C: float,
    l1_ratio: float,
    random_state: int,
) -> Pipeline:
    estimator = LogisticRegression(
        solver="saga",
        C=C,
        l1_ratio=l1_ratio,
        max_iter=800,
        tol=0.002,
        random_state=random_state,
    )
    return make_model_pipeline(
        estimator=estimator,
        selected_features=FEATURE_POOL,
        scale_numeric=True,
    )


def _source_feature(encoded_name: str) -> str:
    if encoded_name.startswith("numeric__"):
        return encoded_name.removeprefix("numeric__")
    remainder = encoded_name.removeprefix("categorical__")
    for feature in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if remainder == feature or remainder.startswith(feature + "_"):
            return feature
    return remainder


def extract_elastic_selection(
    fitted_pipeline: Pipeline,
    coefficient_threshold: float = 1e-7,
) -> tuple[list[str], pd.DataFrame]:
    names = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = np.abs(
        fitted_pipeline.named_steps["model"].coef_.reshape(-1)
    )
    encoded = pd.DataFrame(
        {
            "encoded_feature": names,
            "source_feature": [_source_feature(name) for name in names],
            "abs_coefficient": coefficients,
        }
    )
    grouped = (
        encoded.groupby("source_feature", as_index=False)["abs_coefficient"]
        .max()
        .sort_values("abs_coefficient", ascending=False)
    )
    selected = grouped.loc[
        grouped["abs_coefficient"].gt(coefficient_threshold), "source_feature"
    ].tolist()
    if len(selected) < 5:
        selected = grouped.head(10)["source_feature"].tolist()
    return selected, grouped


def extract_tree_selection(
    fitted_pipeline: Pipeline,
    top_n: int,
) -> tuple[list[str], pd.DataFrame]:
    names = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    booster = fitted_pipeline.named_steps["model"].booster_
    gains = booster.feature_importance(importance_type="gain")
    encoded = pd.DataFrame(
        {
            "encoded_feature": names,
            "source_feature": [_source_feature(name) for name in names],
            "gain": gains,
        }
    )
    grouped = (
        encoded.groupby("source_feature", as_index=False)["gain"]
        .sum()
        .sort_values("gain", ascending=False)
    )
    total_gain = grouped["gain"].sum()
    grouped["gain_share"] = (
        grouped["gain"] / total_gain if total_gain > 0 else 0.0
    )
    return grouped.head(top_n)["source_feature"].tolist(), grouped


def select_elastic_params(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    inner_splits: int,
    random_state: int,
    callback: Callable[[str, dict], None] | None,
    outer_fold: int,
) -> tuple[dict, pd.DataFrame]:
    inner_cv = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=random_state
    )
    rows: list[dict] = []
    for grid_number, params in enumerate(ELASTIC_GRID, start=1):
        scores: list[float] = []
        for inner_fold, (train_idx, valid_idx) in enumerate(
            inner_cv.split(X_train, y_train), start=1
        ):
            pipeline = make_elastic_pipeline(
                C=params["C"],
                l1_ratio=params["l1_ratio"],
                random_state=random_state,
            )
            pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            probabilities = pipeline.predict_proba(X_train.iloc[valid_idx])[:, 1]
            score = roc_auc_score(y_train.iloc[valid_idx], probabilities)
            scores.append(score)
            if callback:
                callback(
                    "elastic_inner",
                    {
                        "outer_fold": outer_fold,
                        "grid_number": grid_number,
                        "grid_total": len(ELASTIC_GRID),
                        "inner_fold": inner_fold,
                        "inner_total": inner_splits,
                        "C": params["C"],
                        "l1_ratio": params["l1_ratio"],
                        "roc_auc": score,
                    },
                )
        rows.append(
            {
                "C": params["C"],
                "l1_ratio": params["l1_ratio"],
                "inner_roc_auc": float(np.mean(scores)),
            }
        )
    result = pd.DataFrame(rows).sort_values(
        "inner_roc_auc", ascending=False
    ).reset_index(drop=True)
    return result.iloc[0].to_dict(), result


def summarize_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Return mean metrics only. No _std columns are produced."""
    if fold_results.empty:
        return pd.DataFrame()
    metrics = [
        "feature_count",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "fit_seconds",
        "predict_seconds",
    ]
    summary = (
        fold_results.groupby(["candidate", "model"], as_index=False)[metrics]
        .mean()
        .sort_values(["roc_auc", "pr_auc", "f1"], ascending=False)
        .reset_index(drop=True)
    )
    return summary


def selection_frequency(selection_rows: pd.DataFrame) -> pd.DataFrame:
    if selection_rows.empty:
        return pd.DataFrame()
    records: list[dict] = []
    for selection_type, column in [
        ("elastic", "elastic_features"),
        ("tree", "tree_features"),
        ("union", "union_features"),
    ]:
        for _, row in selection_rows.iterrows():
            for feature in json.loads(row[column]):
                records.append(
                    {
                        "selection_type": selection_type,
                        "feature": feature,
                        "outer_fold": int(row["outer_fold"]),
                    }
                )
    frequencies = (
        pd.DataFrame(records)
        .groupby(["selection_type", "feature"], as_index=False)
        .agg(selected_folds=("outer_fold", "nunique"))
    )
    total_folds = selection_rows["outer_fold"].nunique()
    frequencies["selection_rate"] = (
        frequencies["selected_folds"] / max(total_folds, 1)
    )
    return frequencies.sort_values(
        ["selection_type", "selected_folds", "feature"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def _paths(output_dir: Path) -> dict[str, Path]:
    return {
        "folds": output_dir / "variable_selection_cv_folds.csv",
        "summary": output_dir / "variable_selection_cv_summary.csv",
        "selections": output_dir / "variable_selection_outer_folds.csv",
        "frequency": output_dir / "variable_selection_feature_frequency.csv",
        "inner": output_dir / "variable_selection_elastic_inner.csv",
    }


def load_results(
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = _paths(output_dir)
    folds = pd.read_csv(paths["folds"]) if paths["folds"].exists() else pd.DataFrame()
    selections = (
        pd.read_csv(paths["selections"])
        if paths["selections"].exists()
        else pd.DataFrame()
    )
    inner = pd.read_csv(paths["inner"]) if paths["inner"].exists() else pd.DataFrame()
    return folds, selections, inner


def _write_checkpoint(
    fold_rows: list[dict],
    selection_rows: list[dict],
    inner_rows: list[dict],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = _paths(output_dir)
    folds = pd.DataFrame(fold_rows)
    selections = pd.DataFrame(selection_rows)
    inner = pd.DataFrame(inner_rows)
    folds.to_csv(paths["folds"], index=False)
    summarize_results(folds).to_csv(paths["summary"], index=False)
    selections.to_csv(paths["selections"], index=False)
    selection_frequency(selections).to_csv(paths["frequency"], index=False)
    inner.to_csv(paths["inner"], index=False)


def run_nested_variable_selection_cv(
    development: pd.DataFrame,
    output_dir: Path,
    outer_splits: int = 3,
    inner_splits: int = 3,
    tree_top_n: int = 15,
    evaluation_models: Iterable[str] = EVALUATION_MODELS,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    X, y = development_raw_features(development)
    specs = get_model_specs(random_state)
    model_names = list(evaluation_models)
    unknown = sorted(set(model_names).difference(specs))
    if unknown:
        raise KeyError(f"알 수 없는 모델: {unknown}")

    saved_folds, saved_selections, saved_inner = load_results(output_dir)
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

    candidates_expected = {
        (candidate, model)
        for candidate in [
            "A_baseline",
            "B_engineered",
            "C_elastic_selected",
            "D_elastic_tree_union",
        ]
        for model in model_names
    }
    completed = {
        (int(row["outer_fold"]), str(row["candidate"]), str(row["model"]))
        for row in fold_rows
    }
    selection_by_fold = {
        int(row["outer_fold"]): row for row in selection_rows
    }

    outer_cv = StratifiedKFold(
        n_splits=outer_splits, shuffle=True, random_state=random_state
    )
    for outer_fold, (train_idx, valid_idx) in enumerate(
        outer_cv.split(X, y), start=1
    ):
        fold_complete = all(
            (outer_fold, candidate, model) in completed
            for candidate, model in candidates_expected
        )
        if fold_complete:
            if callback:
                callback(
                    "outer_skip",
                    {"outer_fold": outer_fold, "outer_total": outer_splits},
                )
            continue

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]
        if callback:
            callback(
                "outer_start",
                {
                    "outer_fold": outer_fold,
                    "outer_total": outer_splits,
                    "train_rows": len(train_idx),
                    "valid_rows": len(valid_idx),
                },
            )

        if outer_fold in selection_by_fold:
            saved = selection_by_fold[outer_fold]
            elastic_features = json.loads(saved["elastic_features"])
            tree_features = json.loads(saved["tree_features"])
            union_features = json.loads(saved["union_features"])
        else:
            best_params, grid_results = select_elastic_params(
                X_train=X_train,
                y_train=y_train,
                inner_splits=inner_splits,
                random_state=random_state,
                callback=callback,
                outer_fold=outer_fold,
            )
            for _, row in grid_results.iterrows():
                inner_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "C": row["C"],
                        "l1_ratio": row["l1_ratio"],
                        "inner_roc_auc": row["inner_roc_auc"],
                    }
                )

            elastic = make_elastic_pipeline(
                C=float(best_params["C"]),
                l1_ratio=float(best_params["l1_ratio"]),
                random_state=random_state,
            )
            elastic.fit(X_train, y_train)
            elastic_features, _ = extract_elastic_selection(elastic)

            lightgbm = clone(specs["LightGBM"].estimator)
            importance_pipeline = make_model_pipeline(
                estimator=lightgbm,
                selected_features=FEATURE_POOL,
                scale_numeric=False,
            )
            importance_pipeline.fit(X_train, y_train)
            tree_features, _ = extract_tree_selection(
                importance_pipeline, top_n=tree_top_n
            )
            union_features = [
                feature
                for feature in FEATURE_POOL
                if feature in set(elastic_features).union(tree_features)
            ]

            selection_record = {
                "outer_fold": outer_fold,
                "best_C": float(best_params["C"]),
                "best_l1_ratio": float(best_params["l1_ratio"]),
                "inner_roc_auc": float(best_params["inner_roc_auc"]),
                "elastic_count": len(elastic_features),
                "tree_count": len(tree_features),
                "union_count": len(union_features),
                "elastic_features": json.dumps(
                    elastic_features, ensure_ascii=False
                ),
                "tree_features": json.dumps(
                    tree_features, ensure_ascii=False
                ),
                "union_features": json.dumps(
                    union_features, ensure_ascii=False
                ),
            }
            selection_rows.append(selection_record)
            selection_by_fold[outer_fold] = selection_record
            _write_checkpoint(
                fold_rows, selection_rows, inner_rows, output_dir
            )
            if callback:
                callback("selection_complete", selection_record)

        candidate_sets = {
            "A_baseline": BASE_FEATURES,
            "B_engineered": ENGINEERED_FEATURE_SET,
            "C_elastic_selected": elastic_features,
            "D_elastic_tree_union": union_features,
        }
        for candidate, selected_features in candidate_sets.items():
            for model_name in model_names:
                key = (outer_fold, candidate, model_name)
                if key in completed:
                    if callback:
                        callback(
                            "model_skip",
                            {
                                "outer_fold": outer_fold,
                                "candidate": candidate,
                                "model": model_name,
                            },
                        )
                    continue

                if callback:
                    callback(
                        "model_start",
                        {
                            "outer_fold": outer_fold,
                            "outer_total": outer_splits,
                            "candidate": candidate,
                            "model": model_name,
                            "feature_count": len(selected_features),
                        },
                    )
                if model_name == "CatBoost":
                    pipeline = make_native_catboost_pipeline(
                        estimator=clone(specs[model_name].estimator),
                        selected_features=selected_features,
                    )
                    cat_features = [
                        feature
                        for feature in CATEGORICAL_FEATURES
                        if feature in selected_features
                    ]
                    fit_params = {"model__cat_features": cat_features}
                else:
                    pipeline = make_model_pipeline(
                        estimator=clone(specs[model_name].estimator),
                        selected_features=selected_features,
                        scale_numeric=False,
                    )
                    fit_params = {}
                fit_start = time.perf_counter()
                pipeline.fit(X_train, y_train, **fit_params)
                fit_seconds = time.perf_counter() - fit_start
                predict_start = time.perf_counter()
                probabilities = pipeline.predict_proba(X_valid)[:, 1]
                predictions = (probabilities >= 0.5).astype(int)
                predict_seconds = time.perf_counter() - predict_start
                tn, fp, fn, tp = confusion_matrix(
                    y_valid, predictions, labels=[0, 1]
                ).ravel()
                result = {
                    "outer_fold": outer_fold,
                    "candidate": candidate,
                    "model": model_name,
                    "feature_count": len(selected_features),
                    "accuracy": accuracy_score(y_valid, predictions),
                    "precision": precision_score(
                        y_valid, predictions, zero_division=0
                    ),
                    "recall": recall_score(
                        y_valid, predictions, zero_division=0
                    ),
                    "f1": f1_score(y_valid, predictions, zero_division=0),
                    "pr_auc": average_precision_score(
                        y_valid, probabilities
                    ),
                    "roc_auc": roc_auc_score(y_valid, probabilities),
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                }
                fold_rows.append(result)
                completed.add(key)
                _write_checkpoint(
                    fold_rows, selection_rows, inner_rows, output_dir
                )
                if callback:
                    callback("model_complete", result)

    return summarize_results(pd.DataFrame(fold_rows))
