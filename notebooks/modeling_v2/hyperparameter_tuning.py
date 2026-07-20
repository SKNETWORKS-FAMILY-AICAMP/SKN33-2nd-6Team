"""Leakage-safe ROC-AUC-first Optuna tuning.

Stage 05 deliberately uses only the model-selection partition carved out of
Development. Calibration, threshold validation, and the sealed Test partition
remain unavailable to the tuning objective.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import optuna
import pandas as pd
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.base import clone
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

from baseline_cv import CAT_COLS, RANDOM_STATE, get_model_specs, make_preprocessor
from group_cv_feature_selection import (
    BASE_FEATURES,
    make_group_splits,
    prepare_group_data,
)


MODEL_NAMES = ["CatBoost", "LightGBM", "XGBoost"]
PARTITION_BUCKETS = 10
CALIBRATION_BUCKET = 1
THRESHOLD_BUCKET = 2
SEARCH_VERSION = "v2_roc_auc_stratified_baseline_features"


def _row_id_hash(row_ids: pd.Series | np.ndarray) -> str:
    values = np.sort(np.asarray(row_ids, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _load_indices(path: Path) -> np.ndarray:
    return pd.read_csv(path)["row_id"].to_numpy(dtype=np.int64)


def prepare_model_selection_partition(
    development: pd.DataFrame,
    output_dir: Path,
    n_buckets: int = PARTITION_BUCKETS,
    calibration_bucket: int = CALIBRATION_BUCKET,
    threshold_bucket: int = THRESHOLD_BUCKET,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Reserve calibration/threshold groups and return model-selection rows only."""
    if calibration_bucket == threshold_bucket:
        raise ValueError("calibration_bucket과 threshold_bucket은 달라야 합니다.")
    if not 1 <= calibration_bucket <= n_buckets:
        raise ValueError("calibration_bucket 범위가 잘못되었습니다.")
    if not 1 <= threshold_bucket <= n_buckets:
        raise ValueError("threshold_bucket 범위가 잘못되었습니다.")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "stage_partition_manifest.json"
    selection_path = output_dir / "model_selection_indices.csv"
    calibration_path = output_dir / "calibration_indices_RESERVED.csv"
    threshold_path = output_dir / "threshold_indices_RESERVED.csv"

    required = {"_row_id", "Exited", "CustomerId", *BASE_FEATURES}
    missing = sorted(required.difference(development.columns))
    if missing:
        raise ValueError(f"Development 필수 컬럼 누락: {missing}")

    development_hash = _row_id_hash(development["_row_id"])
    paths_exist = all(
        path.exists()
        for path in [
            manifest_path,
            selection_path,
            calibration_path,
            threshold_path,
        ]
    )
    reused = False

    if paths_exist:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "development_row_id_sha256": development_hash,
            "development_rows": int(len(development)),
            "n_buckets": int(n_buckets),
            "calibration_bucket": int(calibration_bucket),
            "threshold_bucket": int(threshold_bucket),
            "random_state": int(random_state),
        }
        mismatch = {
            key: (manifest.get(key), value)
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if mismatch:
            raise RuntimeError(
                "기존 05 partition 설정과 현재 Development/설정이 다릅니다: "
                f"{mismatch}. 기존 tuning_outputs를 별도로 보관한 뒤 명시적으로 "
                "제거해야 다시 만들 수 있습니다."
            )
        selection_ids = _load_indices(selection_path)
        calibration_ids = _load_indices(calibration_path)
        threshold_ids = _load_indices(threshold_path)
        reused = True
    else:
        X_raw, y, groups = prepare_group_data(development)
        buckets = make_group_splits(
            X_raw,
            y,
            groups,
            n_splits=n_buckets,
            random_state=random_state,
        )
        bucket_number = np.zeros(len(development), dtype=np.int16)
        for number, (_, valid_idx) in enumerate(buckets, start=1):
            bucket_number[valid_idx] = number
        if np.any(bucket_number == 0):
            raise RuntimeError("일부 Development 행에 partition bucket이 배정되지 않았습니다.")

        row_ids = development["_row_id"].to_numpy(dtype=np.int64)
        calibration_ids = row_ids[bucket_number == calibration_bucket]
        threshold_ids = row_ids[bucket_number == threshold_bucket]
        selection_ids = row_ids[
            ~np.isin(bucket_number, [calibration_bucket, threshold_bucket])
        ]

        pd.DataFrame({"row_id": np.sort(selection_ids)}).to_csv(
            selection_path, index=False
        )
        pd.DataFrame({"row_id": np.sort(calibration_ids)}).to_csv(
            calibration_path, index=False
        )
        pd.DataFrame({"row_id": np.sort(threshold_ids)}).to_csv(
            threshold_path, index=False
        )
        manifest = {
            "created_at": datetime.now().astimezone().isoformat(),
            "search_version": SEARCH_VERSION,
            "development_row_id_sha256": development_hash,
            "development_rows": int(len(development)),
            "n_buckets": int(n_buckets),
            "calibration_bucket": int(calibration_bucket),
            "threshold_bucket": int(threshold_bucket),
            "random_state": int(random_state),
            "policy": (
                "Optuna uses model_selection only. Calibration and threshold "
                "rows are reserved. Sealed Test remains untouched."
            ),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    id_sets = {
        "model_selection": set(map(int, selection_ids)),
        "calibration_RESERVED": set(map(int, calibration_ids)),
        "threshold_RESERVED": set(map(int, threshold_ids)),
    }
    if id_sets["model_selection"] & id_sets["calibration_RESERVED"]:
        raise RuntimeError("model_selection/calibration 행이 겹칩니다.")
    if id_sets["model_selection"] & id_sets["threshold_RESERVED"]:
        raise RuntimeError("model_selection/threshold 행이 겹칩니다.")
    if id_sets["calibration_RESERVED"] & id_sets["threshold_RESERVED"]:
        raise RuntimeError("calibration/threshold 행이 겹칩니다.")
    if set.union(*id_sets.values()) != set(
        map(int, development["_row_id"].to_numpy())
    ):
        raise RuntimeError("05 partition이 Development 전체를 정확히 덮지 않습니다.")

    partitions = []
    group_sets: dict[str, set[str]] = {}
    for name, ids in id_sets.items():
        frame = development[development["_row_id"].isin(ids)]
        group_sets[name] = set(
            frame["CustomerId"].astype("string").fillna("__MISSING_CUSTOMER__")
        )
        partitions.append(
            {
                "partition": name,
                "rows": int(len(frame)),
                "row_rate": float(len(frame) / len(development)),
                "customers": int(frame["CustomerId"].nunique(dropna=False)),
                "positive_rate": float(frame["Exited"].mean()),
            }
        )
    for left, right in [
        ("model_selection", "calibration_RESERVED"),
        ("model_selection", "threshold_RESERVED"),
        ("calibration_RESERVED", "threshold_RESERVED"),
    ]:
        if group_sets[left] & group_sets[right]:
            raise RuntimeError(f"{left}/{right} CustomerId가 겹칩니다.")

    selection = development[
        development["_row_id"].isin(id_sets["model_selection"])
    ].copy()
    report = pd.DataFrame(partitions)
    manifest = dict(manifest)
    manifest["reused_existing_partition"] = reused
    return selection, report, manifest


def model_selection_cv_diagnostics(
    model_selection: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    X_raw, y, groups = prepare_group_data(model_selection)
    rows = []
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X_raw, y),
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


model_selection_group_diagnostics = model_selection_cv_diagnostics


def _base_model_data(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    X_raw, y, groups = prepare_group_data(frame)
    return (
        X_raw[BASE_FEATURES].copy(),
        y.reset_index(drop=True),
        groups.reset_index(drop=True),
        frame["_row_id"].to_numpy(dtype=np.int64),
    )


def suggest_parameters(trial: optuna.Trial, model_name: str) -> dict:
    if model_name == "LightGBM":
        return {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.015, 0.12, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 120
            ),
            "min_split_gain": trial.suggest_float(
                "min_split_gain", 0.0, 1.0
            ),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.65, 1.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-8, 10.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-3, 30.0, log=True
            ),
        }
    if model_name == "XGBoost":
        return {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.015, 0.15, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1.0, 30.0, log=True
            ),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.65, 1.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-8, 10.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-3, 30.0, log=True
            ),
            "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
        }
    if model_name == "CatBoost":
        return {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.015, 0.15, log=True
            ),
            "depth": trial.suggest_int("depth", 4, 9),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 1.0, 30.0, log=True
            ),
            "random_strength": trial.suggest_float(
                "random_strength", 1e-3, 10.0, log=True
            ),
            "bagging_temperature": trial.suggest_float(
                "bagging_temperature", 0.0, 5.0
            ),
            "border_count": trial.suggest_categorical(
                "border_count", [64, 128, 254]
            ),
        }
    raise KeyError(f"지원하지 않는 모델: {model_name}")


def _make_tuned_estimator(
    model_name: str,
    params: dict,
    random_state: int,
):
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=3000,
            objective="binary",
            metric="auc",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
            subsample_freq=1,
            **params,
        )
    if model_name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=3000,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            early_stopping_rounds=100,
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
    if model_name == "CatBoost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=3000,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=random_state,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
            od_type="Iter",
            od_wait=100,
            **params,
        )
    raise KeyError(f"지원하지 않는 모델: {model_name}")


def _catboost_fold_data(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = X_train.copy()
    valid = X_valid.copy()
    for column in CAT_COLS:
        mode = train[column].mode(dropna=True)
        fill_value = str(mode.iloc[0]) if not mode.empty else "__MISSING__"
        train[column] = train[column].fillna(fill_value).astype(str)
        valid[column] = valid[column].fillna(fill_value).astype(str)
    for column in [c for c in train.columns if c not in CAT_COLS]:
        median = train[column].median()
        train[column] = train[column].fillna(median)
        valid[column] = valid[column].fillna(median)
    return train, valid


def _metric_record(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _fit_tuned_fold(
    model_name: str,
    params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    random_state: int,
) -> tuple[np.ndarray, float, float, int | None]:
    estimator = _make_tuned_estimator(model_name, params, random_state)
    fit_start = time.perf_counter()
    if model_name == "CatBoost":
        train_fit, valid_fit = _catboost_fold_data(X_train, X_valid)
        estimator.fit(
            train_fit,
            y_train,
            cat_features=CAT_COLS,
            eval_set=(valid_fit, y_valid),
            use_best_model=True,
        )
        predict_frame = valid_fit
        best_iteration = estimator.get_best_iteration()
    else:
        preprocessor = make_preprocessor(X_train, scaled_numeric=False)
        train_fit = preprocessor.fit_transform(X_train)
        valid_fit = preprocessor.transform(X_valid)
        if model_name == "LightGBM":
            from lightgbm import early_stopping, log_evaluation

            estimator.fit(
                train_fit,
                y_train,
                eval_set=[(valid_fit, y_valid)],
                eval_metric="auc",
                callbacks=[
                    early_stopping(100, verbose=False),
                    log_evaluation(0),
                ],
            )
            best_iteration = estimator.best_iteration_
        else:
            estimator.fit(
                train_fit,
                y_train,
                eval_set=[(valid_fit, y_valid)],
                verbose=False,
            )
            best_iteration = estimator.best_iteration
        predict_frame = valid_fit
    fit_seconds = time.perf_counter() - fit_start

    predict_start = time.perf_counter()
    probabilities = np.asarray(
        estimator.predict_proba(predict_frame)
    )[:, 1]
    predict_seconds = time.perf_counter() - predict_start
    return probabilities, fit_seconds, predict_seconds, best_iteration


def _fit_baseline_fold(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    random_state: int,
) -> tuple[np.ndarray, float, float, int | None]:
    spec = get_model_specs(random_state)[model_name]
    estimator = clone(spec.estimator)
    fit_start = time.perf_counter()
    if model_name == "CatBoost":
        train_fit, valid_fit = _catboost_fold_data(X_train, X_valid)
        estimator.fit(train_fit, y_train, cat_features=CAT_COLS)
        predict_frame = valid_fit
    else:
        preprocessor = make_preprocessor(X_train, scaled_numeric=False)
        train_fit = preprocessor.fit_transform(X_train)
        valid_fit = preprocessor.transform(X_valid)
        estimator.fit(train_fit, y_train)
        predict_frame = valid_fit
    fit_seconds = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    probabilities = np.asarray(
        estimator.predict_proba(predict_frame)
    )[:, 1]
    predict_seconds = time.perf_counter() - predict_start
    return probabilities, fit_seconds, predict_seconds, None


def _storage_url(output_dir: Path) -> str:
    return f"sqlite:///{(output_dir / 'optuna_studies.db').resolve().as_posix()}"


def _study_name(model_name: str, n_splits: int) -> str:
    safe_name = model_name.lower().replace(" ", "_")
    return f"{SEARCH_VERSION}_{safe_name}_{n_splits}fold"


def _export_studies(
    studies: dict[str, optuna.Study],
    output_dir: Path,
) -> None:
    trial_rows = []
    best_params = {}
    summary_rows = []
    for model_name, study in studies.items():
        complete = [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        for trial in study.trials:
            trial_rows.append(
                {
                    "model": model_name,
                    "study_name": study.study_name,
                    "trial": trial.number,
                    "state": trial.state.name,
                    "roc_auc": trial.value,
                    "duration_seconds": (
                        trial.duration.total_seconds()
                        if trial.duration is not None
                        else np.nan
                    ),
                    "params": json.dumps(
                        trial.params, ensure_ascii=False, sort_keys=True
                    ),
                    "fold_roc_auc": json.dumps(
                        trial.user_attrs.get("fold_roc_auc", []),
                        ensure_ascii=False,
                    ),
                    "fold_best_iteration": json.dumps(
                        trial.user_attrs.get("fold_best_iteration", []),
                        ensure_ascii=False,
                    ),
                }
            )
        if complete:
            best_params[model_name] = {
                "study_name": study.study_name,
                "trial": int(study.best_trial.number),
                "roc_auc": float(study.best_value),
                "params": study.best_params,
                "fold_roc_auc": study.best_trial.user_attrs.get(
                    "fold_roc_auc", []
                ),
                "fold_best_iteration": study.best_trial.user_attrs.get(
                    "fold_best_iteration", []
                ),
            }
            summary_rows.append(
                {
                    "model": model_name,
                    "complete_trials": len(complete),
                    "total_trials": len(study.trials),
                    "best_trial": int(study.best_trial.number),
                    "best_roc_auc": float(study.best_value),
                    "best_params": json.dumps(
                        study.best_params,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
    current_models = set(studies)
    trial_path = output_dir / "optuna_trials.csv"
    existing_trials = (
        pd.read_csv(trial_path) if trial_path.exists() else pd.DataFrame()
    )
    if not existing_trials.empty:
        existing_trials = existing_trials[
            ~existing_trials["model"].isin(current_models)
        ]
    combined_trials = pd.concat(
        [existing_trials, pd.DataFrame(trial_rows)],
        ignore_index=True,
    )
    combined_trials.sort_values(["model", "trial"]).to_csv(
        trial_path, index=False
    )

    summary_path = output_dir / "tuning_study_summary.csv"
    existing_summary = (
        pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    )
    if not existing_summary.empty:
        existing_summary = existing_summary[
            ~existing_summary["model"].isin(current_models)
        ]
    combined_summary = pd.concat(
        [existing_summary, pd.DataFrame(summary_rows)],
        ignore_index=True,
    )
    combined_summary.sort_values(
        "best_roc_auc", ascending=False
    ).to_csv(summary_path, index=False)

    best_path = output_dir / "best_params.json"
    existing_best = (
        json.loads(best_path.read_text(encoding="utf-8"))
        if best_path.exists()
        else {}
    )
    existing_best.update(best_params)
    (output_dir / "best_params.json").write_text(
        json.dumps(existing_best, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_best_params(output_dir: Path) -> dict:
    path = output_dir / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(
            "best_params.json이 없습니다. Optuna 튜닝 셀을 먼저 실행하세요."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def run_optuna_tuning(
    model_selection: pd.DataFrame,
    output_dir: Path,
    model_names: Iterable[str] = MODEL_NAMES,
    target_trials: int = 30,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    callback: Callable[[str, dict], None] | None = None,
) -> dict[str, optuna.Study]:
    """Tune requested models and resume each study up to target_trials."""
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = list(model_names)
    unknown = sorted(set(requested).difference(MODEL_NAMES))
    if unknown:
        raise KeyError(f"지원하지 않는 모델: {unknown}")
    if target_trials < 1:
        raise ValueError("target_trials는 1 이상이어야 합니다.")

    X, y, _, _ = _base_model_data(model_selection)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    splits = list(splitter.split(X, y))
    storage = _storage_url(output_dir)
    studies: dict[str, optuna.Study] = {}

    for model_name in requested:
        study = optuna.create_study(
            study_name=_study_name(model_name, n_splits),
            storage=storage,
            direction="maximize",
            sampler=TPESampler(seed=random_state),
            pruner=MedianPruner(
                n_startup_trials=min(5, target_trials),
                n_warmup_steps=1,
            ),
            load_if_exists=True,
        )
        studies[model_name] = study
        counted = sum(
            trial.state
            in {
                optuna.trial.TrialState.COMPLETE,
                optuna.trial.TrialState.PRUNED,
            }
            for trial in study.trials
        )
        remaining = max(0, target_trials - counted)
        if callback:
            callback(
                "model_start",
                {
                    "model": model_name,
                    "target_trials": target_trials,
                    "existing_trials": counted,
                    "remaining_trials": remaining,
                },
            )

        def objective(trial: optuna.Trial) -> float:
            params = suggest_parameters(trial, model_name)
            fold_scores: list[float] = []
            best_iterations: list[int | None] = []
            for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
                if callback:
                    callback(
                        "fold_start",
                        {
                            "model": model_name,
                            "trial": trial.number,
                            "fold": fold,
                            "n_splits": n_splits,
                            "params": params,
                        },
                    )
                probabilities, fit_seconds, predict_seconds, best_iteration = (
                    _fit_tuned_fold(
                        model_name=model_name,
                        params=params,
                        X_train=X.iloc[train_idx],
                        y_train=y.iloc[train_idx],
                        X_valid=X.iloc[valid_idx],
                        y_valid=y.iloc[valid_idx],
                        random_state=random_state + trial.number,
                    )
                )
                metrics = _metric_record(y.iloc[valid_idx], probabilities)
                fold_scores.append(metrics["roc_auc"])
                best_iterations.append(best_iteration)
                running_score = float(np.mean(fold_scores))
                trial.report(running_score, step=fold)
                if callback:
                    callback(
                        "fold_complete",
                        {
                            "model": model_name,
                            "trial": trial.number,
                            "fold": fold,
                            "n_splits": n_splits,
                            "running_roc_auc": running_score,
                            "fit_seconds": fit_seconds,
                            "predict_seconds": predict_seconds,
                            "best_iteration": best_iteration,
                            **metrics,
                        },
                    )
                if trial.should_prune():
                    trial.set_user_attr("fold_roc_auc", fold_scores)
                    trial.set_user_attr(
                        "fold_best_iteration", best_iterations
                    )
                    if callback:
                        callback(
                            "trial_pruned",
                            {
                                "model": model_name,
                                "trial": trial.number,
                                "fold": fold,
                                "running_roc_auc": running_score,
                            },
                        )
                    raise optuna.TrialPruned()
            trial.set_user_attr("fold_roc_auc", fold_scores)
            trial.set_user_attr("fold_best_iteration", best_iterations)
            score = float(np.mean(fold_scores))
            if callback:
                callback(
                    "trial_complete",
                    {
                        "model": model_name,
                        "trial": trial.number,
                        "roc_auc": score,
                        "best_so_far": max(
                            score,
                            study.best_value
                            if any(
                                t.state
                                == optuna.trial.TrialState.COMPLETE
                                for t in study.trials
                            )
                            else score,
                        ),
                    },
                )
            return score

        if remaining:
            study.optimize(
                objective,
                n_trials=remaining,
                n_jobs=1,
                gc_after_trial=True,
                show_progress_bar=False,
            )
        if callback:
            callback(
                "model_complete",
                {
                    "model": model_name,
                    "best_trial": study.best_trial.number,
                    "best_roc_auc": study.best_value,
                    "best_params": study.best_params,
                },
            )
        _export_studies(studies, output_dir)
    return studies


def tuning_study_summary(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "tuning_study_summary.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _mean_cv_summary(folds: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "fit_seconds",
        "predict_seconds",
    ]
    return (
        folds.groupby(["version", "model"], as_index=False)[metrics]
        .mean()
        .sort_values(["roc_auc", "pr_auc", "f1"], ascending=False)
        .reset_index(drop=True)
    )


def evaluate_baseline_and_tuned(
    model_selection: pd.DataFrame,
    output_dir: Path,
    model_names: Iterable[str] = MODEL_NAMES,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    """Create same-fold OOF probabilities for baseline and tuned candidates."""
    output_dir.mkdir(parents=True, exist_ok=True)
    best = load_best_params(output_dir)
    requested = list(model_names)
    missing = sorted(set(requested).difference(best))
    if missing:
        raise RuntimeError(f"튜닝 완료되지 않은 모델이 있습니다: {missing}")

    X, y, _, row_ids = _base_model_data(model_selection)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    splits = list(splitter.split(X, y))
    fold_assignment = np.zeros(len(X), dtype=np.int16)
    oof_columns: dict[str, np.ndarray] = {}
    rows: list[dict] = []

    for version in ["baseline", "tuned"]:
        for model_name in requested:
            probabilities_all = np.full(len(X), np.nan, dtype=float)
            for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
                if callback:
                    callback(
                        "evaluation_start",
                        {
                            "version": version,
                            "model": model_name,
                            "fold": fold,
                            "n_splits": n_splits,
                        },
                    )
                if version == "baseline":
                    probabilities, fit_seconds, predict_seconds, best_iteration = (
                        _fit_baseline_fold(
                            model_name,
                            X.iloc[train_idx],
                            y.iloc[train_idx],
                            X.iloc[valid_idx],
                            random_state,
                        )
                    )
                else:
                    probabilities, fit_seconds, predict_seconds, best_iteration = (
                        _fit_tuned_fold(
                            model_name,
                            best[model_name]["params"],
                            X.iloc[train_idx],
                            y.iloc[train_idx],
                            X.iloc[valid_idx],
                            y.iloc[valid_idx],
                            random_state,
                        )
                    )
                probabilities_all[valid_idx] = probabilities
                fold_assignment[valid_idx] = fold
                record = {
                    "version": version,
                    "model": model_name,
                    "fold": fold,
                    "train_rows": int(len(train_idx)),
                    "valid_rows": int(len(valid_idx)),
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "best_iteration": best_iteration,
                    **_metric_record(y.iloc[valid_idx], probabilities),
                }
                rows.append(record)
                if callback:
                    callback("evaluation_complete", record)
            if np.isnan(probabilities_all).any():
                raise RuntimeError(
                    f"{version}/{model_name} OOF 예측에 빈 행이 있습니다."
                )
            oof_columns[f"{version}_{model_name}"] = probabilities_all

    folds = pd.DataFrame(rows)
    summary = _mean_cv_summary(folds)
    baseline = summary[summary["version"].eq("baseline")][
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
    summary = summary.sort_values(
        ["roc_auc", "pr_auc", "f1"], ascending=False
    ).reset_index(drop=True)

    oof = pd.DataFrame(
        {
            "row_id": row_ids,
            "fold": fold_assignment,
            "y_true": y.to_numpy(),
            **oof_columns,
        }
    )
    folds.to_csv(output_dir / "tuned_model_cv_folds.csv", index=False)
    summary.to_csv(output_dir / "tuned_model_cv_summary.csv", index=False)
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)
    return summary


def _weight_grid(model_names: list[str], step: float = 0.1) -> list[tuple]:
    units = int(round(1.0 / step))
    if not model_names:
        raise ValueError("앙상블 모델이 없습니다.")

    def compositions(total: int, parts: int):
        if parts == 1:
            yield (total,)
            return
        for first in range(total + 1):
            for rest in compositions(total - first, parts - 1):
                yield (first, *rest)

    return [
        tuple(value / units for value in values)
        for values in compositions(units, len(model_names))
    ]


def evaluate_oof_blends(
    output_dir: Path,
    model_names: Iterable[str] = MODEL_NAMES,
    weight_step: float = 0.1,
) -> pd.DataFrame:
    """Compare equal and coarse weighted blends on tuned OOF probabilities."""
    oof_path = output_dir / "oof_predictions.csv"
    if not oof_path.exists():
        raise FileNotFoundError(
            "oof_predictions.csv가 없습니다. 비교 평가 셀을 먼저 실행하세요."
        )
    oof = pd.read_csv(oof_path)
    names = list(model_names)
    columns = [f"tuned_{name}" for name in names]
    missing = sorted(set(columns).difference(oof.columns))
    if missing:
        raise RuntimeError(f"OOF 확률 컬럼 누락: {missing}")

    y = oof["y_true"].to_numpy()
    matrix = oof[columns].to_numpy(dtype=float)
    individual_scores = {
        name: roc_auc_score(y, matrix[:, index])
        for index, name in enumerate(names)
    }
    best_two = sorted(
        individual_scores,
        key=individual_scores.get,
        reverse=True,
    )[:2]
    best_two_indices = [names.index(name) for name in best_two]
    search_rows = []
    for weights in _weight_grid(names, weight_step):
        probability = matrix @ np.asarray(weights)
        search_rows.append(
            {
                **{
                    f"weight_{name}": weight
                    for name, weight in zip(names, weights)
                },
                "pr_auc": float(average_precision_score(y, probability)),
                "roc_auc": float(roc_auc_score(y, probability)),
            }
        )
    weight_search = pd.DataFrame(search_rows).sort_values(
        ["roc_auc", "pr_auc"], ascending=False
    ).reset_index(drop=True)
    best_weights = np.asarray(
        [weight_search.iloc[0][f"weight_{name}"] for name in names],
        dtype=float,
    )

    candidates = {
        f"equal_all_{len(names)}": matrix.mean(axis=1),
        "equal_best_2": matrix[:, best_two_indices].mean(axis=1),
        "optimized_coarse_weights": matrix @ best_weights,
    }
    fold_rows = []
    for candidate, probabilities in candidates.items():
        for fold in sorted(oof["fold"].unique()):
            mask = oof["fold"].eq(fold).to_numpy()
            fold_rows.append(
                {
                    "candidate": candidate,
                    "fold": int(fold),
                    **_metric_record(y[mask], probabilities[mask]),
                }
            )
    folds = pd.DataFrame(fold_rows)
    metrics = ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    summary = (
        folds.groupby("candidate", as_index=False)[metrics]
        .mean()
        .sort_values(["roc_auc", "pr_auc", "f1"], ascending=False)
        .reset_index(drop=True)
    )
    tuned_summary_path = output_dir / "tuned_model_cv_summary.csv"
    tuned_summary = pd.read_csv(tuned_summary_path)
    tuned_only = tuned_summary[tuned_summary["version"].eq("tuned")]
    best_single = float(tuned_only["roc_auc"].max())
    summary["best_single_roc_auc"] = best_single
    summary["roc_auc_delta_vs_best_single"] = summary["roc_auc"] - best_single

    metadata = {
        "individual_oof_roc_auc": individual_scores,
        "equal_best_2_models": best_two,
        "optimized_weights": {
            name: float(weight)
            for name, weight in zip(names, best_weights)
        },
        "warning": (
            "Coarse weights were selected on model-selection OOF predictions. "
            "Final evidence still requires the sealed Test."
        ),
    }
    folds.to_csv(output_dir / "blend_cv_folds.csv", index=False)
    summary.to_csv(output_dir / "blend_cv_summary.csv", index=False)
    weight_search.to_csv(output_dir / "blend_weight_search.csv", index=False)
    (output_dir / "blend_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def final_candidate_table(output_dir: Path) -> pd.DataFrame:
    model_path = output_dir / "tuned_model_cv_summary.csv"
    blend_path = output_dir / "blend_cv_summary.csv"
    if not model_path.exists() or not blend_path.exists():
        raise FileNotFoundError(
            "튜닝 모델 평가와 blend 평가를 먼저 완료하세요."
        )
    models = pd.read_csv(model_path)
    models = models[models["version"].eq("tuned")].copy()
    models["candidate_type"] = "single_model"
    models["candidate"] = models["model"]
    blends = pd.read_csv(blend_path).copy()
    blends["candidate_type"] = "blend"
    columns = [
        "candidate_type",
        "candidate",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
    ]
    result = pd.concat(
        [models[columns], blends[columns]],
        ignore_index=True,
    )
    return result.sort_values(
        ["roc_auc", "pr_auc", "f1"], ascending=False
    ).reset_index(drop=True)
