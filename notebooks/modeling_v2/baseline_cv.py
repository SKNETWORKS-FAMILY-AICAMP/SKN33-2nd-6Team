"""Leakage-safe partitions and ROC-AUC-first baseline cross-validation.

The sealed Test is split first.  Development is then divided into model
selection, calibration, and threshold-validation partitions before any feature
or model choice is made.  Stages 01-06 receive only model-selection rows.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime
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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COL = "Exited"
DROP_COLS = ["id", "CustomerId", "Surname"]
CAT_COLS = ["Geography", "Gender"]
RANDOM_STATE = 42
PARTITION_VERSION = "v2_roc_auc_stratified_partitions"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object
    scaled_numeric: bool = False
    native_catboost: bool = False


def find_app_dir() -> Path:
    """Find the team repository root from either PyCharm or notebook cwd.

    The current team repository stores the dataset at ``data/raw/train.csv``.
    The legacy ``DEMO/bank2_churn_app`` layout is still recognized so existing
    local experiment outputs can be inspected without moving them.
    """
    cwd = Path.cwd().resolve()
    candidates: list[Path] = []
    for base in [cwd, *cwd.parents]:
        candidates.extend(
            [
                base,
                base / "DEMO" / "bank2_churn_app",
            ]
        )
    for candidate in candidates:
        if (
            (candidate / "data" / "raw" / "train.csv").is_file()
            and (candidate / "src").is_dir()
            and (candidate / "notebooks").is_dir()
        ):
            return candidate
        if (candidate / "train.csv").is_file() and (candidate / "app.py").is_file():
            return candidate
    raise FileNotFoundError(
        "팀 저장소 루트를 찾지 못했습니다. PyCharm에서 2nd_project_team6을 프로젝트로 연 뒤 다시 실행하세요."
    )


def find_data_path(project_root: Path) -> Path:
    """Return the raw training CSV for the current or legacy repository layout."""
    candidates = [
        project_root / "data" / "raw" / "train.csv",
        project_root / "train.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "학습 데이터를 찾지 못했습니다. data/raw/train.csv 경로를 확인하세요."
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_development_split(
    data_path: Path,
    output_dir: Path,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict]:
    """Create or reuse a stratified split, returning development rows only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "split_manifest.json"
    dev_index_path = output_dir / "development_indices.csv"
    test_index_path = output_dir / "test_indices_SEALED.csv"
    data_hash = sha256_file(data_path)

    raw = pd.read_csv(data_path)
    required = {TARGET_COL, *DROP_COLS, *CAT_COLS}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"필수 컬럼 누락: {missing}")
    if raw[TARGET_COL].isna().any():
        raise ValueError("타깃에 결측치가 있어 분할을 중단합니다.")
    if not set(raw[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError("Exited는 0/1 이진 타깃이어야 합니다.")

    can_reuse = manifest_path.exists() and dev_index_path.exists() and test_index_path.exists()
    if can_reuse:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        same_source = (
            manifest.get("data_sha256") == data_hash
            and manifest.get("row_count") == len(raw)
            and manifest.get("random_state") == random_state
            and manifest.get("test_size") == test_size
        )
        if not same_source:
            raise RuntimeError(
                "기존 split manifest와 현재 데이터/설정이 다릅니다. "
                "기존 outputs를 별도로 보관한 뒤 split 파일을 명시적으로 제거해야 합니다."
            )
        dev_indices = pd.read_csv(dev_index_path)["row_id"].to_numpy()
        reused = True
    else:
        all_indices = np.arange(len(raw))
        dev_indices, test_indices = train_test_split(
            all_indices,
            test_size=test_size,
            stratify=raw[TARGET_COL],
            random_state=random_state,
        )
        dev_indices = np.sort(dev_indices)
        test_indices = np.sort(test_indices)
        pd.DataFrame({"row_id": dev_indices}).to_csv(dev_index_path, index=False)
        # Test labels/features are deliberately not exported at this stage.
        pd.DataFrame({"row_id": test_indices}).to_csv(test_index_path, index=False)
        manifest = {
            "created_at": datetime.now().astimezone().isoformat(),
            "source_file": data_path.name,
            "data_sha256": data_hash,
            "row_count": int(len(raw)),
            "development_rows": int(len(dev_indices)),
            "test_rows": int(len(test_indices)),
            "test_size": test_size,
            "random_state": random_state,
            "stratified_by": TARGET_COL,
            "test_policy": "SEALED: baseline CV must not load test rows or labels",
            "python": platform.python_version(),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        reused = False

    development = raw.iloc[dev_indices].copy()
    development.insert(0, "_row_id", dev_indices)
    manifest = dict(manifest)
    manifest["reused_existing_split"] = reused
    del raw
    return development, manifest


def _row_id_hash(row_ids: pd.Series | np.ndarray) -> str:
    values = np.sort(np.asarray(row_ids, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _load_partition_ids(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"partition 파일이 없습니다: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != ["row_id"]:
        raise ValueError(f"partition 파일 형식이 잘못되었습니다: {path}")
    return frame["row_id"].to_numpy(dtype=np.int64)


def prepare_analysis_partitions(
    development: pd.DataFrame,
    output_dir: Path,
    calibration_rate: float = 0.10,
    threshold_rate: float = 0.10,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Create or reuse Development-stage partitions.

    ``calibration_rate`` and ``threshold_rate`` are proportions of Development,
    not of the original raw dataset.  CustomerId is deliberately not used as a
    grouping key because the observed duplicate structure does not support the
    assumption that equal IDs identify the same real customer.
    """
    if not 0 < calibration_rate < 1:
        raise ValueError("calibration_rate는 0과 1 사이여야 합니다.")
    if not 0 < threshold_rate < 1:
        raise ValueError("threshold_rate는 0과 1 사이여야 합니다.")
    reserved_rate = calibration_rate + threshold_rate
    if reserved_rate >= 0.50:
        raise ValueError("calibration+threshold 비율은 Development의 50% 미만이어야 합니다.")
    required = {"_row_id", TARGET_COL}
    missing = sorted(required.difference(development.columns))
    if missing:
        raise ValueError(f"Development 필수 컬럼 누락: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "stage_partition_manifest.json"
    selection_path = output_dir / "model_selection_indices.csv"
    calibration_path = output_dir / "calibration_indices_RESERVED.csv"
    threshold_path = output_dir / "threshold_indices_RESERVED.csv"
    paths = [manifest_path, selection_path, calibration_path, threshold_path]
    development_hash = _row_id_hash(development["_row_id"])
    expected = {
        "partition_version": PARTITION_VERSION,
        "development_row_id_sha256": development_hash,
        "development_rows": int(len(development)),
        "calibration_rate": float(calibration_rate),
        "threshold_rate": float(threshold_rate),
        "random_state": int(random_state),
    }

    reused = False
    if all(path.exists() for path in paths):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatch = {
            key: (manifest.get(key), value)
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if mismatch:
            raise RuntimeError(
                "기존 stage partition과 현재 데이터/설정이 다릅니다. "
                "새 output_dir를 사용하세요: "
                f"{mismatch}"
            )
        selection_ids = _load_partition_ids(selection_path)
        calibration_ids = _load_partition_ids(calibration_path)
        threshold_ids = _load_partition_ids(threshold_path)
        reused = True
    else:
        positions = np.arange(len(development))
        y = development[TARGET_COL].astype(int).to_numpy()
        selection_pos, reserved_pos = train_test_split(
            positions,
            test_size=reserved_rate,
            stratify=y,
            random_state=random_state,
        )
        threshold_share_of_reserved = threshold_rate / reserved_rate
        calibration_pos, threshold_pos = train_test_split(
            reserved_pos,
            test_size=threshold_share_of_reserved,
            stratify=y[reserved_pos],
            random_state=random_state + 1,
        )
        row_ids = development["_row_id"].to_numpy(dtype=np.int64)
        selection_ids = np.sort(row_ids[selection_pos])
        calibration_ids = np.sort(row_ids[calibration_pos])
        threshold_ids = np.sort(row_ids[threshold_pos])
        pd.DataFrame({"row_id": selection_ids}).to_csv(selection_path, index=False)
        pd.DataFrame({"row_id": calibration_ids}).to_csv(calibration_path, index=False)
        pd.DataFrame({"row_id": threshold_ids}).to_csv(threshold_path, index=False)
        manifest = {
            **expected,
            "created_at": datetime.now().astimezone().isoformat(),
            "model_selection_rows": int(len(selection_ids)),
            "calibration_rows": int(len(calibration_ids)),
            "threshold_rows": int(len(threshold_ids)),
            "stratified_by": TARGET_COL,
            "grouping_key": None,
            "policy": (
                "Stages 01-06 use model_selection only. Stage 07 opens "
                "calibration. Stage 08 opens threshold. Sealed Test remains "
                "unused until the final comparison."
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
    names = list(id_sets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            if id_sets[left] & id_sets[right]:
                raise RuntimeError(f"{left}/{right} partition 행이 겹칩니다.")
    development_ids = set(
        map(int, development["_row_id"].to_numpy(dtype=np.int64))
    )
    if set.union(*id_sets.values()) != development_ids:
        raise RuntimeError("stage partition이 Development 전체를 정확히 덮지 않습니다.")

    model_selection = development[
        development["_row_id"].isin(selection_ids)
    ].copy()
    report = pd.DataFrame(
        [
            {
                "partition": "model_selection",
                "rows": int(len(selection_ids)),
                "row_rate": float(len(selection_ids) / len(development)),
                "positive_rate": float(model_selection[TARGET_COL].mean()),
                "usage": "Stages 01-06",
            },
            {
                "partition": "calibration_RESERVED",
                "rows": int(len(calibration_ids)),
                "row_rate": float(len(calibration_ids) / len(development)),
                "positive_rate": np.nan,
                "usage": "Stage 07 only",
            },
            {
                "partition": "threshold_RESERVED",
                "rows": int(len(threshold_ids)),
                "row_rate": float(len(threshold_ids) / len(development)),
                "positive_rate": np.nan,
                "usage": "Stage 08 only",
            },
        ]
    )
    manifest = dict(manifest)
    manifest["reused_existing_partition"] = reused
    return model_selection, report, manifest


def load_model_selection_partition(
    development: pd.DataFrame,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    """Load only the model-selection rows created in stage 01."""
    manifest_path = output_dir / "stage_partition_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("01의 stage partition 셀을 먼저 실행하세요.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current_hash = _row_id_hash(development["_row_id"])
    if manifest.get("development_row_id_sha256") != current_hash:
        raise RuntimeError("01 partition과 현재 Development가 다릅니다.")
    selection_ids = _load_partition_ids(output_dir / "model_selection_indices.csv")
    model_selection = development[
        development["_row_id"].isin(selection_ids)
    ].copy()
    if len(model_selection) != int(manifest["model_selection_rows"]):
        raise RuntimeError("model-selection 행 수가 manifest와 다릅니다.")
    return model_selection, manifest


def development_quality_report(development: pd.DataFrame) -> pd.DataFrame:
    """Compact checks computed only on the development partition."""
    feature_frame = development.drop(columns=["_row_id"])
    rows = [
        ("행 수", len(feature_frame)),
        ("열 수", feature_frame.shape[1]),
        ("전체 결측치", int(feature_frame.isna().sum().sum())),
        ("완전 중복행", int(feature_frame.duplicated().sum())),
        ("이탈 건수", int(feature_frame[TARGET_COL].sum())),
        ("이탈률", float(feature_frame[TARGET_COL].mean())),
        ("CustomerId 고유값", int(feature_frame["CustomerId"].nunique())),
        ("CustomerId 최대 반복", int(feature_frame["CustomerId"].value_counts().max())),
    ]
    return pd.DataFrame(rows, columns=["항목", "값"])


def feature_target(development: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = development.drop(columns=["_row_id"])
    y = data[TARGET_COL].astype(int)
    X = data.drop(columns=[TARGET_COL, *DROP_COLS])
    return X, y


def make_preprocessor(X: pd.DataFrame, scaled_numeric: bool) -> ColumnTransformer:
    cat_cols = [col for col in CAT_COLS if col in X.columns]
    num_cols = [col for col in X.columns if col not in cat_cols]
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scaled_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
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


def get_model_specs(random_state: int = RANDOM_STATE) -> dict[str, ModelSpec]:
    """Fixed, untuned baselines. Imports are local to give useful setup errors."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC

    try:
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise ImportError(
            "부스팅 라이브러리가 없습니다. modeling_v2/requirements.txt를 먼저 설치하세요."
        ) from exc

    specs = [
        ModelSpec(
            "Logistic Regression",
            LogisticRegression(max_iter=2000, solver="lbfgs", random_state=random_state),
            scaled_numeric=True,
        ),
        ModelSpec(
            "KNN",
            KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1),
            scaled_numeric=True,
        ),
        ModelSpec(
            "Linear SVM",
            LinearSVC(C=1.0, dual="auto", random_state=random_state),
            scaled_numeric=True,
        ),
        ModelSpec(
            "Random Forest",
            RandomForestClassifier(n_estimators=250, random_state=random_state, n_jobs=-1),
        ),
        ModelSpec(
            "XGBoost",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                tree_method="hist",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            "CatBoost",
            CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.05,
                loss_function="Logloss",
                verbose=False,
                allow_writing_files=False,
                random_seed=random_state,
                thread_count=-1,
            ),
            native_catboost=True,
        ),
        ModelSpec(
            "LightGBM",
            LGBMClassifier(
                n_estimators=300,
                max_depth=-1,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=random_state,
                n_jobs=-1,
                verbosity=-1,
            ),
        ),
    ]
    return {spec.name: spec for spec in specs}


def _catboost_fold_data(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit imputation values on the training fold only."""
    train = X_train.copy()
    valid = X_valid.copy()
    for col in CAT_COLS:
        mode = train[col].mode(dropna=True)
        fill_value = str(mode.iloc[0]) if not mode.empty else "__MISSING__"
        train[col] = train[col].fillna(fill_value).astype(str)
        valid[col] = valid[col].fillna(fill_value).astype(str)
    for col in [c for c in train.columns if c not in CAT_COLS]:
        median = train[col].median()
        train[col] = train[col].fillna(median)
        valid[col] = valid[col].fillna(median)
    return train, valid


def _scores(model: object, X_valid: pd.DataFrame | np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X_valid))[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X_valid))
    raise TypeError(f"{type(model).__name__}에는 확률 또는 decision score가 없습니다.")


def _write_checkpoint(rows: list[dict], confusion_rows: list[dict], output_dir: Path) -> None:
    pd.DataFrame(rows).to_csv(output_dir / "baseline_cv_folds.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(output_dir / "baseline_confusion_matrices.csv", index=False)
    summarize_results(pd.DataFrame(rows)).to_csv(output_dir / "baseline_cv_summary.csv", index=False)


def summarize_results(fold_results: pd.DataFrame) -> pd.DataFrame:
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
    ]
    summary = fold_results.groupby("model", as_index=False)[metric_cols].mean()
    return summary.sort_values(
        ["roc_auc", "pr_auc", "f1"],
        ascending=False,
    ).reset_index(drop=True)


def load_saved_results(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_path = output_dir / "baseline_cv_folds.csv"
    confusion_path = output_dir / "baseline_confusion_matrices.csv"
    folds = pd.read_csv(fold_path) if fold_path.exists() else pd.DataFrame()
    confusions = pd.read_csv(confusion_path) if confusion_path.exists() else pd.DataFrame()
    return folds, confusions


def run_baseline_cv(
    development: pd.DataFrame,
    output_dir: Path,
    model_names: Iterable[str],
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    resume: bool = True,
    callback: Callable[[str, dict], None] | None = None,
) -> pd.DataFrame:
    """Run selected models and checkpoint after every completed fold."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = get_model_specs(random_state)
    requested = list(model_names)
    unknown = sorted(set(requested).difference(specs))
    if unknown:
        raise KeyError(f"알 수 없는 모델: {unknown}")

    X, y = feature_target(development)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(X, y))
    saved_folds, saved_confusions = load_saved_results(output_dir)
    rows = saved_folds.to_dict("records") if resume and not saved_folds.empty else []
    confusion_rows = saved_confusions.to_dict("records") if resume and not saved_confusions.empty else []
    completed = {(str(row["model"]), int(row["fold"])) for row in rows}

    for model_name in requested:
        spec = specs[model_name]
        for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
            if (model_name, fold_number) in completed:
                if callback:
                    callback("skip", {"model": model_name, "fold": fold_number, "n_splits": n_splits})
                continue

            X_train = X.iloc[train_idx]
            X_valid = X.iloc[valid_idx]
            y_train = y.iloc[train_idx]
            y_valid = y.iloc[valid_idx]
            if callback:
                callback(
                    "start",
                    {
                        "model": model_name,
                        "fold": fold_number,
                        "n_splits": n_splits,
                        "train_rows": len(train_idx),
                        "valid_rows": len(valid_idx),
                    },
                )

            if spec.native_catboost:
                X_train_fit, X_valid_fit = _catboost_fold_data(X_train, X_valid)
                model = clone(spec.estimator)
                fit_start = time.perf_counter()
                model.fit(X_train_fit, y_train, cat_features=CAT_COLS)
                fit_seconds = time.perf_counter() - fit_start
            else:
                preprocessor = make_preprocessor(X_train, spec.scaled_numeric)
                model = Pipeline([("preprocessor", preprocessor), ("model", clone(spec.estimator))])
                fit_start = time.perf_counter()
                model.fit(X_train, y_train)
                fit_seconds = time.perf_counter() - fit_start
                X_valid_fit = X_valid

            predict_start = time.perf_counter()
            predictions = np.asarray(model.predict(X_valid_fit)).astype(int).ravel()
            scores = _scores(model, X_valid_fit)
            predict_seconds = time.perf_counter() - predict_start
            tn, fp, fn, tp = confusion_matrix(y_valid, predictions, labels=[0, 1]).ravel()

            result = {
                "model": model_name,
                "fold": fold_number,
                "train_rows": len(train_idx),
                "valid_rows": len(valid_idx),
                "positive_rate": float(y_valid.mean()),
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
                {"model": model_name, "fold": fold_number, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
            )
            _write_checkpoint(rows, confusion_rows, output_dir)
            if callback:
                callback("complete", {**result, "tn": tn, "fp": fp, "fn": fn, "tp": tp})

    fold_results = pd.DataFrame(rows)
    return summarize_results(fold_results)
