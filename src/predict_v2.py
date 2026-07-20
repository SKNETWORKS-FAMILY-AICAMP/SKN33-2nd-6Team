"""Inference utilities for the fixed v2 probability ensemble.

Both prediction and optional local explanation now refer to the exact final
CatBoost/LightGBM/XGBoost ensemble.  No single member is used as a SHAP proxy.
"""

from __future__ import annotations

import json
import sys

import joblib
import pandas as pd

from src.explain_v2 import EnsemblePermutationExplainer
from src.paths import MODEL_V2_PATH, V2_OWN_DIR, V2_SCRIPTS_DIR, V2_SHAP_DIR


_FINAL_REFIT_DIR = V2_SCRIPTS_DIR / "final_refit_outputs_roc_auc_v2"


def _ensure_v2_scripts_importable() -> None:
    path = str(V2_SCRIPTS_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)


def load_v2_artifact(path=MODEL_V2_PATH):
    """Load the serialised CalibratedEnsembleBundle."""

    _ensure_v2_scripts_importable()
    return joblib.load(path)


def load_v2_metadata() -> dict:
    """Load frozen probability metrics and the team's operating policy."""

    metrics = pd.read_csv(_FINAL_REFIT_DIR / "sealed_test_metrics.csv").iloc[0]
    adopted_policy_path = V2_OWN_DIR / "09_adopted_policy.json"
    if not adopted_policy_path.exists():
        raise FileNotFoundError(
            f"운영 정책 파일이 없습니다: {adopted_policy_path}"
        )
    policy = json.loads(adopted_policy_path.read_text(encoding="utf-8"))
    return {
        "model_name": "CatBoost+LightGBM+XGBoost 동일가중 앙상블",
        "policy": policy["policy"],
        "best_threshold": float(policy["threshold"]),
        "fn_cost": int(policy["fn_cost"]),
        "fp_cost": int(policy["fp_cost"]),
        "roc_auc": float(metrics["roc_auc"]),
        "pr_auc": float(metrics["pr_auc"]),
        "brier_score": float(metrics["brier_score"]),
    }


def load_v2_threshold_candidates() -> pd.DataFrame:
    """Threshold candidates estimated on the independent holdout."""

    return pd.read_csv(_FINAL_REFIT_DIR / "final_threshold_candidates.csv")


def load_v2_threshold_sweep() -> pd.DataFrame:
    """Cost curve from the independent threshold holdout."""

    return pd.read_csv(V2_OWN_DIR / "09_threshold_sweep_holdout.csv")


def predict_customer_v2(
    input_dict: dict,
    bundle,
    background: pd.DataFrame | None = None,
    n_permutations: int = 5,
) -> tuple[float, object]:
    """Return final ensemble probability and matching permutation SHAP values.

    The tuple shape is kept compatible with the previous Streamlit helper, but
    the second value now explains the exact ensemble probability rather than
    the CatBoost member alone.
    """

    row = pd.DataFrame([input_dict])[list(bundle.feature_names)]
    if background is None:
        background = pd.read_csv(
            V2_SHAP_DIR / "ensemble_shap_background.csv"
        ).drop(columns=["row_id"], errors="ignore")
    result = EnsemblePermutationExplainer(bundle, background).explain(
        row,
        n_permutations=n_permutations,
        random_state=42,
    )
    return float(result.prediction), result.values.copy()
