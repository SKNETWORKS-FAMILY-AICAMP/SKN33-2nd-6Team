"""Project-wide paths."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "train.csv"

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
MODEL_V2_PATH = MODEL_DIR / "v2" / "churn_pipeline_v2.joblib"

ARTIFACT_DIR = ROOT / "artifacts"
V2_OWN_DIR = ARTIFACT_DIR / "v2_own"
V2_SHAP_DIR = ARTIFACT_DIR / "v2_shap"
V2_SCRIPTS_DIR = ROOT / "notebooks" / "modeling_v2"
