"""프로젝트 공통 경로 상수."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "train.csv"

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"

ARTIFACT_DIR = ROOT / "artifacts"
