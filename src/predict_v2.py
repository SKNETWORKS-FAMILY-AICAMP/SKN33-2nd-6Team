"""v2(CatBoost+LightGBM+XGBoost 동일가중 앙상블) 모델 추론.

이탈 확률은 v2 아티팩트 원본 그대로(3개 모델 앙상블 평균)를 쓰고,
SHAP 개별 설명은 대표 모델인 CatBoost 하나로 낸다. 팀 결정 사유:
세 모델 성능이 사실상 동률(ROC-AUC 차이 0.0001 수준)이고, CatBoost는
범주형(국가·성별)을 원핫인코딩 없이 그대로 다뤄 설명이 더 깔끔하기 때문
(MODEL_VALIDATION_V2 검토 메모 참고).

v2 아티팩트(`CalibratedEnsembleBundle`) 클래스 정의가
notebooks/modeling_v2/probability_calibration.py에 있어, 언피클 전에
그 폴더를 sys.path에 추가해야 한다 — load_v2_artifact()가 처리한다.
"""
import json
import sys

import numpy as np
import pandas as pd
import joblib
import shap

from src.paths import MODEL_V2_PATH, V2_OWN_DIR, V2_SCRIPTS_DIR
from src.predict import get_positive_class_shap

_explainer_cache = {}

_FINAL_REFIT_DIR = V2_SCRIPTS_DIR / "final_refit_outputs_roc_auc_v2"


def _ensure_v2_scripts_importable():
    p = str(V2_SCRIPTS_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_v2_artifact(path=MODEL_V2_PATH):
    """CalibratedEnsembleBundle을 불러온다."""
    _ensure_v2_scripts_importable()
    return joblib.load(path)


def _get_catboost_explainer(bundle):
    key = id(bundle)
    if key not in _explainer_cache:
        _explainer_cache[key] = shap.TreeExplainer(bundle.catboost)
    return _explainer_cache[key]


def get_catboost_shap(X: pd.DataFrame, bundle) -> np.ndarray:
    """X(원본 10개 피처 DataFrame)에 대한 CatBoost 기준 SHAP 값(양성 클래스)을 반환."""
    explainer = _get_catboost_explainer(bundle)
    cb_frame = bundle._catboost_frame(X[list(bundle.feature_names)])
    return get_positive_class_shap(explainer.shap_values(cb_frame))


def load_v2_metadata() -> dict:
    """v2의 threshold·정책·Test 성능 요약.

    ROC-AUC/PR-AUC/Brier는 threshold와 무관한 순수 판별력·보정 지표라 팀원이 보고한
    sealed_test_metrics.csv 값을 그대로 쓴다(단일 값이라 어떤 threshold 정책이든 동일).

    threshold·정책은 v2 저자 본인의 최종 선택(recall_at_least_80)도 아니고, 한때 시도했던
    "우리 Validation에서 직접 재탐색"도 아니다 — 그 재탐색은 Validation의 89.83%가 v2 최종
    재학습 데이터와 겹쳐(오염) 폐기했다. 대신 v2 파이프라인이 학습에서 완전히 제외해 둔 독립
    threshold-holdout(13,203행)에서 계산된 09_adopted_policy.json(팀 비용행렬 FN:FP=3:1
    기준, scripts/generate_v2_comparison.py가 final_threshold_candidates.csv에서 그대로
    가져와 저장)을 사용한다.
    """
    metrics = pd.read_csv(_FINAL_REFIT_DIR / "sealed_test_metrics.csv").iloc[0]
    adopted_policy_path = V2_OWN_DIR / "09_adopted_policy.json"
    if not adopted_policy_path.exists():
        raise FileNotFoundError(
            f"{adopted_policy_path}가 없습니다. 먼저 `python scripts/generate_v2_comparison.py`를 실행해 "
            "팀 결정(FN:FP=3:1)에 맞춘 v2 threshold를 생성하세요."
        )
    policy = json.loads(adopted_policy_path.read_text(encoding="utf-8"))
    return {
        "model_name": "CatBoost+LightGBM+XGBoost 앙상블",
        "policy": policy["policy"],
        "best_threshold": policy["threshold"],
        "fn_cost": policy["fn_cost"],
        "fp_cost": policy["fp_cost"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "brier_score": metrics["brier_score"],
    }


def load_v2_threshold_candidates() -> pd.DataFrame:
    """v2 파이프라인이 독립 threshold-holdout(13,203행)에서 계산해 둔 정책별 threshold 후보.

    학습에 전혀 쓰이지 않은 데이터라 우리 Validation과 달리 오염 문제가 없다.
    """
    return pd.read_csv(_FINAL_REFIT_DIR / "final_threshold_candidates.csv")


def load_v2_threshold_sweep() -> pd.DataFrame:
    """v2의 총비용(FN×3+FP×1) vs threshold 튜닝 곡선.

    독립 threshold-holdout(13,203행, 학습에 전혀 미사용)에서 grid search로 재현한 것으로,
    scripts/generate_v2_comparison.py가 생성한다. 최솟값이 09_adopted_policy.json의
    threshold(final_threshold_candidates.csv의 cost_fp1_fn3_min)와 같은 confusion matrix로
    수렴함을 확인했다 — 기존 모델의 threshold 결정 화면과 같은 형태의 곡선을 보여주기 위함.
    """
    return pd.read_csv(V2_OWN_DIR / "09_threshold_sweep_holdout.csv")


def predict_customer_v2(input_dict: dict, bundle):
    """단일 고객 정보(dict) -> (이탈확률, SHAP 기여도 배열).
    확률은 3개 모델 앙상블 평균(bundle.predict_proba), SHAP은 CatBoost 단독 기준."""
    row = pd.DataFrame([input_dict])[list(bundle.feature_names)]
    proba = bundle.predict_proba(row)[0, 1]
    shap_values = get_catboost_shap(row, bundle)[0]
    return proba, shap_values
