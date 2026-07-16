"""저장된 Pipeline을 불러와 추론하는 함수. 학습 코드와 Streamlit 앱이 동일하게 사용한다."""
import numpy as np
import pandas as pd
import joblib

from src.paths import MODEL_PATH


def load_artifact(path=MODEL_PATH):
    return joblib.load(path)


def get_positive_class_shap(sv):
    """RandomForest 등 sklearn 다중클래스 스타일 모델은 SHAP이
    (n_samples, n_features, n_classes) 형태로 반환된다. XGBoost/LightGBM은
    (n_samples, n_features)로 바로 나온다. 둘 다 양성 클래스(1) 기준으로 통일한다."""
    sv = np.array(sv)
    if sv.ndim == 3:
        return sv[..., 1]
    return sv


def predict_customer(input_dict, artifact):
    """단일 고객 정보(dict) -> (이탈확률, SHAP 기여도 배열)."""
    pre = artifact["preprocessor"]
    model = artifact["model"]
    explainer = artifact["explainer"]
    feature_cols = artifact["feature_cols"]

    row = pd.DataFrame([input_dict])[feature_cols]
    row_t = pre.transform(row)
    proba = model.predict_proba(row_t)[0, 1]
    shap_values = get_positive_class_shap(explainer.shap_values(row_t))[0]
    return proba, shap_values
