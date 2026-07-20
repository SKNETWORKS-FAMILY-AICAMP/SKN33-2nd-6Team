"""고객 정보를 입력해 이탈 위험도와 SHAP 기반 개인별 설명을 진단하는 페이지.
홈에서 고른 모델(기존/v2)에 따라 예측·SHAP 로직이 분기된다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import get_artifact, get_v2_artifact, get_v2_metadata, get_selected_model, render_model_toggle
from src.features import clean_feature_label
from src.predict import predict_customer
from src.predict_v2 import predict_customer_v2

artifact = get_artifact()
cat_cols = artifact["cat_cols"]
cat_options = artifact["cat_options"]
medians = artifact["medians"]

st.subheader("🔍 개별 고객 진단 — 고객 정보 입력")
selected = render_model_toggle()
st.divider()

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**기본 정보**")
        age = st.slider("나이", 18, 92, 38)
        gender = st.selectbox("성별", cat_options["Gender"])
        geography = st.selectbox("국가", cat_options["Geography"])
        credit_score = st.slider("신용점수", 350, 850, 650)

    with col2:
        st.markdown("**거래 정보**")
        tenure = st.slider("거래기간(년)", 0, 10, 5)
        balance = st.number_input("계좌잔액", 0.0, 250000.0, 76000.0, step=1000.0)
        num_products = st.slider("이용 상품 수", 1, 4, 1)
        has_cr_card = st.selectbox("신용카드 보유", [1, 0], format_func=lambda x: "보유" if x == 1 else "미보유")

    with col3:
        st.markdown("**활동성 & 소득**")
        is_active = st.selectbox("활동 회원 여부", [1, 0], format_func=lambda x: "활동" if x == 1 else "비활동")
        estimated_salary = st.number_input("추정 연봉", 0.0, 200000.0, 100000.0, step=1000.0)

    submitted = st.form_submit_button("이탈 위험도 진단하기", use_container_width=True)

if submitted:
    base = dict(medians)
    base.update({c: cat_options[c][0] for c in cat_cols})
    base.update({
        "CreditScore": credit_score, "Geography": geography, "Gender": gender, "Age": age,
        "Tenure": tenure, "Balance": balance, "NumOfProducts": num_products,
        "HasCrCard": has_cr_card, "IsActiveMember": is_active, "EstimatedSalary": estimated_salary,
    })

    if selected == "v2":
        v2_bundle = get_v2_artifact()
        v2_meta = get_v2_metadata()
        proba, shap_values = predict_customer_v2(base, v2_bundle)
        feat_names = list(v2_bundle.feature_names)
        best_th = v2_meta["best_threshold"]
        threshold_caption = (
            f"판단 기준(threshold)={best_th:.4f} · 비용행렬(FN:FP={v2_meta['fn_cost']}:{v2_meta['fp_cost']}) 기반 결정"
            f"(기존 모델과 동일 방식, v2 자체 독립 threshold-holdout에서 계산) — SHAP 설명은 대표 모델 CatBoost 기준(예측 확률은 3개 모델 평균)"
        )
    else:
        proba, shap_values = predict_customer(base, artifact)
        feat_names = artifact["feature_names"]
        best_th = artifact.get("best_threshold", 0.5)
        threshold_caption = f"판단 기준(threshold)={best_th} · 비용행렬(FN:FP={artifact.get('fn_cost',3)}:{artifact.get('fp_cost',1)}) 기반 결정 — '임계값·보정' 페이지 참고"

    st.divider()
    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        mid_th = best_th * 0.6  # 중위험 경계는 최적 threshold의 60% 지점으로 설정
        if proba >= best_th:
            st.error(f"### 🚨 이탈 위험도: {proba*100:.1f}%")
        elif proba >= mid_th:
            st.warning(f"### ⚠️ 이탈 위험도: {proba*100:.1f}%")
        else:
            st.success(f"### ✅ 이탈 위험도: {proba*100:.1f}%")
        st.caption(threshold_caption)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=proba * 100, number={'suffix': "%"},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "darkred" if proba >= best_th else ("orange" if proba >= mid_th else "green")},
                   'steps': [{'range': [0, mid_th*100], 'color': "#d4f4dd"},
                             {'range': [mid_th*100, best_th*100], 'color': "#fff3cd"},
                             {'range': [best_th*100, 100], 'color': "#f8d7da"}]},
        ))
        fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with res_col2:
        st.markdown("#### 🔎 SHAP 기반 개인별 설명")
        shap_df = pd.DataFrame({"feature": feat_names, "shap": shap_values})
        shap_df["abs_shap"] = shap_df["shap"].abs()
        shap_df = shap_df.sort_values("abs_shap", ascending=False).head(8)

        shap_df["label"] = shap_df["feature"].apply(clean_feature_label)
        shap_df["direction"] = np.where(shap_df["shap"] > 0, "위험 ↑", "위험 ↓")
        shap_df = shap_df.sort_values("shap")

        fig = px.bar(shap_df, x="shap", y="label", orientation="h", color="direction",
                    color_discrete_map={"위험 ↑": "#e74c3c", "위험 ↓": "#2ecc71"},
                    labels={"shap": "이탈 위험도에 대한 기여도", "label": ""})
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("⚠️ SHAP 기여도는 상관관계 기반이며 인과관계가 아닙니다. 또한 이 모델은 합성 데이터로 학습되었습니다.")
