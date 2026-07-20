"""고객 정보를 입력해 이탈 위험도와 SHAP 기반 개인별 설명을 진단하는 페이지."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import (
    get_artifact,
    get_v2_artifact,
    get_v2_metadata,
    render_model_toggle,
    round_bar_corners,
)
from src.features import clean_feature_label
from src.predict import predict_customer
from src.predict_v2 import predict_customer_v2

artifact = get_artifact()
cat_cols = artifact["cat_cols"]
cat_options = artifact["cat_options"]
medians = artifact["medians"]

st.markdown(
    """
    <style>
        .diagnosis-head {display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1rem}
        .diagnosis-head h1 {font-size:2rem;margin:.2rem 0 .25rem}
        .diagnosis-head p {margin:0;color:#667085}
        .guide-item {padding:.8rem .9rem;border:1px solid #dce7fb;background:#f7faff;
            border-radius:10px;margin-bottom:.65rem;color:#475467;font-size:.82rem;line-height:1.45}
        .guide-item strong {color:#14213d}
        .customer-summary {padding:.75rem .9rem;background:#f7faff;border:1px solid #dce7fb;
            border-radius:10px;color:#344054;font-size:.82rem;margin:.5rem 0 .8rem}
        .result-card {background:#fff;border:1px solid #e4e9f0;border-radius:14px;padding:1.2rem;min-height:250px}
        .risk-badge {display:inline-block;padding:.38rem .7rem;border-radius:8px;font-size:.78rem;font-weight:800}
        .risk-high {color:#d94d35;border:1px solid #f0a091;background:#fff7f5}
        .risk-mid {color:#a96909;border:1px solid #f6cf82;background:#fffaf0}
        .risk-low {color:#087e72;border:1px solid #8ed8cd;background:#f2fbf9}
        .risk-number {font-size:3.1rem;line-height:1;font-weight:800;letter-spacing:-.05em;margin:.8rem 0 .25rem;color:#14213d}
        .risk-track {position:relative;height:12px;border-radius:999px;margin:2.2rem .15rem .75rem;
            background:linear-gradient(90deg,#18a999 0%,#f4a261 50%,#e76f51 100%)}
        .risk-marker {position:absolute;top:-7px;width:3px;height:26px;background:#14213d;border-radius:2px}
        .risk-dot {position:absolute;top:-4px;width:20px;height:20px;margin-left:-9px;border:3px solid white;
            background:#e76f51;border-radius:50%;box-shadow:0 1px 5px rgba(20,33,61,.25)}
        .risk-labels {display:flex;justify-content:space-between;color:#98a2b3;font-size:.69rem}
        .result-summary {padding:.75rem .9rem;border-radius:9px;background:#f7faff;color:#344054;
            font-size:.82rem;line-height:1.5;margin:.7rem 0 1rem}
        .factor-row {display:flex;justify-content:space-between;align-items:center;padding:.45rem 0;
            border-bottom:1px solid #eef1f5;font-size:.82rem;color:#475467}
        .factor-up {color:#d94d35;font-weight:750}.factor-down {color:#078779;font-weight:750}
        [data-testid="stFormSubmitButton"] button {background:#2f6fed;border-color:#2f6fed;color:#fff}
    </style>
    <div class="diagnosis-head"><div><div class="eyebrow">CUSTOMER RISK ASSESSMENT</div>
    <h1>개별 고객 진단</h1><p>고객 정보를 바탕으로 이탈 위험과 주요 영향 요인을 분석합니다.</p></div>
    <div class="status-chip"><span class="status-dot"></span>모델 정상</div></div>
    """,
    unsafe_allow_html=True,
)


def option_value(column, preferred):
    options = list(cat_options[column])
    return preferred if preferred in options else options[0]


DEFAULT_INPUTS = dict(
    age=38, gender="Female", geography="Germany", credit_score=650,
    tenure=5, balance=76000.0, num_products=1, has_cr_card=True,
    is_active=True, estimated_salary=100000.0,
)


for key, value in DEFAULT_INPUTS.items():
    if key == "gender":
        value = option_value("Gender", value)
    elif key == "geography":
        value = option_value("Geography", value)
    st.session_state.setdefault(f"diagnosis_{key}", value)

form_col, guide_col = st.columns([1.9, 1], gap="medium")
with form_col:
    with st.form("customer_form"):
        st.markdown("### 고객 정보 입력")
        st.caption("정확한 고객 정보를 입력하면 모델이 이탈 위험을 분석합니다.")

        st.markdown("**기본 정보**")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            age = st.number_input("나이", 18, 92, step=1, key="diagnosis_age")
        with b2:
            gender = st.selectbox("성별", cat_options["Gender"], key="diagnosis_gender")
        with b3:
            geography = st.selectbox("국가", cat_options["Geography"], key="diagnosis_geography")
        with b4:
            credit_score = st.number_input("신용점수", 350, 850, step=10, key="diagnosis_credit_score",
                                           help="일반 범위는 350~850이며 높을수록 신용 상태가 양호합니다.")

        st.divider()
        st.markdown("**금융 현황**")
        f1, f2 = st.columns(2)
        with f1:
            balance = st.number_input("계좌잔액", 0.0, 250000.0, step=1000.0,
                                      key="diagnosis_balance", format="%.0f")
            st.caption("현재 계좌에 보유한 잔액을 입력하세요.")
        with f2:
            estimated_salary = st.number_input("추정 연봉", 0.0, 200000.0, step=1000.0,
                                               key="diagnosis_estimated_salary", format="%.0f")
            st.caption("모델 학습 데이터 기준 연간 소득입니다.")

        st.divider()
        st.markdown("**거래 관계**")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            tenure = st.number_input("거래기간(년)", 0, 10, step=1, key="diagnosis_tenure")
        with r2:
            num_products = st.radio("보유상품", [1, 2, 3, 4], horizontal=True,
                                    key="diagnosis_num_products")
        with r3:
            has_cr_card = int(st.toggle("신용카드 보유", key="diagnosis_has_cr_card"))
        with r4:
            is_active = int(st.toggle("활동 회원", key="diagnosis_is_active"))

        summary = (
            f"{age}세 · {geography} · 신용점수 {credit_score:,} · "
            f"상품 {num_products}개 · {'활동 회원' if is_active else '비활동 회원'}"
        )
        st.markdown(f'<div class="customer-summary">{summary}</div>', unsafe_allow_html=True)
        submitted = st.form_submit_button("이탈 위험 분석하기  →", use_container_width=True)

with guide_col:
    with st.container(border=True):
        st.markdown("### 입력 가이드")
        st.markdown('<div class="guide-item"><strong>신용점수</strong><br>높을수록 신용 상태가 양호합니다. 일반적인 범위는 350~850입니다.</div>', unsafe_allow_html=True)
        st.markdown('<div class="guide-item"><strong>활동 회원</strong><br>최근 일정 기간 동안 거래 활동이 있었는지를 의미합니다.</div>', unsafe_allow_html=True)
        st.markdown('<div class="guide-item"><strong>보유상품</strong><br>예금·카드 등 현재 이용 중인 금융상품 수입니다.</div>', unsafe_allow_html=True)
        st.info("입력값은 모델 학습 데이터 범위 내에서 설정됩니다.")

    with st.expander("분석 모델 설정", expanded=False):
        selected = render_model_toggle()
        if selected == "v2":
            model_meta = get_v2_metadata()
            st.caption(f"v2 앙상블 · Threshold {model_meta['best_threshold']:.2%}")
        else:
            st.caption(f"랜덤포레스트 · Threshold {artifact.get('best_threshold', .5):.2%}")

if submitted:
    base = dict(medians)
    base.update({c: cat_options[c][0] for c in cat_cols})
    base.update({
        "CreditScore": credit_score, "Geography": geography, "Gender": gender, "Age": age,
        "Tenure": tenure, "Balance": balance, "NumOfProducts": num_products,
        "HasCrCard": has_cr_card, "IsActiveMember": is_active, "EstimatedSalary": estimated_salary,
    })
    with st.spinner("고객 위험도와 주요 영향 요인을 함께 분석하고 있습니다..."):
        if selected == "v2":
            bundle = get_v2_artifact()
            meta = get_v2_metadata()
            proba, shap_values = predict_customer_v2(base, bundle)
            feat_names = list(bundle.feature_names)
            best_th = meta["best_threshold"]
        else:
            proba, shap_values = predict_customer(base, artifact)
            feat_names = artifact["feature_names"]
            best_th = artifact.get("best_threshold", 0.5)

        shap_df = pd.DataFrame({"feature": feat_names, "shap": shap_values})
        shap_df["abs_shap"] = shap_df["shap"].abs()
        shap_df["label"] = shap_df["feature"].apply(clean_feature_label)
        st.session_state["diagnosis_result"] = {
            "proba": float(proba), "threshold": float(best_th),
            "shap_df": shap_df.sort_values("abs_shap", ascending=False).head(8),
            "summary": summary,
        }

result = st.session_state.get("diagnosis_result")
if result:
    proba = result["proba"]
    best_th = result["threshold"]
    shap_df = result["shap_df"].copy()
    mid_th = best_th * 0.6
    if proba >= best_th:
        level, badge_class = "높은 위험", "risk-high"
    elif proba >= mid_th:
        level, badge_class = "주의 필요", "risk-mid"
    else:
        level, badge_class = "낮은 위험", "risk-low"

    st.divider()
    st.markdown("## 진단 결과")
    positive = shap_df[shap_df["shap"] > 0].sort_values("shap", ascending=False)
    negative = shap_df[shap_df["shap"] < 0].sort_values("shap")
    leading = positive.iloc[0]["label"] if not positive.empty else "뚜렷한 위험 요인 없음"

    result_left, result_right = st.columns([1, 1.7], gap="medium")
    with result_left:
        marker = min(max(proba * 100, 1), 99)
        threshold_marker = min(max(best_th * 100, 1), 99)
        gap = (proba - best_th) * 100
        comparison = f"판단 기준보다 {abs(gap):.1f}%p {'높습니다' if gap >= 0 else '낮습니다'}"
        st.markdown(
            f"""<div class="result-card"><span class="risk-badge {badge_class}">{level}</span>
            <div class="risk-number">{proba:.1%}</div><div style="color:#667085;font-size:.82rem">예측 이탈 확률</div>
            <div class="risk-track"><span class="risk-marker" style="left:{threshold_marker}%"></span>
            <span class="risk-dot" style="left:{marker}%"></span></div>
            <div class="risk-labels"><span>0%</span><span>판단 기준 {best_th:.1%}</span><span>100%</span></div>
            <div class="result-summary">{comparison}.<br><strong>가장 큰 위험 요인:</strong> {leading}</div></div>""",
            unsafe_allow_html=True,
        )
    with result_right:
        st.markdown("### 주요 영향 요인")
        if not positive.empty:
            names = ", ".join(positive.head(2)["label"].astype(str))
            st.markdown(f'<div class="result-summary"><strong>{names}</strong> 항목이 이탈 위험을 높이는 주요 요인입니다.</div>', unsafe_allow_html=True)
        up_col, down_col = st.columns(2)
        with up_col:
            st.markdown("**위험을 높인 요인**")
            for _, row in positive.head(3).iterrows():
                st.markdown(f'<div class="factor-row"><span>{row["label"]}</span><span class="factor-up">+{row["shap"]:.3f}</span></div>', unsafe_allow_html=True)
        with down_col:
            st.markdown("**위험을 낮춘 요인**")
            for _, row in negative.head(3).iterrows():
                st.markdown(f'<div class="factor-row"><span>{row["label"]}</span><span class="factor-down">{row["shap"]:.3f}</span></div>', unsafe_allow_html=True)

        chart_df = shap_df.sort_values("shap")
        chart_df["direction"] = np.where(chart_df["shap"] > 0, "위험 증가", "위험 감소")
        fig = px.bar(
            chart_df, x="shap", y="label", orientation="h", color="direction",
            color_discrete_map={"위험 증가": "#E76F51", "위험 감소": "#18A999"},
            labels={"shap": "이탈 위험 기여도", "label": ""},
        )
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
        round_bar_corners(fig)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("SHAP 기여도는 상관관계 기반 설명이며 인과관계를 의미하지 않습니다.")
