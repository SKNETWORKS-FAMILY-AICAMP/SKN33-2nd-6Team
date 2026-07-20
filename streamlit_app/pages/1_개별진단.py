"""Step 2 — explain one customer's v2 probability and suggest actions."""

import pandas as pd
import plotly.express as px
import streamlit as st

from common import (
    build_action_plan,
    explain_customer,
    feature_label,
    format_probability,
    get_raw_data,
    get_v2_artifact,
    get_v2_metadata,
    page_header,
    render_action_cards,
    render_workflow,
)


page_header(
    "CUSTOMER WORKFLOW · STEP 2",
    "한 고객의 위험 원인과 다음 행동을 확인합니다",
    "최종 v2 앙상블 확률을 직접 분해한 permutation SHAP으로 왜 관리가 필요한지 설명합니다.",
)
render_workflow(2)

raw = get_raw_data()
bundle = get_v2_artifact()
metadata = get_v2_metadata()
threshold = float(metadata["best_threshold"])
features = list(bundle.feature_names)

mode = st.radio(
    "입력 방식",
    ["고객 목록에서 불러오기", "새 고객 직접 입력"],
    horizontal=True,
)

selected_customer_id = int(
    st.session_state.get("diagnosis_customer_id", int(raw["id"].iloc[0]))
)
if mode == "고객 목록에서 불러오기":
    if "diagnosis_customer_id_widget" not in st.session_state:
        st.session_state["diagnosis_customer_id_widget"] = selected_customer_id
    selected_customer_id = int(
        st.number_input(
            "고객 ID",
            min_value=int(raw["id"].min()),
            max_value=int(raw["id"].max()),
            step=1,
            key="diagnosis_customer_id_widget",
        )
    )
    match = raw[raw["id"].eq(selected_customer_id)]
    if match.empty:
        st.error("해당 고객 ID를 찾을 수 없습니다.")
        st.stop()
    defaults = match.iloc[0].to_dict()
    st.caption("관리 목록에서 선택한 고객 정보를 불러왔습니다. 필요하면 값을 수정한 뒤 다시 진단할 수 있습니다.")
else:
    defaults = {feature: raw[feature].median() for feature in features if feature not in ["Geography", "Gender"]}
    defaults.update(
        {
            "Geography": raw["Geography"].mode().iloc[0],
            "Gender": raw["Gender"].mode().iloc[0],
        }
    )

geography_options = sorted(raw["Geography"].dropna().unique().tolist())
gender_options = sorted(raw["Gender"].dropna().unique().tolist())

with st.form("v2_customer_diagnosis"):
    left, right = st.columns(2)
    with left:
        st.markdown("**고객 기본 정보**")
        age = st.slider("연령", 18, 92, int(defaults["Age"]))
        gender = st.selectbox(
            "성별", gender_options, index=gender_options.index(str(defaults["Gender"]))
        )
        geography = st.selectbox(
            "지역",
            geography_options,
            index=geography_options.index(str(defaults["Geography"])),
        )
        credit_score = st.slider(
            "신용점수", 350, 850, int(defaults["CreditScore"])
        )
        tenure = st.slider("거래기간(년)", 0, 10, int(defaults["Tenure"]))
    with right:
        st.markdown("**이용 및 재무 정보**")
        balance = st.number_input(
            "계좌잔액", 0.0, 250_000.0, float(defaults["Balance"]), step=1_000.0
        )
        num_products = st.slider(
            "이용상품 수", 1, 4, int(defaults["NumOfProducts"])
        )
        has_card = st.selectbox(
            "신용카드 보유",
            [1, 0],
            index=0 if int(defaults["HasCrCard"]) == 1 else 1,
            format_func=lambda value: "보유" if value == 1 else "미보유",
        )
        is_active = st.selectbox(
            "활성회원 여부",
            [1, 0],
            index=0 if int(defaults["IsActiveMember"]) == 1 else 1,
            format_func=lambda value: "활성" if value == 1 else "비활성",
        )
        salary = st.number_input(
            "추정연봉",
            0.0,
            250_000.0,
            float(defaults["EstimatedSalary"]),
            step=1_000.0,
        )

    submitted = st.form_submit_button(
        "v2 모델로 진단하기", type="primary", width="stretch"
    )

if submitted:
    customer = {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": salary,
    }
    request_mode = "existing" if mode == "고객 목록에서 불러오기" else "manual"
    request_customer_id = selected_customer_id if request_mode == "existing" else None
    st.session_state["diagnosis_request"] = {
        "mode": request_mode,
        "customer_id": request_customer_id,
        "customer": customer,
    }
    if request_customer_id is not None:
        st.session_state["diagnosis_customer_id"] = request_customer_id

request = st.session_state.get("diagnosis_request")
expected_mode = "existing" if mode == "고객 목록에서 불러오기" else "manual"
request_matches_screen = (
    request is not None
    and request.get("mode") == expected_mode
    and (
        expected_mode == "manual"
        or int(request.get("customer_id", -1)) == selected_customer_id
    )
)
if not request_matches_screen:
    st.info("고객 정보를 확인한 뒤 ‘v2 모델로 진단하기’를 눌러주세요.")
    st.stop()

customer = request["customer"]
diagnosed_customer_id = request.get("customer_id")
items = tuple((feature, customer[feature]) for feature in features)
with st.spinner("최종 앙상블 확률과 고객별 SHAP을 계산하고 있습니다."):
    explanation = explain_customer(items)

probability = float(explanation["prediction"])
base_value = float(explanation["base_value"])
shap_frame = explanation["shap"].copy()
shap_frame["label"] = shap_frame["feature"].map(feature_label)

st.divider()
if diagnosed_customer_id is None:
    st.markdown("#### 진단 결과 · 직접 입력 고객")
else:
    st.markdown(f"#### 진단 결과 · 고객 ID {int(diagnosed_customer_id)}")
st.caption("아래 확률과 SHAP은 위에 표시된 고객의 현재 입력값을 기준으로 계산했습니다.")
status_col, explanation_col = st.columns([0.85, 1.45])
with status_col:
    if probability >= threshold:
        st.error("우선 관리 대상")
    else:
        st.success("우선 관리 대상 아님")
    st.metric("예측 이탈확률", format_probability(probability))
    st.progress(
        min(max(probability, 0.0), 1.0),
        text=f"운영 기준 {format_probability(threshold)}",
    )
    delta = probability - threshold
    st.write(
        f"운영 기준보다 **{abs(delta) * 100:.1f}%p {'높습니다' if delta >= 0 else '낮습니다'}**."
    )
    st.caption(
        f"SHAP 기준확률 {format_probability(base_value)} · 재구성 오차 {explanation['additivity_error']:.2e}"
    )

with explanation_col:
    st.markdown("#### 이 고객의 주요 위험 요인")
    top = shap_frame.head(7).sort_values("shap_value")
    top["기여도(%p)"] = top["shap_value"] * 100
    top["방향"] = top["shap_value"].map(
        lambda value: "위험 증가" if value > 0 else "위험 감소"
    )
    figure = px.bar(
        top,
        x="기여도(%p)",
        y="label",
        orientation="h",
        color="방향",
        color_discrete_map={"위험 증가": "#d95d52", "위험 감소": "#2f8f78"},
        labels={"label": "", "기여도(%p)": "최종 이탈확률 기여(%p)"},
    )
    figure.update_layout(height=360, margin=dict(l=0, r=10, t=5, b=5))
    st.plotly_chart(figure, width="stretch")

st.markdown(
    "#### 분석 근거에 따른 권장 액션"
    if probability >= threshold
    else "#### 위험 상승 시 확인할 항목"
)
st.caption(
    "위험 증가 방향의 개별 SHAP 상위 3개를 고객 입력값과 연결해 상담 가설과 액션으로 번역했습니다. "
    "SHAP 기여도는 예측 근거이며 실제 이탈 원인이나 개입 효과를 증명하지 않습니다."
)
actions = build_action_plan(
    customer=customer,
    probability=probability,
    threshold=threshold,
    shap_frame=shap_frame,
)
render_action_cards(actions)

st.warning(
    "SHAP은 예측 근거의 방향과 크기를 설명하지만 인과효과를 증명하지 않습니다. "
    "권장 액션은 고객에게 불이익을 주는 자동 결정이 아니라 상담 시 확인할 출발점입니다."
)
