"""Step 3 — turn the selected target strategy into an outreach list."""

import streamlit as st

from common import (
    format_probability,
    get_scored_customers,
    get_v2_artifact,
    get_v2_metadata,
    page_header,
    render_workflow,
)


page_header(
    "CUSTOMER WORKFLOW · STEP 3",
    "고위험군에서 실제 관리 대상을 확인합니다",
    "타겟층 분석과 고객 진단 결과를 바탕으로 v2 예측확률이 높은 고객부터 상담 실행 대상으로 연결합니다.",
)
render_workflow(3)

with st.spinner("전체 고객의 v2 이탈확률을 계산하고 있습니다. 첫 실행에만 잠시 걸립니다."):
    scored = get_scored_customers()

threshold = float(get_v2_metadata()["best_threshold"])
targets = scored[scored["management_target"]]

k1, k2, k3 = st.columns(3)
k1.metric("우선 관리 대상", f"{len(targets):,}명")
k2.metric("전체 고객 중 비율", format_probability(len(targets) / len(scored)))
k3.metric("운영 기준", format_probability(threshold), help="FN:FP 비용을 3:1로 둔 threshold")

st.markdown(
    "현재 목록은 **예측확률이 높은 순서**입니다. ‘권장 시작 액션’은 모델이 증명한 인과효과가 아니라, "
    "상위 SHAP 피처와 고객 상태를 상담 업무로 번역한 확인 항목입니다."
)

with st.expander("목록 필터", expanded=False):
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        target_only = st.toggle("우선 관리 대상만", value=True)
    with f2:
        geography = st.multiselect(
            "지역", sorted(scored["Geography"].dropna().unique())
        )
    with f3:
        activity = st.selectbox("활성 상태", ["전체", "비활성", "활성"])
    with f4:
        age_range = st.slider(
            "연령", int(scored["Age"].min()), int(scored["Age"].max()), (18, 92)
        )

filtered = scored.copy()
if target_only:
    filtered = filtered[filtered["management_target"]]
if geography:
    filtered = filtered[filtered["Geography"].isin(geography)]
if activity != "전체":
    filtered = filtered[filtered["activity_label"].eq(activity)]
filtered = filtered[filtered["Age"].between(age_range[0], age_range[1])]
filtered = filtered.sort_values("predicted_probability", ascending=False)

st.markdown(f"#### 관리 목록 · {len(filtered):,}명")
row_count = st.select_slider("표시 인원", options=[20, 30, 50, 100], value=30)
display = filtered.head(row_count).copy()
display = display[
    [
        "id",
        "Geography",
        "Age",
        "NumOfProducts",
        "activity_label",
        "predicted_probability",
        "risk_percentile",
        "priority_action",
    ]
].rename(
    columns={
        "id": "고객 ID",
        "Geography": "지역",
        "Age": "연령",
        "NumOfProducts": "상품 수",
        "activity_label": "활성 상태",
        "predicted_probability": "이탈확률",
        "risk_percentile": "위험 백분위",
        "priority_action": "권장 시작 액션",
    }
)
display["이탈확률"] = display["이탈확률"] * 100

st.dataframe(
    display,
    width="stretch",
    hide_index=True,
    column_config={
        "이탈확률": st.column_config.ProgressColumn(
            "이탈확률", min_value=0.0, max_value=100.0, format="%.1f%%"
        ),
        "위험 백분위": st.column_config.NumberColumn(format="%.1f%%"),
    },
)

if display.empty:
    st.info("현재 필터에 해당하는 고객이 없습니다.")
else:
    st.markdown("#### 한 명을 선택해 원인을 확인하세요")
    options = display["고객 ID"].astype(int).tolist()
    selected_id = st.selectbox(
        "상세 진단 고객",
        options,
        format_func=lambda customer_id: (
            f"고객 {customer_id} · "
            f"예측 이탈확률 {format_probability(float(scored.loc[scored['id'].eq(customer_id), 'predicted_probability'].iloc[0]))}"
        ),
    )
    if st.button("선택 고객 상세 진단", type="primary", width="stretch"):
        selected_id = int(selected_id)
        selected_row = scored.loc[scored["id"].eq(selected_id)].iloc[0]
        feature_names = list(get_v2_artifact().feature_names)
        customer = {feature: selected_row[feature] for feature in feature_names}
        st.session_state["diagnosis_customer_id"] = selected_id
        st.session_state["diagnosis_customer_id_widget"] = selected_id
        st.session_state["diagnosis_selection_mode"] = "개인"
        st.session_state["diagnosis_request"] = {
            "mode": "existing",
            "customer_id": selected_id,
            "customer": customer,
        }
        st.switch_page("pages/1_개별진단.py")

with st.expander("목록 활용 시 주의사항"):
    st.markdown(
        "- 고객 ID는 화면 연결을 위한 식별자이며 모델 입력에는 사용하지 않습니다.\n"
        "- 이 데모 목록은 학습용 합성 데이터입니다. 실제 캠페인 성과로 해석하지 않습니다.\n"
        "- 성별·연령·지역은 불이익 제공 기준이 아니라 설명과 공정성 모니터링에만 사용해야 합니다."
    )
