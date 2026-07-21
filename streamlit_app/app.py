"""Bank churn decision-support service powered by the fixed v2 ensemble."""

import streamlit as st

from common import (
    MODEL_NAME,
    POLICY_NAME,
    format_probability,
    get_raw_data,
    get_test_customers,
    get_test_metrics,
    get_v2_metadata,
    inject_app_css,
)


st.set_page_config(
    page_title="은행 고객 이탈 조기경보",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_app_css()


def landing() -> None:
    metadata = get_v2_metadata()
    metrics = get_test_metrics()
    raw = get_raw_data()
    diagnosis_customers = get_test_customers()

    st.markdown(
        """
        <section class="hero">
          <div class="hero-kicker">CUSTOMER RETENTION DECISION SUPPORT</div>
          <h1>은행 고객의 이탈 현황부터 관리 대상과 대응 방향까지 한 번에 확인합니다</h1>
          <p>고객 유형별 이탈 현황, 고객별 예측확률, SHAP 근거와 상담 우선순위를 제공하는 은행 고객 이탈 확인 솔루션입니다.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 서비스 안내")
    st.write(
        "전체 고객에게 같은 방식으로 연락하면 비용이 커지고, 실제 이탈 고객을 놓치기 쉽습니다. "
        "이 서비스는 **어느 고객 유형에서 이탈이 많이 발생하는지**, **고객별 위험 근거가 무엇인지**, "
        "**누구부터 어떤 방식으로 관리할지**를 한 흐름으로 확인할 수 있게 돕습니다."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="soft-card"><div class="step">STEP 1</div><div class="title">세그먼트 전략</div><div class="body">연령대·지역·상품 수·성별·활동 여부에 따른 실제 이탈, 모델 탐지와 누락을 비교합니다.</div></div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/6_세그먼트.py", label="세그먼트 전략 보기 →", width="stretch")
    with c2:
        st.markdown(
            '<div class="soft-card"><div class="step">STEP 2</div><div class="title">고객 이탈 진단</div><div class="body">집단·기존 개인·신규 고객을 구분해 앙상블 SHAP 진단과 권장 액션을 확인합니다.</div></div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/1_개별진단.py", label="고객 이탈 진단하기 →", width="stretch")
    with c3:
        st.markdown(
            '<div class="soft-card"><div class="step">STEP 3</div><div class="title">고위험군 관리 대상</div><div class="body">운영 기준을 넘은 고위험 고객을 우선순위 순으로 확인하고 실제 상담 대상으로 연결합니다.</div></div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/2_현황.py", label="고위험군 목록 보기 →", width="stretch")

    st.divider()
    st.markdown("#### 진단·검증 고객 요약")
    st.caption(
        "모델 학습에 사용하지 않은 sealed Test 고객이며, 세그먼트·고객 진단·고위험군 화면이 모두 같은 고객을 사용합니다."
    )
    total_customers = len(diagnosis_customers)
    churn_customers = int(diagnosis_customers["Exited"].sum())
    summary1, summary2, summary3 = st.columns(3)
    summary1.metric("진단·검증 고객 수", f"{total_customers:,}명")
    summary2.metric("실제 이탈자 수", f"{churn_customers:,}명")
    summary3.metric(
        "실제 이탈률",
        format_probability(churn_customers / total_customers),
    )

    st.divider()
    st.markdown("#### 고정된 최종 모델")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test ROC-AUC", f"{metrics['ROC-AUC']:.4f}", help="전체 고객의 이탈 위험 순위를 구분하는 능력")
    m2.metric("Test PR-AUC", f"{metrics['PR-AUC']:.4f}", help="이탈 고객 탐지에 초점을 둔 순위 성능")
    m3.metric("Test Brier Score", f"{metrics['Brier']:.4f}", help="예측확률과 실제 결과 사이의 오차. 낮을수록 좋습니다.")

    st.markdown(
        f"""
        <div class="policy-box">
          <b>{MODEL_NAME}</b><br>
          운영 기준은 <b>{POLICY_NAME}</b>이며, 예측확률이 <b>{format_probability(metadata['best_threshold'])}</b> 이상이면 우선 관리 대상으로 분류합니다.
          이 기준은 이탈 고객을 놓치는 비용이 불필요한 연락보다 크다는 가정에 기반합니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("데이터와 서비스 사용 범위"):
        st.markdown(
            f"""
            - 전체 원본은 Kaggle Playground 은행 이탈 합성 데이터 **{len(raw):,}행**입니다.
            - 이 중 모델 학습에 사용하지 않은 sealed Test **{len(diagnosis_customers):,}명**을 현재 서비스의 진단·검증 대상으로 사용합니다.
            - 전체 원본에는 모델이 이미 학습한 고객이 포함되므로 165,034명 전체의 예측 결과를 공정한 성능 평가로 사용하지 않습니다.
            - 최종 모델은 `CustomerId`, `Surname`, `id`를 제외한 10개 고객 특성을 사용합니다.
            - 현재 고객 목록은 서비스 흐름을 보여주는 데모입니다. 실제 운영 전에는 최신 고객 데이터와 캠페인 비용을 연결해야 합니다.
            - 예측과 SHAP은 의사결정을 돕는 연관성 정보이며 인과효과나 자동 의사결정의 근거가 아닙니다.
            """
        )


pages = {
    "시작": [st.Page(landing, title="서비스 안내", icon="🏠", default=True)],
    "고객 관리 흐름": [
        st.Page("pages/6_세그먼트.py", title="세그먼트 전략", icon="🎯"),
        st.Page("pages/1_개별진단.py", title="고객 이탈 진단", icon="🔎"),
        st.Page("pages/2_현황.py", title="고위험군 관리 대상", icon="📋"),
    ],
    "모델 신뢰와 설명": [
        st.Page("pages/4_파라미터비교.py", title="모델 설명", icon="🧭"),
        st.Page("pages/5_임계값보정.py", title="성능과 운영 기준", icon="📈"),
    ],
    "분석 근거": [
        st.Page("pages/3_모델비교.py", title="분석 과정", icon="🧪"),
    ],
}

st.navigation(pages).run()
