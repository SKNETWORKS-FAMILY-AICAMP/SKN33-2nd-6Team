"""Bank churn decision-support service powered by the fixed v2 ensemble."""

import streamlit as st

from common import (
    MODEL_NAME,
    POLICY_NAME,
    format_probability,
    get_raw_data,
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

    st.markdown(
        """
        <section class="hero">
          <div class="hero-kicker">CUSTOMER RETENTION DECISION SUPPORT</div>
          <h1>이탈 가능성을 먼저 발견하고, 다음 행동까지 연결합니다</h1>
          <p>고객별 이탈확률을 계산하는 데서 끝나지 않고, 관리 대상을 선별하고 원인을 설명한 뒤 상담·재활성화·상품 점검으로 이어지는 의사결정을 지원합니다.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 우리가 해결하려는 문제")
    st.write(
        "전체 고객에게 같은 방식으로 연락하면 비용이 커지고, 실제 이탈 고객을 놓치기 쉽습니다. "
        "이 서비스는 **누구를 먼저 관리할지**, **왜 위험한지**, **어떤 확인부터 시작할지**를 한 흐름으로 제공합니다."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="soft-card"><div class="step">STEP 1</div><div class="title">관리 대상 선별</div><div class="body">고객을 이탈확률 순으로 정렬하고 현재 운영 기준을 넘은 고객을 찾습니다.</div></div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/2_현황.py", label="관리 대상 보기 →", width="stretch")
    with c2:
        st.markdown(
            '<div class="soft-card"><div class="step">STEP 2</div><div class="title">개별 원인 진단</div><div class="body">최종 3모델 앙상블 SHAP으로 고객별 위험 증가·감소 요인을 설명합니다.</div></div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/1_개별진단.py", label="고객 진단하기 →", width="stretch")
    with c3:
        st.markdown(
            '<div class="soft-card"><div class="step">STEP 3</div><div class="title">실행 전략 결정</div><div class="body">세그먼트 차이와 개별 근거를 바탕으로 상담·재활성화·상품 점검을 제안합니다.</div></div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/6_세그먼트.py", label="세그먼트 전략 보기 →", width="stretch")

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
            - 분석 데이터는 Kaggle Playground 은행 이탈 합성 데이터 **{len(raw):,}행**입니다.
            - 최종 모델은 `CustomerId`, `Surname`, `id`를 제외한 10개 고객 특성을 사용합니다.
            - 현재 고객 목록은 서비스 흐름을 보여주는 데모입니다. 실제 운영 전에는 최신 고객 데이터와 캠페인 비용을 연결해야 합니다.
            - 예측과 SHAP은 의사결정을 돕는 연관성 정보이며 인과효과나 자동 의사결정의 근거가 아닙니다.
            """
        )


pages = {
    "시작": [st.Page(landing, title="서비스 안내", icon="🏠", default=True)],
    "고객 관리 흐름": [
        st.Page("pages/2_현황.py", title="관리 대상 선별", icon="📋"),
        st.Page("pages/1_개별진단.py", title="개별 고객 진단", icon="🔎"),
        st.Page("pages/6_세그먼트.py", title="세그먼트 전략", icon="🎯"),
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
