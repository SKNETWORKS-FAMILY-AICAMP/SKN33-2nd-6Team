"""
Kaggle Playground S4E1 은행 고객 이탈 위험도 예측 대시보드 — 엔트리 포인트
- 사이드바 네비게이션(아이콘·섹션 그룹)과 랜딩 화면을 정의한다.
- 실제 화면 콘텐츠는 pages/ 아래 각 페이지 스크립트에 있다.
"""
import streamlit as st

from common import get_artifact, get_raw_data, get_v2_metadata, render_model_toggle

st.set_page_config(page_title="은행 이탈 예측 (Playground S4E1)", page_icon="🏦", layout="wide")

st.markdown(
    """
    <style>
        .block-container { padding-top: 2.6rem; max-width: 1200px; }
        [data-testid="stMetric"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,0.18);
            border-radius: 12px;
            padding: 0.9rem 1.1rem 0.7rem;
        }
        [data-testid="stMetricLabel"] { font-size: 0.82rem; opacity: 0.7; }
        .nav-card {
            border: 1px solid rgba(128,128,128,0.18);
            border-radius: 14px;
            padding: 1.05rem 1.25rem;
            height: 100%;
            transition: border-color 0.15s ease;
        }
        .nav-card:hover { border-color: rgba(128,128,128,0.5); }
        .nav-card .nav-card-title { font-weight: 700; font-size: 1.02rem; margin-bottom: 0.35rem; }
        .nav-card .nav-card-desc { font-size: 0.87rem; opacity: 0.75; line-height: 1.45; }
        a.nav-card-link { text-decoration: none; color: inherit; display: block; height: 100%; }
        a.nav-card-link:hover { text-decoration: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def landing():
    raw_df = get_raw_data()

    st.title("🏦 은행 고객 이탈 위험도 예측")
    st.caption("Kaggle Playground S4E1 · 원본 Churn_Modelling(10,000행)을 딥러닝 생성모델로 증폭한 데이터(165,034행)")

    selected = render_model_toggle()
    st.caption(
        "여기서 고른 모델이 **개별진단·현황** 페이지의 실시간 예측·SHAP 설명에 그대로 쓰입니다. "
        "언제든 이 페이지나 각 화면 상단에서 다시 바꿀 수 있습니다."
    )

    if selected == "v2":
        meta = get_v2_metadata()
        st.markdown(
            f"**최종 모델** {meta['model_name']} (데이터 누수 방지 재검증, ROC-AUC 1순위 선정) &nbsp;·&nbsp; "
            f"**판단 정책** `{meta['policy']}`"
        )
    else:
        artifact = get_artifact()
        st.markdown(
            f"**최종 모델** {artifact.get('best_model_name','-')} (Validation F1 기준) &nbsp;·&nbsp; "
            f"**분할** Train(60%) / Validation(20%) / Test(20%)"
        )

    st.warning(
        "⚠️ **데이터 성격**: 실제 관측이 아니라 원본 은행 이탈 데이터를 학습한 생성모델(딥러닝)이 만들어낸 합성 데이터입니다. "
        "Feature 분포는 원본과 비슷하지만 완전히 동일하지는 않습니다."
    )

    total = len(raw_df)
    exited = (raw_df["Exited"] == 1).sum()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("전체 고객 수", f"{total:,}명")
    m2.metric("전체 이탈률", f"{exited/total*100:.1f}%")
    if selected == "v2":
        meta = get_v2_metadata()
        m3.metric("판단 threshold", f"{meta['best_threshold']:.4f}")
        m4.metric("Brier Score", f"{meta['brier_score']:.4f}")
    else:
        artifact = get_artifact()
        m3.metric("판단 threshold", f"{artifact.get('best_threshold', 0.5)}")
        m4.metric("Brier Score(보정후)", f"{artifact.get('brier_score', 0):.4f}")

    st.divider()
    st.markdown("#### 바로가기")

    cards = [
        ("🔍", "개별진단", "고객 정보를 입력해 이탈 위험도와 SHAP 기반 설명을 확인합니다. (위에서 고른 모델 사용)"),
        ("📊", "현황", "전체 고객의 이탈 현황과 전역 변수 중요도를 봅니다. (위에서 고른 모델 사용)"),
        ("⚖️", "모델비교", "7개 후보 모델을 어떻게 비교했는지 봅니다 (1단계)."),
        ("🔧", "파라미터비교", "튜닝·앙상블 가중치를 어떻게 정했는지 봅니다 (2단계)."),
        ("🎯", "임계값보정", "확률보정 방식과 threshold 결정 근거를 봅니다 (3단계)."),
        ("🧩", "세그먼트", "국가·성별·연령대·상품수별 성능 편차를 분해합니다."),
    ]
    cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(cards):
        with cols[i % 3]:
            # 카드 제목이 곧 페이지 URL 경로(st.Page의 title 기반 슬러그)와 일치한다.
            st.markdown(
                f'<a class="nav-card-link" href="{title}" target="_self">'
                f'<div class="nav-card"><div class="nav-card-title">{icon} {title}</div>'
                f'<div class="nav-card-desc">{desc}</div></div></a>',
                unsafe_allow_html=True,
            )
            st.write("")


pages = {
    "메인": [st.Page(landing, title="홈", icon="🏠", default=True)],
    "탐색": [
        st.Page("pages/1_개별진단.py", title="개별진단", icon="🔍"),
        st.Page("pages/2_현황.py", title="현황", icon="📊"),
    ],
    "모델 성능": [
        st.Page("pages/3_모델비교.py", title="모델비교", icon="⚖️"),
        st.Page("pages/4_파라미터비교.py", title="파라미터비교", icon="🔧"),
        st.Page("pages/5_임계값보정.py", title="임계값보정", icon="🎯"),
    ],
    "품질 점검": [
        st.Page("pages/6_세그먼트.py", title="세그먼트", icon="🧩"),
    ],
}

pg = st.navigation(pages)
pg.run()
