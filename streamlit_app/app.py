"""
Kaggle Playground S4E1 은행 고객 이탈 위험도 예측 대시보드 — 엔트리 포인트
- 사이드바 네비게이션(아이콘·섹션 그룹)과 랜딩 화면을 정의한다.
- 실제 화면 콘텐츠는 pages/ 아래 각 페이지 스크립트에 있다.
"""
import streamlit as st

from common import get_artifact, get_raw_data, get_v2_metadata, render_model_toggle

st.set_page_config(
    page_title="ChurnGuard | 은행 고객 이탈 분석",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        :root {
            --navy: #14213d; --navy-deep: #091a34; --blue: #2f6fed;
            --teal: #18a999; --amber: #f59e0b; --coral: #e76f51;
            --ink: #14213d; --muted: #667085; --line: #e4e9f0; --surface: #ffffff;
        }
        html, body, [class*="css"] { font-family: "Pretendard", "Noto Sans KR", sans-serif; }
        .stApp { background: #f5f7fa; color: var(--ink); }
        .block-container { padding: 2rem 2.25rem 3.5rem; max-width: 1440px; }
        h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.035em; }
        h1 { font-size: 2rem !important; font-weight: 800 !important; }
        h2, h3 { font-weight: 750 !important; }
        p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }

        [data-testid="stSidebar"] { background: linear-gradient(180deg, #0b2345 0%, #091a34 100%); }
        [data-testid="stSidebar"] * { color: #dce7f7; }
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] { padding-top: 1.1rem; }
        [data-testid="stSidebar"] [data-testid="stSidebarNav"]::before {
            content: "◈  ChurnGuard\\A고객 이탈 분석"; white-space: pre;
            display: block; padding: .3rem 1.4rem 1.35rem; margin-bottom: .65rem;
            border-bottom: 1px solid rgba(255,255,255,.12); color: white;
            font-size: 1.22rem; line-height: 1.65; font-weight: 800;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarNav"]::after {
            content: "●  모델 정상"; display: block; margin: 1.2rem 1.4rem;
            padding: .7rem .85rem; border: 1px solid rgba(109,221,190,.25);
            background: rgba(24,169,153,.12); border-radius: 10px; color: #91e3cc;
            font-size: .78rem; font-weight: 650;
        }
        [data-testid="stSidebarNavLink"] { border-radius: 9px; margin: 2px .7rem; }
        [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: #2f6fed; box-shadow: 0 5px 18px rgba(47,111,237,.28);
        }

        [data-testid="stMetric"] {
            background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
            padding: 1rem 1.1rem .85rem; min-height: 120px;
            box-shadow: 0 4px 16px rgba(20,33,61,.035);
        }
        [data-testid="stMetricLabel"] { font-size: .8rem; color: var(--muted); }
        [data-testid="stMetricValue"] { color: var(--ink); font-weight: 760; letter-spacing: -.035em; }
        [data-testid="stMetricDelta"] { font-size: .74rem; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface); border-color: var(--line) !important; border-radius: 14px;
        }
        [data-testid="stForm"] { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 1.25rem; }
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
            background: #fff; border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
        }
        .stButton > button, [data-testid="stFormSubmitButton"] button {
            border-radius: 9px; min-height: 2.75rem; font-weight: 700;
        }
        .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button {
            background: var(--blue); border-color: var(--blue); color: white;
        }
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius: 9px; }
        hr { border-color: var(--line) !important; }

        .eyebrow { color: var(--blue); font-size: .76rem; font-weight: 800; letter-spacing: .08em; }
        .hero { display:flex; justify-content:space-between; align-items:flex-start; gap:2rem; margin:.2rem 0 1.15rem; }
        .hero h1 { margin:.25rem 0 .35rem; }
        .hero p { margin:0; font-size:.95rem; }
        .status-chip { display:inline-flex; align-items:center; gap:.45rem; padding:.55rem .8rem; background:#fff;
            border:1px solid var(--line); border-radius:10px; color:#344054; font-size:.8rem; font-weight:700; white-space:nowrap; }
        .status-dot { width:8px; height:8px; background:var(--teal); border-radius:50%; box-shadow:0 0 0 4px rgba(24,169,153,.12); }
        .section-title { font-size:1.05rem; font-weight:800; color:var(--ink); margin:.3rem 0 .8rem; }
        .panel { background:#fff; border:1px solid var(--line); border-radius:14px; padding:1.15rem 1.25rem; min-height:204px; }
        .panel-title { font-size:1rem; font-weight:800; color:var(--ink); margin-bottom:.25rem; }
        .panel-sub { font-size:.76rem; color:var(--muted); }
        .risk-bar { display:flex; overflow:hidden; height:40px; border-radius:8px; margin:1.35rem 0 1rem; color:#fff; font-weight:800; font-size:.78rem; }
        .risk-bar span { display:flex; align-items:center; justify-content:center; }
        .model-name { font-weight:800; color:var(--ink); font-size:1.05rem; margin:.75rem 0 1rem; }
        .mini-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:.55rem; }
        .mini-stat { background:#f8fafc; border:1px solid var(--line); border-radius:9px; padding:.7rem; }
        .mini-stat small { display:block; color:var(--muted); font-size:.69rem; margin-bottom:.2rem; }
        .mini-stat strong { color:var(--ink); font-size:.98rem; }
        .notice { border:1px solid #f6cf82; background:#fffaf0; color:#855713; border-radius:10px; padding:.75rem 1rem; font-size:.81rem; margin:.9rem 0 1.35rem; }
        .nav-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem; min-height:125px;
            transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease; }
        .nav-card:hover { transform:translateY(-2px); border-color:#afc5f8; box-shadow:0 10px 25px rgba(47,111,237,.08); }
        .nav-card-icon { width:36px; height:36px; display:flex; align-items:center; justify-content:center; border-radius:10px;
            background:#eef4ff; color:var(--blue); font-size:1rem; margin-bottom:.75rem; }
        .nav-card-title { font-weight:800; color:var(--ink); font-size:.95rem; margin-bottom:.3rem; }
        .nav-card-desc { color:var(--muted); font-size:.78rem; line-height:1.5; }
        a.nav-card-link, a.nav-card-link:hover { text-decoration:none; color:inherit; display:block; }
        @media (max-width: 900px) {
            .block-container { padding:1.4rem 1rem 2.5rem; }
            .hero { flex-direction:column; gap:.7rem; }
            .mini-grid { grid-template-columns:1fr; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def landing():
    raw_df = get_raw_data()

    st.markdown(
        """<div class="hero"><div><div class="eyebrow">CUSTOMER RETENTION ANALYTICS</div>
        <h1>은행 고객 이탈 위험도 예측</h1>
        <p>고객 이탈 가능성을 조기에 발견하고 데이터 기반으로 대응하세요.</p></div>
        <div class="status-chip"><span class="status-dot"></span>모델 정상 · 분석 준비 완료</div></div>""",
        unsafe_allow_html=True,
    )

    with st.expander("분석 모델 선택", expanded=False):
        selected = render_model_toggle()
        st.caption("선택한 모델은 개별진단과 현황 페이지의 실시간 예측·SHAP 설명에 동일하게 적용됩니다.")

    if selected == "v2":
        meta = get_v2_metadata()
        model_name = meta["model_name"]
        threshold = meta["best_threshold"]
        brier = meta["brier_score"]
        policy = meta["policy"]
    else:
        artifact = get_artifact()
        model_name = artifact.get("best_model_name", "RandomForest")
        threshold = artifact.get("best_threshold", 0.5)
        brier = artifact.get("brier_score", 0)
        policy = "Validation F1 기준"

    total = len(raw_df)
    exited = (raw_df["Exited"] == 1).sum()
    rate = exited / total * 100
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("분석 고객", f"{total:,}명", "전체 데이터")
    m2.metric("관측 이탈률", f"{rate:.1f}%", f"{exited:,}명")
    m3.metric("판단 임계값", f"{threshold:.4f}", "비용 정책 기준")
    m4.metric("Brier Score", f"{brier:.4f}", "낮을수록 우수")

    left, right = st.columns([1.15, 1], gap="medium")
    retained = 100 - rate
    with left:
        st.markdown(
            f"""<div class="panel"><div class="panel-title">고객 이탈 현황</div>
            <div class="panel-sub">전체 분석 데이터의 관측 결과</div>
            <div class="risk-bar"><span style="width:{retained:.1f}%;background:#18a999">유지 {retained:.1f}%</span>
            <span style="width:{rate:.1f}%;background:#e76f51">이탈 {rate:.1f}%</span></div>
            <div class="panel-sub">유지 고객 {total-exited:,}명 &nbsp;·&nbsp; 이탈 고객 {exited:,}명</div></div>""",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""<div class="panel"><div class="panel-title">모델 운영 정보</div>
            <div class="panel-sub">현재 선택된 분석 모델</div><div class="model-name">{model_name}</div>
            <div class="mini-grid"><div class="mini-stat"><small>Threshold</small><strong>{threshold:.4f}</strong></div>
            <div class="mini-stat"><small>Brier Score</small><strong>{brier:.4f}</strong></div>
            <div class="mini-stat"><small>판단 정책</small><strong>{policy}</strong></div></div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="notice">⚠ &nbsp;합성 데이터 기반 분석 결과입니다. 실제 운영 적용 전 별도의 데이터 검증이 필요합니다.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">빠른 분석</div>', unsafe_allow_html=True)

    cards = [
        ("01", "개별진단", "고객별 이탈 위험도와 주요 영향 요인을 확인합니다."),
        ("02", "현황", "전체 고객의 이탈 현황과 변수 중요도를 탐색합니다."),
        ("03", "모델비교", "7개 후보 모델의 핵심 성능을 비교합니다."),
        ("04", "파라미터비교", "튜닝 결과와 앙상블 가중치를 검토합니다."),
        ("05", "임계값보정", "확률 보정과 판단 임계값의 근거를 확인합니다."),
        ("06", "세그먼트", "고객군별 모델 성능 편차와 취약점을 찾습니다."),
    ]
    cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(cards):
        with cols[i % 3]:
            # 카드 제목이 곧 페이지 URL 경로(st.Page의 title 기반 슬러그)와 일치한다.
            st.markdown(
                f'<a class="nav-card-link" href="{title}" target="_self">'
                f'<div class="nav-card"><div class="nav-card-icon">{icon}</div><div class="nav-card-title">{title} →</div>'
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
