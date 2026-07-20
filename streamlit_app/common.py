"""Streamlit 페이지 간에 공유되는 캐시 로더.

모든 페이지 스크립트는 이 모듈을 가장 먼저 import한다. 그래야 프로젝트 루트가
sys.path에 추가되어 `src` 패키지를 불러올 수 있고, st.cache_resource/cache_data로
감싼 로더가 페이지 전환 시에도 재사용된다(같은 함수 객체를 모든 페이지가 공유하기 때문).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.data import load_raw_data as _load_raw_data
from src.predict import load_artifact as _load_artifact
from src.predict_v2 import load_v2_artifact as _load_v2_artifact
from src.predict_v2 import load_v2_metadata as _load_v2_metadata


@st.cache_resource
def get_artifact():
    return _load_artifact()


@st.cache_resource
def get_v2_artifact():
    return _load_v2_artifact()


@st.cache_data
def get_v2_metadata():
    return _load_v2_metadata()


@st.cache_data
def get_raw_data():
    return _load_raw_data()


def round_bar_corners(fig, radius: int = 6):
    """Plotly 막대그래프의 색상은 유지하고 모서리만 부드럽게 만든다."""
    for trace in fig.data:
        if trace.type == "bar":
            trace.update(marker_cornerradius=radius)
    return fig


# ============================================================
# 모델 선택 (기존 vs v2) — 세션 전체에서 공유되는 상태
# ============================================================
SELECTED_MODEL_KEY = "selected_model"
MODEL_LABELS = {
    "v2": "v2 — CatBoost+LightGBM+XGBoost 앙상블 (최종 채택)",
    "v1": "기존 — 랜덤포레스트",
}


def get_selected_model() -> str:
    return st.session_state.get(SELECTED_MODEL_KEY, "v2")


def render_model_toggle(container=None):
    """예측에 쓸 모델을 고르는 토글. 어느 페이지에서 호출해도 같은 session_state를 공유해
    한 번 고르면 다른 페이지로 이동해도 유지된다."""
    target = container if container is not None else st
    st.session_state.setdefault(SELECTED_MODEL_KEY, "v2")
    keys = list(MODEL_LABELS.keys())
    target.radio(
        "🔀 예측에 사용할 모델",
        options=keys,
        format_func=lambda k: MODEL_LABELS[k],
        horizontal=True,
        key=SELECTED_MODEL_KEY,
    )
    return st.session_state[SELECTED_MODEL_KEY]


SELECTION_JOURNEY_STEPS = ["후보 비교", "파라미터·앙상블", "판단기준·보정"]


def render_journey(current: int):
    """모델 선정 과정의 몇 단계인지 보여주는 스텝퍼. current는 1부터 시작."""
    chips = []
    for i, label in enumerate(SELECTION_JOURNEY_STEPS, start=1):
        active = i == current
        style = (
            "background:rgba(27,175,122,0.14);border-color:rgba(27,175,122,0.55);"
            "color:inherit;font-weight:700;opacity:1;"
            if active else
            "border-color:rgba(128,128,128,0.25);opacity:0.5;"
        )
        chips.append(
            f'<div style="display:flex;align-items:center;gap:6px;padding:5px 12px;border-radius:999px;'
            f'border:1px solid;{style}font-size:0.8rem;white-space:nowrap;">'
            f'<span>{i}</span><span>{label}</span></div>'
        )
        if i < len(SELECTION_JOURNEY_STEPS):
            chips.append(
                '<div style="flex:0 0 16px;height:1px;background:rgba(128,128,128,0.3);"></div>'
            )
    html = (
        '<div style="display:flex;align-items:center;gap:4px;margin-bottom:1.1rem;overflow-x:auto;padding-bottom:2px;">'
        + "".join(chips) + '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
