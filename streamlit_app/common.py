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


@st.cache_resource
def get_artifact():
    return _load_artifact()


@st.cache_data
def get_raw_data():
    return _load_raw_data()
