"""국가·성별·연령대·상품수별 성능 편차를 분해해 보여주는 페이지.
홈에서 고른 모델(기존/v2) 기준으로 세그먼트 성능을 보여준다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from common import render_model_toggle, round_bar_corners
from src.paths import ARTIFACT_DIR

V2_CMP_DIR = ARTIFACT_DIR / "v2_comparison"
MODEL_NAME = {"v1": "기존(랜덤포레스트)", "v2": "v2(CatBoost+LightGBM+XGBoost)"}

st.subheader("🧩 세그먼트별 모델 성능 — 어디가 취약한가")
selected = render_model_toggle()
st.markdown(
    "전체 평균 지표(Recall·Precision 등) 뒤에 숨어있는 **세그먼트별 편차**를 확인합니다. "
    "전체 Recall이 높아도, 특정 세그먼트에서는 훨씬 낮을 수 있습니다."
)


@st.cache_data
def load_segments():
    return {
        "국가별": pd.read_csv(V2_CMP_DIR / "segment_geography_comparison.csv"),
        "성별": pd.read_csv(V2_CMP_DIR / "segment_gender_comparison.csv"),
        "연령대별": pd.read_csv(V2_CMP_DIR / "segment_age_comparison.csv"),
        "상품수별": pd.read_csv(V2_CMP_DIR / "segment_products_comparison.csv"),
    }


segments = load_segments()
seg_choice = st.selectbox("세그먼트 기준 선택", list(segments.keys()))
seg_df_all = segments[seg_choice]
seg_df = seg_df_all[seg_df_all["모델"] == MODEL_NAME[selected]].drop(columns=["모델"]).reset_index(drop=True)
seg_col = seg_df.columns[0]

c1, c2 = st.columns(2)
with c1:
    st.markdown(f"#### {seg_choice} Recall 비교")
    fig_r = px.bar(seg_df, x=seg_col, y="Recall", text_auto=".2f",
                   color="Recall", color_continuous_scale="RdYlGn", range_color=[0, 1])
    fig_r.update_layout(height=380, coloraxis_showscale=False)
    round_bar_corners(fig_r)
    st.plotly_chart(fig_r, use_container_width=True)

with c2:
    st.markdown(f"#### {seg_choice} 실제 이탈률 vs 표본수")
    fig_n = px.bar(seg_df, x=seg_col, y="실제이탈률", text_auto=".2f",
                   hover_data={"표본수": True})
    fig_n.update_layout(height=380)
    round_bar_corners(fig_n)
    st.plotly_chart(fig_n, use_container_width=True)

st.markdown("#### 📋 상세 수치표")
st.dataframe(
    seg_df.style.format({
        "실제이탈률": "{:.1%}", "Recall": "{:.1%}", "Precision": "{:.1%}",
        "F1": "{:.3f}", "Accuracy": "{:.1%}", "표본수": "{:,.0f}",
    }).background_gradient(subset=["Recall"], cmap="RdYlGn", vmin=0, vmax=1),
    use_container_width=True, hide_index=True,
)

weakest = seg_df.loc[seg_df["Recall"].idxmin()]
st.error(
    f"🚨 **가장 취약한 세그먼트**: `{seg_col}={weakest[seg_col]}` — "
    f"Recall {weakest['Recall']*100:.1f}% (표본 {int(weakest['표본수']):,}건 중 "
    f"실제 이탈자의 {weakest['Recall']*100:.0f}%만 잡아냄). "
    "전체 평균 지표만으로는 이 격차가 드러나지 않으므로, 실무 적용 시 이 세그먼트에 대한 "
    "별도 보완(추가 Feature, 세그먼트별 threshold 등)을 검토할 필요가 있습니다."
)
