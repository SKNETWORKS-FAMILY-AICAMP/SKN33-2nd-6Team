"""튜닝된 모델과 앙상블(Voting/Stacking)의 성능을 비교하는 페이지."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.paths import ARTIFACT_DIR

st.subheader("⚖️ 모델 비교 (튜닝 + 앙상블)")
st.caption(
    "로지스틱회귀/XGBoost/LightGBM은 RandomizedSearchCV로 튜닝했습니다. "
    "랜덤포레스트는 대용량 데이터에서 튜닝 시간이 지나치게 오래 걸려 기본 파라미터로만 참고 비교했습니다. "
    "여기에 Voting 2종 + Stacking 앙상블을 추가로 비교합니다."
)


@st.cache_data
def load_model_comparison():
    return pd.read_csv(ARTIFACT_DIR / "model_comparison.csv")


cmp_df = load_model_comparison()

st.markdown("#### 성능 지표 비교")
perf_long = cmp_df.melt(id_vars="모델", value_vars=["Accuracy", "Recall", "F1", "ROC-AUC"],
                         var_name="지표", value_name="값")
fig_perf = px.bar(perf_long, x="모델", y="값", color="지표", barmode="group", range_y=[0, 1],
                   color_discrete_map={"Accuracy": "#2a78d6", "Recall": "#1baf7a", "F1": "#eda100", "ROC-AUC": "#4a3aa7"})
fig_perf.update_layout(height=400, legend_title_text="")
st.plotly_chart(fig_perf, use_container_width=True)

st.markdown("#### 학습 시간 (초)")
fig_fit = px.bar(cmp_df.sort_values("학습시간(초)"), x="학습시간(초)", y="모델", orientation="h", text_auto=".2f")
fig_fit.update_layout(height=300)
st.plotly_chart(fig_fit, use_container_width=True)

st.dataframe(
    cmp_df.style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}",
                          "F1": "{:.3f}", "ROC-AUC": "{:.3f}", "학습시간(초)": "{:.2f}"})
    .background_gradient(subset=["F1"], cmap="Blues"),
    use_container_width=True, hide_index=True,
)
