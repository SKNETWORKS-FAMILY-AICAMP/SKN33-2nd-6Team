"""v2 재검증 1단계 — 후보 모델 비교 (팀원의 01_baseline 노트북 결과)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from common import render_journey, round_bar_corners
from src.paths import V2_OWN_DIR

render_journey(1)
st.subheader("⚖️ 후보 모델 비교")
st.caption(
    "**1단계 — 후보 비교**: 부스팅 3종(CatBoost·LightGBM·XGBoost)·랜덤포레스트·KNN·선형SVM·로지스틱회귀, "
    "총 7개 모델을 같은 Stratified 5-fold 교차검증·같은 지표로 비교했습니다. 아직 하이퍼파라미터 튜닝 전 "
    "기본 설정 기준입니다. **ROC-AUC를 1순위 기준**으로 삼았습니다 — 실제로 하려는 일이 '이탈 여부를 "
    "정확히 맞히기'보다 '누구를 먼저 관리할지 순위를 매기는 것'에 가깝기 때문입니다."
)


@st.cache_data
def load_baseline():
    df = pd.read_csv(V2_OWN_DIR / "01_baseline_cv_summary.csv")
    return df.rename(columns={"model": "모델"}).sort_values("roc_auc", ascending=False).reset_index(drop=True)


df = load_baseline()
order = df["모델"].tolist()

st.markdown("#### 성능 지표 비교 (ROC-AUC 높은 순)")
perf_long = df.melt(id_vars="모델", value_vars=["accuracy", "recall", "f1", "roc_auc", "pr_auc"],
                     var_name="지표", value_name="값")
fig_perf = px.bar(perf_long, x="모델", y="값", color="지표", barmode="group", range_y=[0, 1],
                   category_orders={"모델": order})
fig_perf.update_layout(height=420, legend_title_text="")
round_bar_corners(fig_perf)
st.plotly_chart(fig_perf, use_container_width=True)

st.markdown("#### 학습 시간 (초)")
fig_fit = px.bar(df.sort_values("fit_seconds"), x="fit_seconds", y="모델", orientation="h", text_auto=".2f")
fig_fit.update_layout(height=320)
round_bar_corners(fig_fit)
st.plotly_chart(fig_fit, use_container_width=True)

st.dataframe(
    df.style.format({"accuracy": "{:.3f}", "precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}",
                      "pr_auc": "{:.3f}", "roc_auc": "{:.4f}", "fit_seconds": "{:.2f}", "predict_seconds": "{:.3f}"})
    .background_gradient(subset=["roc_auc"], cmap="Blues"),
    use_container_width=True, hide_index=True,
)

top3 = df.head(3)
gap_to_4th = df.iloc[2]["roc_auc"] - df.iloc[3]["roc_auc"]
st.success(
    f"✅ **결론: 부스팅 계열 3종이 상위권을 독점** — ROC-AUC 기준 1~3위가 모두 "
    f"**{', '.join(top3['모델'])}**이고 서로 차이는 0.001 미만입니다. "
    f"4위 {df.iloc[3]['모델']}({df.iloc[3]['roc_auc']:.4f})부터는 {gap_to_4th:.4f}만큼 뚜렷하게 낮아집니다. "
    "하나만 고르지 않고 **상위 3개 모두를 다음 단계(튜닝·앙상블)로 진출**시켰습니다. "
    "→ 2단계(파라미터·앙상블)에서 이 셋을 각각 튜닝하고 앙상블로 묶는 과정을 확인할 수 있습니다."
)
