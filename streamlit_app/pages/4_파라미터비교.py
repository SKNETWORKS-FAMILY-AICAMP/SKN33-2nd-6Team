"""v2 재검증 2단계 — 하이퍼파라미터 튜닝(Optuna) + 앙상블 가중치 탐색."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from common import render_journey, round_bar_corners
from src.paths import V2_OWN_DIR

render_journey(2)
st.subheader("🔧 파라미터 튜닝 · 앙상블 가중치 탐색")
st.caption(
    "**2단계**: 1단계에서 뽑힌 CatBoost·LightGBM·XGBoost 3종을 Optuna로 각각 튜닝하고, "
    "이 셋을 어떤 비율로 섞을지 가중치 조합 70가지를 탐색했습니다."
)


@st.cache_data
def load_tuning():
    return pd.read_csv(V2_OWN_DIR / "05_tuned_model_cv_summary.csv")


@st.cache_data
def load_ensemble():
    return pd.read_csv(V2_OWN_DIR / "06_ensemble_candidate_summary.csv")


st.markdown("#### 튜닝 전(baseline) vs 튜닝 후(tuned) — ROC-AUC")
tune_df = load_tuning()
tune_df["구분"] = tune_df["version"].map({"baseline": "튜닝 전", "tuned": "튜닝 후"})
fig_tune = px.bar(tune_df, x="model", y="roc_auc", color="구분", barmode="group",
                   range_y=[0.86, 0.895], text_auto=".4f",
                   color_discrete_map={"튜닝 전": "#b0b0b0", "튜닝 후": "#2a78d6"},
                   labels={"model": "모델", "roc_auc": "ROC-AUC"})
fig_tune.update_layout(height=380, legend_title_text="")
round_bar_corners(fig_tune)
st.plotly_chart(fig_tune, use_container_width=True)
st.dataframe(
    tune_df[tune_df["version"] == "tuned"][["model", "roc_auc", "roc_auc_delta", "pr_auc", "f1", "fit_seconds"]]
    .rename(columns={"model": "모델", "roc_auc_delta": "ROC-AUC 개선폭"})
    .style.format({"roc_auc": "{:.4f}", "ROC-AUC 개선폭": "{:+.4f}", "pr_auc": "{:.4f}", "f1": "{:.4f}", "fit_seconds": "{:.1f}"}),
    use_container_width=True, hide_index=True,
)
st.caption("튜닝해도 개선폭은 크지 않습니다(+0.0003 ~ +0.001 수준) — 그래도 세 모델 모두 소폭이나마 좋아져 튜닝된 버전을 앙상블에 사용했습니다.")

st.divider()
st.markdown("#### 앙상블 가중치 탐색 (70가지 조합, ROC-AUC 상위 10개)")
ens_df = load_ensemble().sort_values("roc_auc", ascending=False).reset_index(drop=True)
top10 = ens_df.head(10).copy()
top10["조합"] = top10["candidate"].str.replace("probability_", "", regex=False).str.replace("_", " ", regex=False)
fig_ens = px.bar(top10.sort_values("roc_auc"), x="roc_auc", y="조합", orientation="h", text_auto=".5f",
                  color="roc_auc", color_continuous_scale="Blues")
fig_ens.update_layout(height=420, coloraxis_showscale=False, xaxis_range=[0.8895, 0.8898])
round_bar_corners(fig_ens)
st.plotly_chart(fig_ens, use_container_width=True)

equal_rank = int(ens_df.index[ens_df["candidate"] == "equal_all_3"][0]) + 1
equal_row = ens_df[ens_df["candidate"] == "equal_all_3"].iloc[0]
best_row = ens_df.iloc[0]
st.success(
    f"✅ **결론: 동일가중(1/3씩) 채택** — 탐색 가중치 1위(ROC-AUC {best_row['roc_auc']:.5f})와 "
    f"단순 동일가중(`equal_all_3`, {equal_rank}위, ROC-AUC {equal_row['roc_auc']:.5f})의 차이는 "
    f"{best_row['roc_auc']-equal_row['roc_auc']:.5f}로 사실상 무의미합니다. "
    "탐색된 가중치는 이 70개 조합 자체에 과적합됐을 위험이 있어, 단순하고 재현하기 쉬운 **동일가중을 최종 채택**했습니다. "
    "→ 3단계(판단기준·보정)에서 이 앙상블의 확률을 어떻게 보정하고 threshold를 정했는지 이어집니다."
)
