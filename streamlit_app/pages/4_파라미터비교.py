"""모델별 하이퍼파라미터 탐색(RandomizedSearchCV) 결과를 비교하는 페이지."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.paths import ARTIFACT_DIR

st.subheader("🔧 모델을 선택하면, 탐색했던 파라미터 조합별 성능을 비교합니다")
st.caption("교차검증 F1 점수 기준입니다. (랜덤포레스트는 튜닝을 생략해 목록에 없습니다)")


@st.cache_data
def load_param_search():
    return pd.read_csv(ARTIFACT_DIR / "param_search_results.csv")


param_df = load_param_search()
model_list = param_df["모델"].unique().tolist()
selected_model = st.selectbox("모델 선택", model_list)

sub = param_df[param_df["모델"] == selected_model].copy()
sub = sub.sort_values("mean_cv_f1", ascending=False).reset_index(drop=True)
param_cols = [c for c in sub.columns if c.startswith("param_") and sub[c].notna().any()]

m1, m2, m3 = st.columns(3)
m1.metric("탐색한 조합 수", f"{len(sub)}개")
m2.metric("최고 CV F1", f"{sub['mean_cv_f1'].max():.4f}")
m3.metric("최저 CV F1", f"{sub['mean_cv_f1'].min():.4f}")

st.markdown("#### 조합별 CV F1 점수 (상위 10개)")
top10 = sub.head(10).copy()
top10["조합"] = [f"#{i+1}" for i in range(len(top10))]
fig_top = px.bar(
    top10.sort_values("mean_cv_f1"), x="mean_cv_f1", y="조합", orientation="h",
    error_x="std_cv_f1", text_auto=".3f",
    color="mean_cv_f1", color_continuous_scale="Blues",
    hover_data={c: True for c in param_cols},
)
fig_top.update_layout(height=380, coloraxis_showscale=False, xaxis_title="CV F1 (오차막대: 표준편차)")
st.plotly_chart(fig_top, use_container_width=True)

st.markdown("#### 파라미터별 평균 성능 (해당 값을 썼을 때의 평균 CV F1)")
clean_param_cols = [c.replace("param_", "") for c in param_cols]
sel_param = st.selectbox("파라미터 선택", clean_param_cols)
pcol = f"param_{sel_param}"

agg = sub.groupby(pcol, dropna=True)["mean_cv_f1"].agg(["mean", "std", "count"]).reset_index()
agg = agg.sort_values(pcol, key=lambda s: s.astype(str)) if agg[pcol].dtype == object else agg.sort_values(pcol)

fig_param = px.bar(agg, x=pcol, y="mean", error_y="std", text_auto=".3f",
                    labels={pcol: sel_param, "mean": "평균 CV F1"})
fig_param.update_layout(height=320)
st.plotly_chart(fig_param, use_container_width=True)

st.divider()
display_cols = ["mean_cv_f1", "std_cv_f1", "mean_fit_time"] + param_cols
st.dataframe(
    sub[display_cols].style.format({"mean_cv_f1": "{:.4f}", "std_cv_f1": "{:.4f}", "mean_fit_time": "{:.3f}"})
    .background_gradient(subset=["mean_cv_f1"], cmap="Greens"),
    use_container_width=True, hide_index=True,
)

best_combo = sub.iloc[0]
st.success(f"💡 **{selected_model}의 베스트 조합**: " + ", ".join(
    f"{c.replace('param_','')}={best_combo[c]}" for c in param_cols if pd.notna(best_combo[c])
) + f" → CV F1={best_combo['mean_cv_f1']:.4f}")
