"""판단 기준(threshold) 결정 근거와 확률 보정(Calibration) 결과를 보여주는 페이지."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import get_artifact
from src.paths import ARTIFACT_DIR

artifact = get_artifact()

st.subheader("🎯 판단 기준(threshold)은 어떻게 정했나")
st.markdown(
    f"- **FN 비용**(이탈 고객을 놓침) : **FP 비용**(안 그만둘 고객을 위험군으로 오판) = "
    f"**{artifact.get('fn_cost', 3)} : {artifact.get('fp_cost', 1)}**로 가정\n"
    f"- Validation에서 threshold를 0.1~0.9까지 바꿔가며 **실제 오분류 건수 기반 총비용**"
    f"(FN건수×FN비용 + FP건수×FP비용)이 가장 낮은 지점을 찾았습니다."
)


@st.cache_data
def load_threshold_search():
    return pd.read_csv(ARTIFACT_DIR / "threshold_search.csv")


th_df = load_threshold_search()
best_th = artifact.get("best_threshold", 0.5)

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Threshold별 총비용 (Validation)")
    fig_cost = px.line(th_df, x="threshold", y="total_cost", markers=True)
    fig_cost.add_vline(x=best_th, line_dash="dash", line_color="red",
                        annotation_text=f"최적={best_th}")
    fig_cost.update_layout(height=350, yaxis_title="총비용 (FN×3 + FP×1)")
    st.plotly_chart(fig_cost, use_container_width=True)

with c2:
    st.markdown("#### Threshold별 Precision-Recall")
    fig_pr = px.line(th_df, x="threshold", y=["precision", "recall", "f1"], markers=True)
    fig_pr.add_vline(x=best_th, line_dash="dash", line_color="red")
    fig_pr.update_layout(height=350, yaxis_title="값", legend_title_text="")
    st.plotly_chart(fig_pr, use_container_width=True)

st.info(
    f"💡 **비용 최적 threshold = {best_th}**. "
    + ("이번 데이터·모델 조합에서는 공교롭게도 기본값(0.5)과 동일하게 나왔습니다. "
       "다만 이건 우연이며, 모델이나 비용 가정(FN:FP 비율)이 바뀌면 최적 threshold도 달라집니다."
       if best_th == 0.5 else
       f"기본값(0.5) 대신 {best_th}을 쓰면 비용 관점에서 더 유리합니다.")
)

st.divider()
st.subheader("확률 보정(Calibration) — 적용 완료")
st.markdown(
    "모델이 뱉는 확률(\"이탈확률 70%\")이 실제로 신뢰할 수 있는 수치인지 확인하고, "
    "`CalibratedClassifierCV`(Isotonic Regression)로 실제 보정까지 적용했습니다. "
    "완벽하게 보정된 모델이라면 예측확률과 실제 이탈비율이 대각선(y=x)에 가깝게 일치해야 합니다."
)


@st.cache_data
def load_calibration_before():
    return pd.read_csv(ARTIFACT_DIR / "calibration_before.csv")


@st.cache_data
def load_calibration_after():
    return pd.read_csv(ARTIFACT_DIR / "calibration_after.csv")


calib_before = load_calibration_before()
calib_after = load_calibration_after()
brier_after = artifact.get("brier_score", None)
brier_before = artifact.get("brier_score_before_calibration", None)

fig_calib = go.Figure()
fig_calib.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="완벽한 보정(y=x)",
                                line=dict(dash="dash", color="gray")))
fig_calib.add_trace(go.Scatter(x=calib_before["예측확률"], y=calib_before["실제비율"],
                                mode="lines+markers", name="보정 전", line=dict(color="#e74c3c")))
fig_calib.add_trace(go.Scatter(x=calib_after["예측확률"], y=calib_after["실제비율"],
                                mode="lines+markers", name="보정 후", line=dict(color="#2ecc71")))
fig_calib.update_layout(
    xaxis_title="모델이 예측한 확률(구간 평균)", yaxis_title="실제 이탈 비율",
    height=420, xaxis_range=[0, 1], yaxis_range=[0, 1],
)
st.plotly_chart(fig_calib, use_container_width=True)

if brier_after is not None and brier_before is not None:
    c1, c2 = st.columns(2)
    c1.metric("Brier Score (보정 전)", f"{brier_before:.4f}")
    c2.metric("Brier Score (보정 후)", f"{brier_after:.4f}", delta=f"{brier_after-brier_before:.4f}", delta_color="inverse")

st.success(
    f"✅ **보정 완료**: Isotonic Regression 적용 후 Brier Score가 "
    f"{brier_before:.4f} → {brier_after:.4f}로 개선됐습니다(0에 가까울수록 좋음). "
    "예측확률이 실제 이탈비율에 더 가깝게 맞춰져, 개별 진단 화면의 확률값을 상대적 순위뿐 아니라 "
    "**어느 정도 절대적 수치로도 신뢰할 수 있는 수준**이 되었습니다. "
    "다만 보정에 사용한 Validation 표본 크기 한계상, 극단적으로 낮거나 높은 확률 구간은 여전히 오차가 있을 수 있습니다."
)
st.caption("⚠️ 보정 후 확률 스케일이 바뀌면서 비용 최적 threshold도 함께 재탐색되었습니다 (위 'Threshold 결정' 섹션에 반영됨).")
