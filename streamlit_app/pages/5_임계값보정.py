"""v2 재검증 3단계 — 확률 보정 방식 비교 + 판단기준(threshold) 결정."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from common import render_journey, get_v2_metadata, round_bar_corners
from src.paths import V2_OWN_DIR
from src.predict_v2 import load_v2_threshold_candidates, load_v2_threshold_sweep

render_journey(3)
st.subheader("🎯 확률 보정 · 판단기준(threshold) 결정")
st.caption(
    "**3단계**: 2단계에서 앙상블(동일가중)이 정해졌습니다. 이제 '이 모델이 뱉는 확률을 그대로 믿어도 되는지(보정)'와 "
    "'몇 % 이상이면 위험군으로 볼지(threshold)'를 정하는 단계입니다."
)


@st.cache_data
def load_calibration():
    return pd.read_csv(V2_OWN_DIR / "07_calibration_method_comparison.csv")


METHOD_KOR = {"raw": "보정 없음(raw)", "platt": "Platt Scaling", "isotonic": "Isotonic Regression"}

st.markdown("#### 확률 보정 방식 비교")
calib_df = load_calibration()
calib_df["방식"] = calib_df["method"].map(METHOD_KOR)

c1, c2 = st.columns(2)
with c1:
    fig_brier = px.bar(calib_df, x="방식", y="brier_score", text_auto=".5f",
                        color="방식", color_discrete_sequence=["#2a78d6", "#eda100", "#e34948"])
    fig_brier.update_layout(height=340, showlegend=False, yaxis_title="Brier Score (낮을수록 좋음)")
    round_bar_corners(fig_brier)
    st.plotly_chart(fig_brier, use_container_width=True)
with c2:
    fig_prauc = px.bar(calib_df, x="방식", y="pr_auc", text_auto=".4f",
                        color="방식", color_discrete_sequence=["#2a78d6", "#eda100", "#e34948"])
    fig_prauc.update_layout(height=340, showlegend=False, yaxis_title="PR-AUC (보정 후 재계산)")
    round_bar_corners(fig_prauc)
    st.plotly_chart(fig_prauc, use_container_width=True)

st.dataframe(
    calib_df[["방식", "brier_score", "log_loss", "pr_auc", "roc_auc", "passes_calibration_rule"]]
    .rename(columns={"passes_calibration_rule": "보정 규칙 통과"})
    .style.format({"brier_score": "{:.5f}", "log_loss": "{:.4f}", "pr_auc": "{:.4f}", "roc_auc": "{:.4f}"}),
    use_container_width=True, hide_index=True,
)
st.info(
    "💡 **결론: 별도 보정 없음(raw) 채택**. Platt·Isotonic 모두 raw보다 Brier Score가 더 나빠졌고, "
    "특히 Isotonic은 PR-AUC까지 0.011 이상 떨어뜨렸습니다(과적합 추정). "
    "**우리 기존 모델(랜덤포레스트)은 Isotonic 보정이 도움이 됐던 것과 반대 결론**인데, "
    "이는 모델·데이터 분할 방식이 다르면 보정 효과도 달라질 수 있음을 보여주는 사례입니다."
)

st.divider()
st.markdown("#### 🏁 Threshold(판단기준) 결정: 비용행렬(FN:FP=3:1) 방식")

with st.expander("⚠️ 우리 Validation에서 직접 재탐색했다가 폐기한 경위", expanded=False):
    st.markdown(
        "처음에는 기존 모델과 같은 방식으로, `src.data.split_data()`의 Validation에서 "
        "총비용이 최소가 되는 threshold를 직접 탐색해 0.25를 얻었습니다. 하지만 팀원이 "
        "지적하고 직접 재현해 확인한 결과, **그 Validation 33,007행 중 89.83%(29,650행)가 "
        "v2 최종 재학습(final refit, 학습 데이터 118,824행)에 이미 쓰인 데이터**였습니다 — "
        "모델이 이미 본 데이터로 '최적 threshold'를 골랐던 셈이라 독립적인 검증이 아니었습니다. "
        "(반면 Test 33,007행은 v2의 sealed test와 해시가 일치하는 완전히 독립된 셋이라, "
        "아래 지표 비교·세그먼트 분석 자체는 영향이 없습니다 — threshold '선택' 과정만 오염돼 있었습니다.)"
    )

st.caption(
    "그래서 우리 손으로 다시 탐색하는 대신, v2 파이프라인이 애초에 학습에서 완전히 제외해 둔 "
    "독립 threshold-holdout(13,203행)에서 정책별로 계산해 둔 값을 그대로 가져왔습니다. "
    "이 중 기존 모델과 동일한 비용행렬(FN:FP=3:1, 이탈 고객을 놓치는 비용이 불필요한 상담 비용보다 "
    "3배 크다는 가정)로 계산된 `cost_fp1_fn3_min` 값을 채택합니다."
)


@st.cache_data
def load_sweep():
    return load_v2_threshold_sweep()


st.markdown("##### 총비용 vs threshold 튜닝 곡선 (독립 threshold-holdout 기준)")
sweep_df = load_sweep()
v2_meta_for_chart = get_v2_metadata()
fig_sweep = px.line(sweep_df, x="threshold", y="total_cost", markers=True)
fig_sweep.add_vline(
    x=v2_meta_for_chart["best_threshold"], line_dash="dash", line_color="#e34948",
    annotation_text=f"채택={v2_meta_for_chart['best_threshold']:.4f}",
)
fig_sweep.update_layout(
    height=340, yaxis_title=f"총비용 (FN×{v2_meta_for_chart['fn_cost']} + FP×{v2_meta_for_chart['fp_cost']})"
)
st.plotly_chart(fig_sweep, use_container_width=True)
st.caption(
    "기존 모델 페이지와 같은 방식(threshold를 훑으며 총비용 최소 지점 탐색)이지만, 오염된 우리 "
    "Validation이 아니라 학습에 전혀 쓰이지 않은 v2의 threshold-holdout에서 재현한 곡선입니다. "
    "이 곡선의 최솟값(grid 기준)과 위에서 채택한 threshold(정밀 탐색 기준 0.2321)는 같은 지점으로 "
    "수렴함을 확인했습니다 — grid 간격 차이로 소수점만 다릅니다."
)


@st.cache_data
def load_candidates():
    return load_v2_threshold_candidates()


POLICY_KOR = {
    "recall_at_least_80": "Recall 80% 이상 (v2 저자 자체 최종 선택)",
    "cost_fp1_fn3_min": "비용행렬 FN:FP=3:1 최소 (우리 팀 채택)",
    "f1_max": "F1 최대",
}

cand_df = load_candidates()
cand_df = cand_df[cand_df["policy"].isin(POLICY_KOR)].copy()
cand_df["정책"] = cand_df["policy"].map(POLICY_KOR)

v2_meta = get_v2_metadata()

fig_th = px.bar(cand_df, x="정책", y="threshold", text_auto=".4f",
                 color="정책", color_discrete_sequence=["#8a8a8a", "#2a78d6", "#8a8a8a"])
fig_th.update_layout(height=320, showlegend=False, yaxis_title="threshold")
round_bar_corners(fig_th)
st.plotly_chart(fig_th, use_container_width=True)

st.dataframe(
    cand_df[["정책", "threshold", "precision", "recall", "f1", "cost_fp1_fn3"]]
    .rename(columns={"cost_fp1_fn3": "총비용(FN×3+FP×1)"})
    .style.format({"threshold": "{:.4f}", "precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}"}),
    use_container_width=True, hide_index=True,
)

st.success(
    f"✅ **결론: threshold={v2_meta['best_threshold']:.4f} 확정** "
    f"(비용행렬 FN:FP={v2_meta['fn_cost']}:{v2_meta['fp_cost']} 기준, v2 독립 threshold-holdout에서 계산) — "
    "기존 모델(0.2000)보다 약간 높은데, 이는 v2의 확률이 더 잘 보정돼 있어 같은 비용 가정에서도 "
    "조금 더 보수적인 지점이 최적이 되기 때문입니다. 이 값이 개별진단 화면의 위험 판정 기준으로 사용됩니다."
)
