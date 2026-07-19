"""v2 재검증 3단계 — 확률 보정 방식 비교 + 판단기준(threshold) 결정.
(v2 저자가 검토한 threshold 정책 9종 비교표는 발표자료로만 유지 —
데이터는 artifacts/v2_own/08_threshold_candidates.csv에 남아있음.)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from common import render_journey, get_v2_metadata
from src.paths import V2_OWN_DIR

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
    st.plotly_chart(fig_brier, use_container_width=True)
with c2:
    fig_prauc = px.bar(calib_df, x="방식", y="pr_auc", text_auto=".4f",
                        color="방식", color_discrete_sequence=["#2a78d6", "#eda100", "#e34948"])
    fig_prauc.update_layout(height=340, showlegend=False, yaxis_title="PR-AUC (보정 후 재계산)")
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
st.caption(
    "이탈 고객을 놓치는 비용(FN)이 불필요한 상담 비용(FP)보다 3배 크다고 가정하고, "
    "v2의 최종 재학습 모델 기준으로 우리 Validation split에서 총비용이 최소가 되는 지점을 "
    "직접 탐색했습니다(`scripts/generate_v2_comparison.py`). 기존 모델과 동일한 방식이라 "
    "두 모델의 threshold를 항상 같은 잣대로 비교·설명할 수 있습니다."
)


@st.cache_data
def load_our_threshold_search():
    return pd.read_csv(V2_OWN_DIR / "09_our_threshold_search.csv")


our_th_df = load_our_threshold_search()
v2_meta = get_v2_metadata()

c1, c2 = st.columns(2)
with c1:
    fig_cost = px.line(our_th_df, x="threshold", y="total_cost", markers=True)
    fig_cost.add_vline(x=v2_meta["best_threshold"], line_dash="dash", line_color="red",
                        annotation_text=f"최적={v2_meta['best_threshold']:.4f}")
    fig_cost.update_layout(height=340, yaxis_title=f"총비용 (FN×{v2_meta['fn_cost']} + FP×{v2_meta['fp_cost']})")
    st.plotly_chart(fig_cost, use_container_width=True)
with c2:
    fig_pr = px.line(our_th_df, x="threshold", y=["precision", "recall", "f1"], markers=True)
    fig_pr.add_vline(x=v2_meta["best_threshold"], line_dash="dash", line_color="red")
    fig_pr.update_layout(height=340, yaxis_title="값", legend_title_text="")
    st.plotly_chart(fig_pr, use_container_width=True)

st.success(
    f"✅ **결론: threshold={v2_meta['best_threshold']:.4f} 확정** "
    f"(비용행렬 FN:FP={v2_meta['fn_cost']}:{v2_meta['fp_cost']} 기준 총비용 최소 지점) — "
    "기존 모델(0.2000)보다 약간 높은데, 이는 v2의 확률이 더 잘 보정돼 있어 같은 비용 가정에서도 "
    "조금 더 보수적인 지점이 최적이 되기 때문입니다. 이 값이 개별진단 화면의 위험 판정 기준으로 사용됩니다."
)
