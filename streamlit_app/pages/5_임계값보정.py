"""Performance, probability reliability, and the adopted operating policy."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.predict_v2 import load_v2_threshold_candidates

from common import (
    ARTIFACT_DIR,
    format_probability,
    get_test_metrics,
    get_topk_metrics,
    get_v2_metadata,
    page_header,
)


page_header(
    "MODEL RELIABILITY",
    "성능과 운영 기준을 분리해 확인합니다",
    "ROC-AUC·PR-AUC·Brier는 확률 모델 자체를, Precision·Recall·F1은 선택한 운영 threshold의 결과를 보여줍니다.",
)

metrics = get_test_metrics()
metadata = get_v2_metadata()

st.markdown("#### 1. 모델 자체의 Test 성능")
p1, p2, p3 = st.columns(3)
p1.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}", help="전체 고객 위험 순위를 구분하는 능력")
p2.metric("PR-AUC", f"{metrics['PR-AUC']:.4f}", help="이탈 고객을 우선순위 상단에 모으는 능력")
p3.metric("Brier Score", f"{metrics['Brier']:.4f}", help="확률 오차. 낮을수록 좋습니다.")

st.markdown(
    "ROC-AUC를 모델 선택의 1순위로 두고, 실제 이탈 고객 관리 품질을 위해 PR-AUC를 함께 확인했습니다. "
    "ROI나 고객별 위험도에 확률을 사용하므로 Brier Score도 신뢰성 지표로 유지했습니다."
)

st.divider()
st.markdown("#### 2. 운영 전략별 threshold 미리보기")
threshold_candidates = load_v2_threshold_candidates()
strategies = {
    "비용 효율 · FN:FP = 3:1 (채택 기준)": {
        "policy": "cost_fp1_fn3_min",
        "description": "놓친 이탈 고객의 비용을 오탐 고객의 3배로 두고 총비용을 최소화합니다.",
    },
    "균형 · F1 최대": {
        "policy": "f1_max",
        "description": "Precision과 Recall 어느 한쪽으로 치우치지 않는 균형점을 선택합니다.",
    },
    "이탈 포착 · Recall 80% 이상": {
        "policy": "recall_at_least_80",
        "description": "실제 이탈 고객의 80% 이상을 포착하도록 관리 대상을 넓힙니다.",
    },
    "상담 정확도 · Precision 70% 이상": {
        "policy": "precision_at_least_70",
        "description": "연락한 고객 중 실제 이탈 고객 비율을 70% 이상으로 유지해 상담 낭비를 줄입니다.",
    },
}
strategy_label = st.selectbox("운영 전략 선택", list(strategies))
strategy = strategies[strategy_label]
selected = threshold_candidates.loc[
    threshold_candidates["policy"].eq(strategy["policy"])
].iloc[0]

t1, t2, t3, t4 = st.columns(4)
t1.metric("Threshold", format_probability(float(selected["threshold"])))
t2.metric("관리 대상", f"{int(selected['selected']):,}명")
t3.metric("Precision", format_probability(float(selected["precision"])))
t4.metric("Recall", format_probability(float(selected["recall"])))

s1, s2, s3 = st.columns(3)
s1.metric("F1", f"{float(selected['f1']):.3f}")
s2.metric("Accuracy", format_probability(float(selected["accuracy"])))
s3.metric("관리 대상 비율", format_probability(float(selected["selection_rate"])))

st.markdown(
    f"""
    <div class="policy-box">
      <b>{strategy_label}</b><br>
      {strategy['description']}<br>
      독립 검증 데이터 13,203명 중 실제 이탈 고객 <b>{int(selected['tp']):,}명</b>을 탐지하고,
      <b>{int(selected['fn']):,}명</b>을 놓치며, 비이탈 고객 <b>{int(selected['fp']):,}명</b>이 관리 대상에 포함됩니다.
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "위 전략 비교는 Test를 열기 전에 분리해 둔 threshold-validation 결과입니다. 전략을 바꿔도 sealed Test의 ROC-AUC·PR-AUC·Brier는 바뀌지 않으며, 관리 대상 선별 화면은 현재 채택한 FN:FP=3:1 기준(23.2%)을 유지합니다."
)

with st.expander("네 가지 운영 전략 한눈에 비교"):
    comparison = threshold_candidates[
        threshold_candidates["policy"].isin(
            [item["policy"] for item in strategies.values()]
        )
    ].copy()
    policy_labels = {
        item["policy"]: label for label, item in strategies.items()
    }
    comparison["전략"] = comparison["policy"].map(policy_labels)
    comparison = comparison[
        ["전략", "threshold", "selected", "selection_rate", "precision", "recall", "f1", "accuracy"]
    ].rename(
        columns={
            "threshold": "Threshold",
            "selected": "관리 대상(명)",
            "selection_rate": "관리 비율",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "accuracy": "Accuracy",
        }
    )
    st.dataframe(
        comparison.style.format(
            {
                "Threshold": "{:.1%}",
                "관리 대상(명)": "{:,.0f}",
                "관리 비율": "{:.1%}",
                "Precision": "{:.1%}",
                "Recall": "{:.1%}",
                "F1": "{:.3f}",
                "Accuracy": "{:.1%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

st.divider()
st.markdown("#### 3. 상담 가능 인원이 제한될 때")
st.markdown(
    """
    **이 화면에서 결정할 수 있는 것**

    - **상담 인력 투입 범위** · 위험도 상위 몇 %까지 관리할지 결정합니다.
    - **상담 대상의 정확도** · 연락한 고객 중 실제 이탈 고객이 얼마나 포함되는지 확인합니다.
    - **전체 이탈 고객 포착률** · 실제 이탈 고객 중 몇 %를 상담 대상으로 잡는지 확인합니다.
    - **효율과 누락의 교환관계** · 상담 정확도를 높일지, 놓치는 이탈 고객을 줄일지 비교합니다.
    - **Top-K 관리 정책** · 현재 인력 규모에 맞는 위험도 상위 고객 관리 범위를 선택합니다.
    """
)

topk = get_topk_metrics().copy()
topk["관리 상위 비율"] = topk["top_k_rate"] * 100
topk["Precision"] = topk["precision_at_k"] * 100
topk["Recall"] = topk["recall_at_k"] * 100

available_rates = topk["관리 상위 비율"].round().astype(int).tolist()
selected_rate = st.select_slider(
    "상담 가능한 고객 범위",
    options=available_rates,
    value=10,
    format_func=lambda value: f"위험도 상위 {value}%",
    help="전체 Test 고객 중 예측 이탈확률이 높은 순서대로 상담할 비율입니다.",
)
selected_topk = topk.loc[
    topk["관리 상위 비율"].round().eq(selected_rate)
].iloc[0]

selected_count = int(selected_topk["selected"])
captured_count = int(selected_topk["captured_churners"])
false_contact_count = int(selected_topk["fp"])
total_churners = int(selected_topk["total_churners"])
missed_count = total_churners - captured_count

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "상담 인력 투입 범위",
    f"{selected_count:,}명",
    f"전체 고객 상위 {selected_rate}%",
)
k2.metric(
    "상담 대상 중 실제 이탈",
    f"{captured_count:,}명",
    f"Precision {selected_topk['precision_at_k']:.1%}",
)
k3.metric(
    "전체 이탈 고객 포착",
    f"{selected_topk['recall_at_k']:.1%}",
    f"전체 {total_churners:,}명 중 {captured_count:,}명",
)
k4.metric(
    "놓친 이탈 고객",
    f"{missed_count:,}명",
    f"미포착 {1 - selected_topk['recall_at_k']:.1%}",
    delta_color="inverse",
)

plot = topk.melt(
    id_vars="관리 상위 비율",
    value_vars=["Precision", "Recall"],
    var_name="지표",
    value_name="비율",
)
figure = px.line(
    plot,
    x="관리 상위 비율",
    y="비율",
    color="지표",
    markers=True,
    color_discrete_map={"Precision": "#16685e", "Recall": "#d98e4e"},
    labels={"관리 상위 비율": "위험도 상위 고객을 관리하는 비율(%)", "비율": "성과(%)"},
)
figure.add_vline(
    x=selected_rate,
    line_dash="dot",
    line_color="#596579",
    annotation_text=f"현재 선택 · 상위 {selected_rate}%",
    annotation_position="top left",
)
figure.update_layout(height=390, legend_title_text="", margin=dict(t=10))
st.plotly_chart(figure, width="stretch")

if selected_rate <= 10:
    policy_label = "효율 우선 Top-K 정책"
    policy_reason = "상담 인력이 적을 때 실제 이탈 가능성이 높은 고객에게 집중하는 선택입니다."
elif selected_rate <= 20:
    policy_label = "균형형 Top-K 정책"
    policy_reason = "상담 정확도와 전체 이탈 고객 포착 범위를 함께 고려하는 선택입니다."
else:
    policy_label = "포착 우선 Top-K 정책"
    policy_reason = "상담 부담이 늘더라도 놓치는 이탈 고객을 줄이는 선택입니다."

st.info(
    f"**{policy_label}** · {policy_reason}\n\n"
    f"Test 시뮬레이션에서 {selected_count:,}명을 상담하면 실제 이탈 고객 {captured_count:,}명을 포착하고, "
    f"비이탈 고객 {false_contact_count:,}명도 상담 대상에 포함됩니다. 전체 이탈 고객 중 {missed_count:,}명은 놓치며, "
    f"무작위 선정 대비 효율은 {selected_topk['lift_at_k']:.1f}배입니다."
)
st.caption(
    "Top-K는 고정 threshold를 바꾸는 기능이 아니라, 상담 인력이 감당할 수 있는 수만큼 예측확률 상위 고객을 선택하는 별도 운영 정책입니다. "
    "표시된 고객 수는 sealed Test 결과에 기반한 시뮬레이션이며 실제 캠페인 효과를 보장하지 않습니다."
)

with st.expander("확률 보정과 threshold 선정 근거"):
    calibration = pd.read_csv(
        ARTIFACT_DIR / "v2_own" / "07_calibration_method_comparison.csv"
    )
    st.markdown(
        "- Raw·Platt·Isotonic을 예약 calibration partition 내부 cross-fitting으로 비교했습니다.\n"
        "- 별도 보정이 Brier와 guardrail을 함께 개선하지 못해 `raw` 확률을 채택했습니다.\n"
        "- 운영 threshold는 독립 threshold-holdout에서 비용 정책으로 계산했습니다.\n"
        "- 모델·피처·하이퍼파라미터·보정·threshold를 고정한 뒤 sealed Test를 한 번 평가했습니다."
    )
    st.dataframe(
        calibration[["method", "brier_score", "log_loss", "roc_auc", "pr_auc"]]
        .rename(
            columns={
                "method": "보정 방법",
                "brier_score": "Brier",
                "log_loss": "LogLoss",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
            }
        )
        .style.format(
            {"Brier": "{:.5f}", "LogLoss": "{:.4f}", "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}"}
        ),
        width="stretch",
        hide_index=True,
    )
