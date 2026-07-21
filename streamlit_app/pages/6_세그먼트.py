"""Step 3 — turn segment evidence into retention actions."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import ARTIFACT_DIR, get_scored_customers, page_header, render_workflow


page_header(
    "CUSTOMER WORKFLOW · STEP 1",
    "고객을 유형별로 나누어 이탈이 많이 발생하는 집단을 확인합니다",
    "연령대·지역·이용상품 수·성별·활동 여부별 실제 이탈과 모델 탐지·누락을 비교합니다.",
)
render_workflow(1)

comparison_dir = ARTIFACT_DIR / "v2_comparison"


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _activity_segment_frame() -> pd.DataFrame:
    """Calculate activity-segment metrics from the sealed Test predictions."""

    scored = get_scored_customers()
    rows: list[dict] = []
    for value, label in [(0, "비활성"), (1, "활성")]:
        group = scored[scored["IsActiveMember"].eq(value)]
        actual = group["Exited"].astype(int)
        predicted = group["management_target"].astype(int)
        tp = int(((actual == 1) & (predicted == 1)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())
        precision = _safe_ratio(tp, tp + fp)
        recall = _safe_ratio(tp, tp + fn)
        rows.append(
            {
                "활성회원 여부": label,
                "표본수": len(group),
                "실제이탈률": float(actual.mean()),
                "Recall": recall,
                "Precision": precision,
                "F1": _safe_ratio(2 * precision * recall, precision + recall),
                "Accuracy": _safe_ratio(tp + tn, len(group)),
            }
        )
    return pd.DataFrame(rows)


CONFIG = {
    "연령대": {
        "file": "segment_age_comparison.csv",
        "column": "age_band",
        "order": ["18-29", "30-39", "40-49", "50-59", "60+"],
        "actions": [
            ("50–59세", "실제 이탈률이 가장 높아 선제 상담과 유지 혜택 검토의 우선순위를 높입니다."),
            ("18–29세", "Recall이 낮아 모델 알림만 의존하지 말고 불만 접수·활동 급감 같은 별도 신호를 함께 모니터링합니다."),
        ],
    },
    "지역": {
        "file": "segment_geography_comparison.csv",
        "column": "Geography",
        "order": ["France", "Germany", "Spain"],
        "actions": [
            ("Germany", "이탈률이 상대적으로 높아 수수료·금리·지점 및 디지털 채널 경험을 별도로 조사합니다."),
            ("France·Spain", "낮은 평균 이탈률만 믿지 말고 확률 상위 고객은 동일한 개별 진단 절차를 적용합니다."),
            ("공정성", "지역을 서비스 거절이나 불이익 기준으로 사용하지 않고 경험 개선 단위로만 활용합니다."),
        ],
    },
    "이용상품 수": {
        "file": "segment_products_comparison.csv",
        "column": "NumOfProducts",
        "order": [1, 2, 3, 4],
        "actions": [
            ("3–4개 상품", "이탈률이 매우 높지만 표본이 작습니다. 상품 중복·관리 불편·수수료 부담을 우선 인터뷰합니다."),
            ("1개 상품", "관계가 얕거나 단일 상품 불만이 있는지 확인하되 무리한 교차판매는 피합니다."),
            ("2개 상품", "평균 이탈률은 낮지만 개인 예측확률이 기준을 넘으면 예외 없이 진단합니다."),
        ],
    },
    "성별": {
        "file": "segment_gender_comparison.csv",
        "column": "Gender",
        "order": ["Female", "Male"],
        "actions": [
            ("성능 격차", "Recall·Precision 차이를 정기적으로 확인해 한 집단에서 알림이 과도하거나 부족하지 않은지 점검합니다."),
            ("운영 원칙", "성별을 차등 혜택이나 서비스 거절 기준으로 사용하지 않습니다."),
        ],
    },
    "활동 여부": {
        "file": None,
        "column": "활성회원 여부",
        "order": ["비활성", "활성"],
        "actions": [
            ("비활성 고객", "실제 이탈과 탐지 규모를 함께 확인하고 최근 이용 중단 이유·채널 불편·미해결 문의를 우선 점검합니다."),
            ("활성 고객", "활동 중이어도 운영 기준을 넘는 고객은 상품 경험·비용·숨은 불만을 개별 진단합니다."),
        ],
    },
}

choice = st.selectbox("분석할 세그먼트", list(CONFIG))
config = CONFIG[choice]
if config["file"] is None:
    frame = _activity_segment_frame()
else:
    frame = pd.read_csv(comparison_dir / config["file"])
    frame = frame[frame["모델"].str.startswith("v2")].reset_index(drop=True)
segment_col = config["column"]

# The source artifact stores rates. Reconstruct integer confusion counts for
# the summary cards and detailed table.
frame["실제 이탈자 수"] = np.rint(frame["표본수"] * frame["실제이탈률"]).astype(int)
frame["탐지한 이탈자 수"] = np.rint(
    frame["실제 이탈자 수"] * frame["Recall"]
).astype(int)
frame["이탈 예측자 수"] = np.where(
    frame["Precision"].gt(0),
    np.rint(frame["탐지한 이탈자 수"] / frame["Precision"]),
    0,
).astype(int)
frame["놓친 이탈자 수"] = (
    frame["실제 이탈자 수"] - frame["탐지한 이탈자 수"]
).clip(lower=0)

most_churn = frame.loc[frame["실제 이탈자 수"].idxmax()]
highest_churn_rate = frame.loc[frame["실제이탈률"].idxmax()]

m1, m2, m3 = st.columns(3)
m1.metric(
    "이탈자 최다 집단",
    str(most_churn[segment_col]),
    f"{int(most_churn['실제 이탈자 수']):,}명",
    height="stretch",
)
m2.metric(
    "실제 이탈률 최고 집단",
    str(highest_churn_rate[segment_col]),
    height="stretch",
)
m3.metric(
    "최고 이탈률",
    f"{highest_churn_rate['실제이탈률']:.1%}",
    f"표본 {int(highest_churn_rate['표본수']):,}명",
    delta_color="off",
    height="stretch",
)

st.markdown("#### 실제 이탈과 모델 탐지 결과 · 고객 수와 집단별 이탈률")
figure = make_subplots(specs=[[{"secondary_y": True}]])
series = [
    ("실제 이탈자 수", "실제 이탈자 수", "#d98e4e"),
    ("탐지한 이탈자 수", "탐지한 이탈자 수", "#287a70"),
]
for label, count_col, color in series:
    figure.add_trace(
        go.Bar(
            x=frame[segment_col],
            y=frame[count_col],
            name=label,
            marker_color=color,
            text=frame[count_col],
            texttemplate="%{text:,.0f}",
            textposition="inside",
            insidetextanchor="start",
            hovertemplate=f"{label}: %{{y:,.0f}}명<extra></extra>",
            legendgroup=label,
        ),
        secondary_y=False,
    )

figure.add_trace(
    go.Scatter(
        x=frame[segment_col],
        y=frame["실제이탈률"],
        name="집단별 실제 이탈률",
        mode="lines+markers+text",
        line=dict(color="#b64b5a", width=3),
        marker=dict(size=8),
        text=frame["실제이탈률"],
        texttemplate="%{text:.1%}",
        textposition=[
            "bottom center" if str(group) == "40-49" else "top center"
            for group in frame[segment_col]
        ],
        textfont=dict(color="black"),
        hovertemplate="실제 이탈률: %{y:.1%}<extra></extra>",
    ),
    secondary_y=True,
)

figure.update_xaxes(
    title_text=choice,
    categoryorder="array",
    categoryarray=config["order"],
)
figure.update_yaxes(title_text="고객 수(명)", tickformat=",", secondary_y=False)
figure.update_yaxes(
    title_text="실제 이탈률(%)",
    tickformat=".0%",
    showgrid=False,
    showticklabels=True,
    ticks="outside",
    secondary_y=True,
)
figure.update_layout(
    height=430,
    barmode="group",
    legend_title_text="",
    margin=dict(t=10),
)
st.plotly_chart(figure, width="stretch")
st.info(
    "막대는 고객 수(왼쪽 축), 선은 각 집단의 실제 이탈률(오른쪽 축)입니다. 실제 이탈자 수는 관측된 "
    "이탈 고객, 탐지한 이탈자 수는 모델이 잡은 실제 이탈 고객(TP)을 뜻합니다."
)

st.markdown("#### 분석 결과에 따른 실행 제안")
for title, description in config["actions"]:
    st.markdown(f"- **{title}** · {description}")

with st.expander("세그먼트별 상세 수치", expanded=True):
    detail = frame[
        [
            segment_col,
            "표본수",
            "실제 이탈자 수",
            "탐지한 이탈자 수",
            "놓친 이탈자 수",
            "이탈 예측자 수",
            "실제이탈률",
            "Recall",
            "Precision",
            "F1",
            "Accuracy",
        ]
    ]
    st.dataframe(
        detail.style.format(
            {
                "표본수": "{:,.0f}",
                "실제 이탈자 수": "{:,.0f}",
                "탐지한 이탈자 수": "{:,.0f}",
                "놓친 이탈자 수": "{:,.0f}",
                "이탈 예측자 수": "{:,.0f}",
                "실제이탈률": "{:.1%}",
                "Recall": "{:.1%}",
                "Precision": "{:.1%}",
                "F1": "{:.3f}",
                "Accuracy": "{:.1%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

st.caption(
    "세그먼트 수치는 sealed Test에서 확인한 진단 결과입니다. 집단 차이는 원인 자체가 아니며, "
    "캠페인 설계와 공정성 점검을 위한 신호로 사용합니다. 연령·성별·지역은 차등 혜택이나 "
    "불이익 기준이 아니라 서비스 경험 분석과 공정성 점검에만 활용합니다."
)
