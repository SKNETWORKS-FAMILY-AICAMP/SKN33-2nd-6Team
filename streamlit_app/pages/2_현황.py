"""전체 고객의 이탈 현황과 전역 SHAP 변수 중요도를 보여주는 대시보드 페이지."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import get_artifact, get_raw_data, get_v2_artifact, get_selected_model, render_model_toggle
from src.features import clean_feature_label
from src.predict import get_positive_class_shap
from src.predict_v2 import get_catboost_shap

artifact = get_artifact()
raw_df = get_raw_data()
feature_cols = artifact["feature_cols"]

NAVY = "#14213D"
BLUE = "#2F6FED"
TEAL = "#18A999"
AMBER = "#F4A261"
CORAL = "#E76F51"
MUTED_BLUE = "#8EACF4"
PALE_BLUE = "#DCE7FB"
GRID = "#E9EEF5"
CHART_COLORS = [BLUE, TEAL, MUTED_BLUE, AMBER, CORAL]
RISK_SCALE = [(0.0, "#DCE7FB"), (0.5, "#F4A261"), (1.0, CORAL)]


def polish_chart(fig, height=350, percent_axis=False):
    """현황 페이지의 Plotly 차트를 대시보드 디자인 시스템에 맞춘다."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Pretendard, Noto Sans KR, sans-serif", color="#475467", size=12),
        margin=dict(l=18, r=18, t=22, b=18),
        hoverlabel=dict(bgcolor=NAVY, bordercolor=NAVY, font_color="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont_color="#667085", title_font_color="#667085")
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        tickfont_color="#667085",
        title_font_color="#667085",
        ticksuffix="%" if percent_axis else None,
    )
    for trace in fig.data:
        if trace.type == "bar":
            trace.update(marker_line_width=0, marker_cornerradius=6, textposition="outside", cliponaxis=False)
    return fig


def highlight_highest(fig, values):
    """비교군 중 이탈률이 가장 높은 막대 하나만 강조한다."""
    values = list(values)
    highest = max(range(len(values)), key=values.__getitem__)
    colors = [PALE_BLUE] * len(values)
    colors[highest] = CORAL
    fig.update_traces(marker_color=colors)
    return fig

st.subheader("📊 고객 전체 이탈 현황")
selected = render_model_toggle()

total = len(raw_df)
exited = (raw_df["Exited"] == 1).sum()
rate = exited / total * 100

m1, m2, m3 = st.columns(3)
m1.metric("전체 고객 수", f"{total:,}명")
m2.metric("이탈 고객 수", f"{exited:,}명")
m3.metric("전체 이탈률", f"{rate:.1f}%")

st.divider()
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### 국가별 이탈률")
    geo = raw_df.groupby("Geography")["Exited"].mean().mul(100).reset_index()
    geo.columns = ["국가", "이탈률(%)"]
    fig1 = px.bar(geo, x="국가", y="이탈률(%)", text_auto=".1f")
    highlight_highest(fig1, geo["이탈률(%)"])
    polish_chart(fig1, percent_axis=True).update_layout(showlegend=False)
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    st.markdown("#### 성별 이탈률")
    gen = raw_df.groupby("Gender")["Exited"].mean().mul(100).reset_index()
    gen.columns = ["성별", "이탈률(%)"]
    fig2 = px.bar(gen, x="성별", y="이탈률(%)", text_auto=".1f")
    highlight_highest(fig2, gen["이탈률(%)"])
    polish_chart(fig2, percent_axis=True).update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    st.markdown("#### 이용 상품 수별 이탈률")
    prod = raw_df.groupby("NumOfProducts")["Exited"].mean().mul(100).reset_index()
    prod.columns = ["상품수", "이탈률(%)"]
    fig3 = px.bar(prod, x="상품수", y="이탈률(%)", text_auto=".1f")
    highlight_highest(fig3, prod["이탈률(%)"])
    polish_chart(fig3, percent_axis=True)
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.markdown("#### 활동 회원 여부별 이탈률")
    act = raw_df.groupby("IsActiveMember")["Exited"].mean().mul(100).reset_index()
    act["IsActiveMember"] = act["IsActiveMember"].map({1: "활동", 0: "비활동"})
    act.columns = ["활동여부", "이탈률(%)"]
    fig4 = px.bar(act, x="활동여부", y="이탈률(%)", text_auto=".1f")
    highlight_highest(fig4, act["이탈률(%)"])
    polish_chart(fig4, percent_axis=True).update_layout(showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)

st.divider()
c5, c6 = st.columns(2)
with c5:
    st.markdown("#### 연령대별 이탈률")
    raw_df["age_band"] = pd.cut(raw_df["Age"], bins=[17, 29, 39, 49, 59, 92],
                                 labels=["18-29", "30-39", "40-49", "50-59", "60+"])
    age_band = raw_df.groupby("age_band", observed=True)["Exited"].mean().mul(100).reset_index()
    age_band.columns = ["연령대", "이탈률(%)"]
    fig5 = px.bar(age_band, x="연령대", y="이탈률(%)", text_auto=".1f")
    highlight_highest(fig5, age_band["이탈률(%)"])
    polish_chart(fig5, percent_axis=True)
    st.plotly_chart(fig5, use_container_width=True)

with c6:
    st.markdown("#### 신용카드 보유 여부별 이탈률")
    card = raw_df.groupby("HasCrCard")["Exited"].mean().mul(100).reset_index()
    card["HasCrCard"] = card["HasCrCard"].map({1: "보유", 0: "미보유"})
    card.columns = ["카드보유", "이탈률(%)"]
    fig6 = px.bar(card, x="카드보유", y="이탈률(%)", text_auto=".1f")
    highlight_highest(fig6, card["이탈률(%)"])
    polish_chart(fig6, percent_axis=True).update_layout(showlegend=False)
    st.plotly_chart(fig6, use_container_width=True)

st.divider()
c7, c8 = st.columns(2)
with c7:
    st.markdown("#### 계좌 잔액 분포 (이탈 vs 유지)")
    fig7 = px.box(raw_df, x="Exited", y="Balance", color="Exited",
                  color_discrete_map={1: CORAL, 0: PALE_BLUE},
                  labels={"Exited": "이탈 여부(1=이탈)", "Balance": "계좌잔액"})
    polish_chart(fig7, height=380).update_layout(showlegend=False)
    fig7.update_traces(line_width=2, marker_size=4, opacity=0.82)
    st.plotly_chart(fig7, use_container_width=True)

with c8:
    st.markdown("#### 신용점수 분포 (이탈 vs 유지)")
    fig8 = px.box(raw_df, x="Exited", y="CreditScore", color="Exited",
                  color_discrete_map={1: CORAL, 0: PALE_BLUE},
                  labels={"Exited": "이탈 여부(1=이탈)", "CreditScore": "신용점수"})
    polish_chart(fig8, height=380).update_layout(showlegend=False)
    fig8.update_traces(line_width=2, marker_size=4, opacity=0.82)
    st.plotly_chart(fig8, use_container_width=True)

st.divider()
st.markdown("#### 🔬 전역 SHAP 변수 중요도 (샘플 150건 기준, 속도 최적화)")


@st.cache_data
def global_shap_importance(model_choice):
    sample = raw_df.drop(columns=["id", "CustomerId", "Surname", "Exited", "age_band"], errors="ignore")
    sample = sample.sample(n=150, random_state=42)
    if model_choice == "v2":
        v2_bundle = get_v2_artifact()
        sv = get_catboost_shap(sample[feature_cols], v2_bundle)
        names = list(v2_bundle.feature_names)
    else:
        X_t = artifact["preprocessor"].transform(sample[feature_cols])
        sv = get_positive_class_shap(artifact["explainer"].shap_values(X_t))
        names = artifact["feature_names"]
    mean_abs = np.abs(sv).mean(axis=0)
    imp = pd.DataFrame({"feature": names, "importance": mean_abs}).sort_values("importance", ascending=False).head(12)
    imp["label"] = imp["feature"].apply(clean_feature_label)
    return imp


with st.spinner("SHAP 중요도 계산 중입니다 (첫 로딩에 수 초 걸릴 수 있어요, 이후엔 캐시로 즉시 표시)..."):
    imp = global_shap_importance(selected)
fig9 = px.bar(imp.sort_values("importance"), x="importance", y="label", orientation="h",
              labels={"importance": "평균 |SHAP| 값", "label": ""},
              color="importance", color_continuous_scale=[(0, "#DCE7FB"), (1, BLUE)])
polish_chart(fig9, height=450).update_layout(coloraxis_showscale=False)
st.plotly_chart(fig9, use_container_width=True)
