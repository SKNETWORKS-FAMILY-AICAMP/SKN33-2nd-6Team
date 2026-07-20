"""Global explanation of the fixed v2 ensemble."""

import plotly.express as px
import streamlit as st

from common import feature_label, get_global_shap_importance, page_header


page_header(
    "MODEL EXPLANATION",
    "최종 앙상블은 무엇을 중요하게 보는가",
    "CatBoost 한 모델의 대리 설명이 아니라, 최종 3모델 평균 이탈확률을 직접 설명한 permutation SHAP입니다.",
)

importance = get_global_shap_importance().copy()
importance["label"] = importance["feature"].map(feature_label)
importance["평균 영향(%p)"] = importance["mean_abs_shap"] * 100
importance["중요도 비중"] = importance["importance_share"] * 100

top3 = importance.head(3)
c1, c2, c3 = st.columns(3)
for column, (_, row) in zip([c1, c2, c3], top3.iterrows()):
    column.metric(
        row["label"],
        f"{row['중요도 비중']:.1f}%",
        help="전체 평균 절대 SHAP에서 차지하는 비중",
    )

st.markdown("#### 전체 고객에서의 평균 영향")
plot = importance.sort_values("평균 영향(%p)")
figure = px.bar(
    plot,
    x="평균 영향(%p)",
    y="label",
    orientation="h",
    color="평균 영향(%p)",
    color_continuous_scale=["#b9d9d2", "#16685e"],
    labels={"label": "", "평균 영향(%p)": "평균 |SHAP| · 이탈확률 변화(%p)"},
)
figure.update_layout(height=470, coloraxis_showscale=False, margin=dict(t=10))
st.plotly_chart(figure, width="stretch")

st.markdown("#### 중요도는 이렇게 활용합니다")
a1, a2, a3 = st.columns(3)
with a1:
    st.markdown("**직접 확인 가능한 요인**")
    st.write("활성회원 여부와 이용상품 수는 상담에서 이용 중단 이유나 상품 불편을 확인하는 출발점입니다.")
with a2:
    st.markdown("**관계 관리 요인**")
    st.write("잔액이 중요한 고객은 수수료·금리·서비스 경험을 점검하고 필요하면 전담 상담으로 연결합니다.")
with a3:
    st.markdown("**설명·모니터링 요인**")
    st.write("연령·성별·지역은 차등 대우의 근거가 아니라 세그먼트 설명과 공정성 점검에 사용합니다.")

st.info(
    "NumOfProducts, Age, IsActiveMember가 전체 중요도의 약 70%를 차지했습니다. "
    "하지만 전역 중요도가 높은 피처도 특정 고객에게는 영향이 작을 수 있으므로 개별 SHAP을 함께 확인해야 합니다."
)
st.page_link(
    "pages/1_개별진단.py",
    label="개별 고객의 상승·하락 요인 확인하기 →",
    width="stretch",
)

with st.expander("계산 방법과 한계"):
    st.markdown(
        """
        - 최종 v2의 `predict_probability()`를 직접 설명합니다.
        - 최종 재학습 데이터에서 뽑은 background 100명과 설명 표본 200명을 사용했습니다.
        - 정방향·역방향 permutation path 10개를 평균했습니다.
        - 최대 additivity 오차는 `2.22e-16`으로, 기준확률과 SHAP 합이 최종 예측확률을 재구성합니다.
        - SHAP은 연관성 기반 모델 설명입니다. 상관된 피처는 기여도를 나누어 가질 수 있고 인과효과를 뜻하지 않습니다.
        """
    )
