"""Concise model card and analysis journey for the fixed v2 model."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from common import ARTIFACT_DIR, get_raw_data, get_test_metrics, page_header
from src.paths import V2_SCRIPTS_DIR


page_header(
    "ANALYSIS JOURNEY · MODEL CARD",
    "목적에 맞는 모델을 어떻게 만들었는가",
    "분석 과정은 서비스의 메인 기능과 분리하되, 결과를 신뢰할 수 있도록 핵심 선택과 누수 방지 원칙을 남겼습니다.",
)

raw = get_raw_data()
metrics = get_test_metrics()

st.markdown("#### 분석 목적")
st.markdown(
    "**이탈 여부만 맞히는 것**이 아니라, 고객을 위험 순서로 정렬하고 제한된 상담 자원으로 실제 이탈 고객을 더 많이 포착하며 "
    "고객별 판단 근거를 설명하는 것이 목적입니다. 그래서 ROC-AUC를 주 지표로, PR-AUC·Brier·Recall을 보조 지표로 사용했습니다."
)

with st.expander("1. 데이터 명세와 최종 피처", expanded=True):
    d1, d2, d3 = st.columns(3)
    d1.metric("전체 행", f"{len(raw):,}")
    d2.metric("Exited 비율", f"{raw['Exited'].mean():.1%}")
    d3.metric("최종 입력 피처", "10개")
    st.markdown(
        "- Kaggle Playground 은행 고객 이탈 합성 데이터이며 실제 은행 운영 데이터가 아닙니다.\n"
        "- 식별자인 `id`, `CustomerId`와 고카디널리티 문자열 `Surname`은 최종 입력에서 제외했습니다.\n"
        "- 최종 피처: 신용점수, 지역, 성별, 연령, 거래기간, 잔액, 상품 수, 카드 보유, 활성회원, 추정연봉\n"
        "- 비율·구간·상호작용 피처와 규제 기반 변수 선택을 반복 검증했지만 ROC-AUC 개선이 재현되지 않아 원본 10개를 채택했습니다."
    )

with st.expander("2. Train·Validation·Test 분리와 누수 방지"):
    st.markdown(
        """
        1. 원본의 20%를 stratified sealed Test로 먼저 분리했습니다.
        2. Development 80%를 model-selection 105,621행, calibration 13,203행, threshold-validation 13,203행으로 고정했습니다.
        3. 모델·피처·하이퍼파라미터·앙상블은 model-selection 내부 CV에서만 선택했습니다.
        4. 보정은 calibration partition 내부 cross-fitting으로 비교했습니다.
        5. threshold는 별도 threshold-validation에서 정했습니다.
        6. 모든 선택을 고정한 뒤 Test 33,007행을 한 번 평가했습니다.

        모든 전처리기는 fold의 train 부분에서만 적합했고, Test 결과는 피처·모델·파라미터 재선택에 사용하지 않았습니다.
        """
    )

with st.expander("3. Baseline 7개 모델과 후보 3개 선정"):
    baseline = pd.read_csv(ARTIFACT_DIR / "v2_own" / "01_baseline_cv_summary.csv")
    baseline = baseline.sort_values("roc_auc", ascending=False)
    figure = px.bar(
        baseline.sort_values("roc_auc"),
        x="roc_auc",
        y="model",
        orientation="h",
        color="roc_auc",
        color_continuous_scale=["#c8dcda", "#16685e"],
        labels={"roc_auc": "5-fold CV ROC-AUC", "model": ""},
    )
    figure.update_layout(height=360, coloraxis_showscale=False, margin=dict(t=5))
    st.plotly_chart(figure, width="stretch")
    top3 = baseline.head(3)["model"].tolist()
    st.write(
        f"상위 후보는 **{', '.join(top3)}**였습니다. 선형·거리·단일 트리 계열보다 부스팅 3종이 일관되게 우수해 다음 단계로 진출했습니다."
    )

with st.expander("4. Optuna 튜닝과 앙상블"):
    tuned = pd.read_csv(ARTIFACT_DIR / "v2_own" / "05_tuned_model_cv_summary.csv")
    tuned = tuned[tuned["version"].eq("tuned")]
    st.dataframe(
        tuned[["model", "roc_auc", "pr_auc", "f1", "roc_auc_delta"]]
        .rename(
            columns={
                "model": "모델",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "f1": "F1",
                "roc_auc_delta": "ROC-AUC 개선",
            }
        )
        .style.format(
            {"ROC-AUC": "{:.5f}", "PR-AUC": "{:.5f}", "F1": "{:.4f}", "ROC-AUC 개선": "{:+.5f}"}
        ),
        width="stretch",
        hide_index=True,
    )
    st.markdown(
        "후보별 Optuna 탐색 후 2×5 repeated Stratified CV로 확률 앙상블을 비교했습니다. "
        "가중치 최적점과 동일가중의 차이가 사실상 없어서 과적합 위험이 낮고 재현하기 쉬운 **1/3 동일가중**을 채택했습니다."
    )

with st.expander("5. 보정·threshold·최종 Test"):
    st.markdown(
        "- Raw·Platt·Isotonic 비교에서 별도 보정이 Brier와 guardrail을 함께 개선하지 못해 raw 확률을 유지했습니다.\n"
        "- 독립 threshold-validation에서 이탈 누락 비용을 오탐 비용의 3배로 둔 운영 기준을 채택했습니다.\n"
        f"- 최종 Test: ROC-AUC **{metrics['ROC-AUC']:.4f}**, PR-AUC **{metrics['PR-AUC']:.4f}**, Brier **{metrics['Brier']:.4f}**"
    )
    manifest_path = V2_SCRIPTS_DIR / "final_refit_outputs_roc_auc_v2" / "final_refit_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    st.code(
        f"model: final v2 ensemble\nartifact sha256: {manifest['final_artifact_sha256']}\nfeatures: {len(manifest['feature_names'])}\ncalibration: {manifest['calibration_method']}",
        language="text",
    )

st.warning(
    "현재 Test는 이미 개봉되었습니다. 앞으로 SHAP·화면·운영 로직은 개선할 수 있지만, "
    "기존 Test 수치를 보면서 모델·피처·파라미터를 다시 선택하면 안 됩니다. 추가 성능 개선 주장은 새 데이터로 확인해야 합니다."
)
