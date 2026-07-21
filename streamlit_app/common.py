"""Shared v2-only data, model, explanation, and UI helpers."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_raw_data as _load_raw_data
from src.explain_v2 import EnsemblePermutationExplainer
from src.paths import ARTIFACT_DIR, V2_SHAP_DIR
from src.predict_v2 import load_v2_artifact as _load_v2_artifact
from src.predict_v2 import load_v2_metadata as _load_v2_metadata


FEATURE_LABELS = {
    "CreditScore": "신용점수",
    "Geography": "지역",
    "Gender": "성별",
    "Age": "연령",
    "Tenure": "거래기간",
    "Balance": "계좌잔액",
    "NumOfProducts": "이용상품 수",
    "HasCrCard": "신용카드 보유",
    "IsActiveMember": "활성회원 여부",
    "EstimatedSalary": "추정연봉",
}

MODEL_NAME = "v2 · CatBoost + LightGBM + XGBoost 동일가중 앙상블"
POLICY_NAME = "이탈 누락 비용을 3배로 본 관리 정책"


@st.cache_resource
def get_v2_artifact():
    return _load_v2_artifact()


@st.cache_data
def get_v2_metadata() -> dict:
    return _load_v2_metadata()


@st.cache_data
def get_raw_data() -> pd.DataFrame:
    return _load_raw_data()


@st.cache_data
def get_test_customers() -> pd.DataFrame:
    """Reconstruct and verify the one-time sealed Test customer cohort."""

    raw = get_raw_data()
    all_row_ids = np.arange(len(raw), dtype=np.int64)
    _, test_row_ids = train_test_split(
        all_row_ids,
        test_size=0.20,
        stratify=raw["Exited"],
        random_state=42,
    )
    test_row_ids = np.sort(np.asarray(test_row_ids, dtype=np.int64))

    manifest_path = (
        ROOT
        / "notebooks"
        / "modeling_v2"
        / "final_refit_outputs_roc_auc_v2"
        / "sealed_test_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current_hash = hashlib.sha256(test_row_ids.tobytes()).hexdigest()
    if len(test_row_ids) != int(manifest["rows"]):
        raise RuntimeError("sealed Test 고객 수가 평가 manifest와 다릅니다.")
    if current_hash != manifest["test_row_id_sha256"]:
        raise RuntimeError("sealed Test 고객 행 해시가 평가 manifest와 다릅니다.")

    test = raw.iloc[test_row_ids].copy()
    test.insert(0, "_row_id", test_row_ids)
    return test.reset_index(drop=True)


@st.cache_data
def get_test_metrics() -> pd.Series:
    frame = pd.read_csv(ARTIFACT_DIR / "v2_comparison" / "metrics_comparison.csv")
    return frame[frame["모델"].str.startswith("v2")].iloc[0]


@st.cache_data
def get_topk_metrics() -> pd.DataFrame:
    frame = pd.read_csv(ARTIFACT_DIR / "v2_comparison" / "topk_comparison.csv")
    return frame[frame["모델"].str.startswith("v2")].reset_index(drop=True)


@st.cache_data
def get_shap_background() -> pd.DataFrame:
    path = V2_SHAP_DIR / "ensemble_shap_background.csv"
    frame = pd.read_csv(path)
    return frame.drop(columns=["row_id"], errors="ignore")


@st.cache_data
def get_global_shap_importance() -> pd.DataFrame:
    return pd.read_csv(V2_SHAP_DIR / "ensemble_shap_global_importance.csv")


@st.cache_data(show_spinner=False)
def get_scored_customers() -> pd.DataFrame:
    raw = get_test_customers().copy()
    bundle = get_v2_artifact()
    features = list(bundle.feature_names)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "X does not have valid feature names, but "
                "LGBMClassifier was fitted with feature names"
            ),
        )
        probability = np.asarray(
            bundle.predict_probability(raw[features]), dtype=float
        )
    threshold = float(get_v2_metadata()["best_threshold"])

    raw["predicted_probability"] = probability
    raw["management_target"] = probability >= threshold
    raw["risk_percentile"] = (
        pd.Series(probability).rank(method="average", pct=True).to_numpy() * 100
    )
    raw["activity_label"] = np.where(
        raw["IsActiveMember"].eq(1), "활성", "비활성"
    )
    raw["priority_action"] = np.select(
        [
            raw["management_target"]
            & raw["IsActiveMember"].eq(0)
            & raw["Balance"].ge(100_000),
            raw["management_target"] & raw["NumOfProducts"].ge(3),
            raw["management_target"] & raw["IsActiveMember"].eq(0),
            raw["management_target"] & raw["NumOfProducts"].eq(1),
            raw["management_target"],
        ],
        [
            "전담 상담 · 휴면/고액잔액 확인",
            "상품 구성 불편 점검",
            "재활성화 캠페인",
            "니즈 확인 · 관계 확장",
            "선제 이탈 상담",
        ],
        default="정기 모니터링",
    )
    return raw


@st.cache_data(show_spinner=False)
def explain_customer(customer_items: tuple[tuple[str, object], ...]) -> dict:
    customer = dict(customer_items)
    bundle = get_v2_artifact()
    row = pd.DataFrame([customer])[list(bundle.feature_names)]
    explainer = EnsemblePermutationExplainer(
        bundle=bundle,
        background=get_shap_background(),
    )
    result = explainer.explain(row, n_permutations=5, random_state=42)
    frame = result.as_frame(row)
    return {
        "prediction": result.prediction,
        "base_value": result.base_value,
        "additivity_error": result.additivity_error,
        "elapsed_seconds": result.elapsed_seconds,
        "shap": frame,
    }


@st.cache_data(show_spinner=False)
def explain_group(
    group_rows: tuple[tuple[object, ...], ...],
    profile_items: tuple[tuple[str, object], ...],
    population_size: int,
) -> dict:
    """Explain a group's sampled mean v2 probability on the probability scale."""

    bundle = get_v2_artifact()
    features = list(bundle.feature_names)
    group = pd.DataFrame(group_rows, columns=features)
    profile = dict(profile_items)
    explainer = EnsemblePermutationExplainer(
        bundle=bundle,
        background=get_shap_background(),
    )
    result = explainer.explain_group(
        group,
        population_size=population_size,
        n_permutations=5,
        random_state=42,
    )
    frame = result.as_frame(profile)
    return {
        "prediction": result.prediction,
        "base_value": result.base_value,
        "additivity_error": result.additivity_error,
        "elapsed_seconds": result.elapsed_seconds,
        "population_size": result.population_size,
        "sample_size": result.sample_size,
        "shap": frame,
    }


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name)


def format_probability(value: float, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def inject_app_css() -> None:
    st.markdown(
        """
        <style>
          .block-container {max-width: 1160px; padding-top: 2rem; padding-bottom: 4rem;}
          h1, h2, h3 {letter-spacing: -0.025em;}
          [data-testid="stMetric"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,.18);
            border-radius: 14px;
            padding: .9rem 1rem .75rem;
          }
          [data-testid="stMetricLabel"] {font-size: .82rem; opacity: .72;}
          .hero {
            padding: 2.1rem 2.2rem;
            border-radius: 22px;
            background: linear-gradient(135deg, #0f4c46 0%, #16685e 100%);
            color: #fff;
            margin-bottom: 1.35rem;
          }
          .hero-kicker {font-size:.82rem; font-weight:700; opacity:.78; letter-spacing:.06em;}
          .hero h1 {font-size:2rem; margin:.45rem 0 .65rem; color:#fff;}
          .hero p {font-size:1.02rem; line-height:1.65; opacity:.9; margin:0; max-width:760px;}
          .page-kicker {font-size:.8rem; font-weight:750; color:#16806f; letter-spacing:.04em;}
          .page-summary {font-size:.98rem; opacity:.78; line-height:1.6; margin-top:-.35rem;}
          .soft-card {
            border: 1px solid rgba(128,128,128,.18);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            min-height: 132px;
          }
          .soft-card .step {color:#16806f; font-weight:750; font-size:.78rem;}
          .soft-card .title {font-weight:750; font-size:1rem; margin:.35rem 0;}
          .soft-card .body {opacity:.72; font-size:.87rem; line-height:1.5;}
          .policy-box {
            border-left: 4px solid #16806f;
            background: rgba(22,128,111,.08);
            border-radius: 4px 12px 12px 4px;
            padding: .9rem 1rem;
          }
          .action-card {
            border: 1px solid rgba(128,128,128,.2);
            border-radius: 14px;
            padding: 1rem 1.05rem;
            margin-bottom: .65rem;
          }
          .action-card .timing {font-size:.76rem; color:#16806f; font-weight:750;}
          .action-card .action-title {font-weight:750; margin:.2rem 0 .3rem;}
          .action-card .evidence {font-size:.8rem; opacity:.67; margin-top:.4rem;}
          .action-card .hypothesis {font-size:.86rem; margin:.55rem 0 .35rem;}
          .action-card .recommendation {font-size:.9rem; line-height:1.55;}
          .workflow-note {font-size:.82rem; opacity:.68; margin:.1rem 0 .8rem;}
          div[data-testid="stDataFrame"] {border:1px solid rgba(128,128,128,.14); border-radius:12px;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(kicker: str, title: str, summary: str) -> None:
    st.markdown(f'<div class="page-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(
        f'<div class="page-summary">{summary}</div>', unsafe_allow_html=True
    )


def render_workflow(current: int) -> None:
    items = [
        ("pages/6_세그먼트.py", "1. 세그먼트 전략"),
        ("pages/1_개별진단.py", "2. 고객 이탈 진단"),
        ("pages/2_현황.py", "3. 고위험군 관리 대상"),
    ]
    st.markdown(
        '<div class="workflow-note">세그먼트 확인 → 고객 진단 → 관리 대상 선별</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns(3)
    for index, ((path, label), column) in enumerate(zip(items, columns), start=1):
        with column:
            icon = "●" if index == current else "○"
            st.page_link(path, label=f"{icon} {label}", width="stretch")


def _format_feature_value(feature: str, value: object) -> str:
    """Format one customer value for a human-readable SHAP rationale."""

    if feature == "IsActiveMember":
        return "활성" if int(value) == 1 else "비활성"
    if feature == "HasCrCard":
        return "보유" if int(value) == 1 else "미보유"
    if feature in {"Balance", "EstimatedSalary"}:
        return f"{float(value):,.0f}"
    if feature in {"Age", "Tenure", "NumOfProducts", "CreditScore"}:
        return f"{int(value):,}"
    return str(value)


def _driver_action(feature: str, value: object) -> dict:
    """Map a positive local SHAP driver to a reviewable service action."""

    if feature == "IsActiveMember":
        if int(value) == 0:
            return {
                "timing": "상담 · 첫 접점",
                "title": "비활성 원인 확인",
                "hypothesis": "최근 이용 감소나 채널 불편이 이탈 신호와 함께 나타났을 가능성이 있습니다.",
                "description": "최근 이용을 멈춘 이유를 묻고 필요한 알림·혜택·상담 채널을 제안합니다.",
            }
        return {
            "timing": "상담 · 만족도 확인",
            "title": "활성 고객의 숨은 불편 점검",
            "hypothesis": "활동 중이더라도 상품 경험이나 비용에 대한 불만이 남아 있을 수 있습니다.",
            "description": "최근 이용 경험과 불만을 확인하고 해결 가능한 서비스 문제를 기록합니다.",
        }
    if feature == "NumOfProducts":
        if int(value) >= 3:
            return {
                "timing": "상담 · 니즈 점검",
                "title": "상품 포트폴리오 단순화 검토",
                "hypothesis": "여러 상품의 중복 비용이나 관리 복잡성이 부담일 가능성이 있습니다.",
                "description": "실제 이용 상품과 불필요한 중복을 확인하고 고객 동의 아래 구성을 단순화합니다.",
            }
        return {
            "timing": "상담 · 니즈 점검",
            "title": "현재 상품 적합성 확인",
            "hypothesis": "현재 상품 구성이 고객의 금융 니즈를 충분히 충족하지 못할 가능성이 있습니다.",
            "description": "상품 만족도와 미충족 니즈를 확인하되 무리한 교차판매는 피합니다.",
        }
    if feature == "Balance":
        if float(value) >= 100_000:
            return {
                "timing": "보호 · 고가치 관계",
                "title": "고액 잔액 고객 경험 점검",
                "hypothesis": "큰 잔액을 유지하면서 금리·수수료·서비스 기대가 충족되지 않았을 가능성이 있습니다.",
                "description": "금리·수수료·서비스 만족도를 확인하고 필요하면 전담 상담으로 연결합니다.",
            }
        return {
            "timing": "상담 · 주거래 확인",
            "title": "잔액 및 주거래 상태 확인",
            "hypothesis": "잔액 수준이 주거래 이동이나 계좌 활용 변화와 함께 나타났을 가능성이 있습니다.",
            "description": "최근 잔액 변화와 타 금융기관으로의 주거래 이동 여부를 확인합니다.",
        }
    if feature == "Age":
        return {
            "timing": "접점 · 채널 설계",
            "title": "선호 상담 채널 확인",
            "hypothesis": "해당 연령대에서 관찰된 이용 방식의 차이가 예측에 반영됐을 수 있습니다.",
            "description": "연령에 따른 불이익 없이 고객이 선호하는 채널과 상담 시간대를 직접 확인합니다.",
        }
    if feature == "Geography":
        return {
            "timing": "운영 · 지역 경험",
            "title": "지역 서비스 경험 확인",
            "hypothesis": "지역별 지점·디지털 채널 경험 차이가 예측에 반영됐을 수 있습니다.",
            "description": "지역을 차별 기준으로 사용하지 않고 실제 서비스 불편과 접근성만 확인합니다.",
        }
    if feature == "Gender":
        return {
            "timing": "공정성 · 차등 금지",
            "title": "개인 상황 중심으로 재확인",
            "hypothesis": "성별 기여는 집단 차이를 반영할 수 있으며 개인의 이탈 원인으로 단정할 수 없습니다.",
            "description": "성별로 혜택을 달리하지 말고 고객이 직접 말한 필요와 불편을 기준으로 상담합니다.",
        }
    if feature == "Tenure":
        if int(value) <= 2:
            return {
                "timing": "관계 · 초기 정착",
                "title": "초기 이용 경험 점검",
                "hypothesis": "거래 초기의 안내 부족이나 기대 불일치가 남아 있을 가능성이 있습니다.",
                "description": "가입·상품 이용 과정의 불편과 미해결 문의를 확인합니다.",
            }
        if int(value) < 7:
            return {
                "timing": "관계 · 만족도 확인",
                "title": "거래 관계 만족도 점검",
                "hypothesis": "현재 거래기간에 비해 체감 혜택이나 관계 만족도가 낮을 가능성이 있습니다.",
                "description": "주거래 여부와 상품·서비스 만족도를 확인하고 누적된 불편을 기록합니다.",
            }
        return {
            "timing": "관계 · 장기 고객",
            "title": "장기 거래 관계 점검",
            "hypothesis": "장기 이용에 비해 체감 혜택이나 관계 만족도가 낮을 가능성이 있습니다.",
            "description": "장기 이용 만족도와 누적된 불편을 확인하고 필요한 지원을 검토합니다.",
        }
    if feature == "HasCrCard":
        if int(value) == 0:
            return {
                "timing": "상담 · 이용 현황",
                "title": "카드 미이용 이유 확인",
                "hypothesis": "카드 니즈 부재 또는 경쟁 금융사 이용이 관계 약화와 함께 나타났을 수 있습니다.",
                "description": "카드 이용 필요와 경쟁사 이용 여부를 확인하되 가입을 강권하지 않습니다.",
            }
        return {
            "timing": "상담 · 이용 현황",
            "title": "카드 혜택 만족도 확인",
            "hypothesis": "카드를 보유했지만 혜택이나 사용 경험이 기대에 못 미쳤을 가능성이 있습니다.",
            "description": "실제 카드 이용 여부와 혜택 만족도를 확인합니다.",
        }
    if feature == "CreditScore":
        return {
            "timing": "상담 · 금융 니즈",
            "title": "신용 관련 서비스 경험 확인",
            "hypothesis": "신용점수와 결합된 상품 조건이나 금융 니즈가 예측에 반영됐을 수 있습니다.",
            "description": "신용점수만으로 불이익을 주지 않고 상품 조건과 상담 경험의 불편을 확인합니다.",
        }
    if feature == "EstimatedSalary":
        return {
            "timing": "상담 · 니즈 확인",
            "title": "실제 금융 니즈 재확인",
            "hypothesis": "추정연봉은 실제 소득이나 이탈 이유가 아니며 다른 이용 패턴의 대리 신호일 수 있습니다.",
            "description": "추정값으로 고객을 단정하지 말고 필요한 금융 서비스와 부담 요인을 직접 확인합니다.",
        }
    return {
        "timing": "상담 · 원인 확인",
        "title": f"{feature_label(feature)} 관련 경험 확인",
        "hypothesis": "이 입력값이 다른 이용 특성과 결합해 위험 증가 방향으로 작용했을 수 있습니다.",
        "description": "모델 신호를 출발점으로 삼아 고객이 실제로 겪은 불편을 확인합니다.",
    }


def build_action_plan(
    customer: dict,
    probability: float,
    threshold: float,
    shap_frame: pd.DataFrame,
) -> list[dict]:
    """Translate model evidence into reviewable, non-causal retention actions."""

    if probability < threshold:
        return [
            {
                "timing": "모니터링 · 우선 개입 아님",
                "title": "정기 모니터링 유지",
                "hypothesis": (
                    "현재 예측 이탈확률이 운영 기준보다 낮아 즉시 유지 상담이나 "
                    "혜택 제공이 필요한 고객으로 분류되지 않았습니다."
                ),
                "description": (
                    "별도 개입은 보류하고 활동 급감·민원·잔액 변화 같은 새로운 신호가 "
                    "확인되면 다시 진단합니다."
                ),
                "evidence": (
                    f"예측확률 {format_probability(probability)} < "
                    f"운영 기준 {format_probability(threshold)}"
                ),
            }
        ]

    actions: list[dict] = []
    positive = shap_frame[shap_frame["shap_value"] > 0].sort_values(
        "abs_shap", ascending=False
    ).head(3)
    for rank, row in enumerate(positive.itertuples(index=False), start=1):
        feature = str(row.feature)
        value = customer[feature]
        candidate = _driver_action(feature, value)
        candidate["evidence"] = (
            f"위험 증가 요인 {rank}위 · {feature_label(feature)} "
            f"{_format_feature_value(feature, value)} · "
            f"최종 이탈확률 {float(row.shap_value) * 100:+.1f}%p 기여"
        )
        actions.append(candidate)

    while len(actions) < 3:
        actions.append(
            {
                "timing": "모니터링 · 보완",
                "title": "추가 위험 신호 확인",
                "hypothesis": "현재 설명에서는 뚜렷한 양(+)의 SHAP 위험 요인이 세 개 미만입니다.",
                "description": "추가 개입을 단정하지 말고 최근 활동 변화와 상담 이력을 확인합니다.",
                "evidence": (
                    f"예측확률 {format_probability(probability)} "
                    f"{'≥' if probability >= threshold else '<'} 운영 기준 {format_probability(threshold)}"
                ),
            }
        )
    return actions[:3]


def build_group_action_plan(
    profile: dict,
    group_probability: float,
    shap_frame: pd.DataFrame,
    threshold: float | None = None,
) -> list[dict]:
    """Translate aggregate group SHAP evidence into reviewable campaign actions."""

    if threshold is not None and group_probability < threshold:
        return [
            {
                "timing": "모니터링 · 집단 우선 개입 아님",
                "title": "집단 변화 추이 모니터링",
                "hypothesis": (
                    "이 집단의 평균 예측 이탈확률이 운영 기준보다 낮아 집단 전체를 "
                    "즉시 캠페인 대상으로 정할 근거가 충분하지 않습니다."
                ),
                "description": (
                    "집단 일괄 혜택은 보류하고, 집단 안에서 운영 기준을 넘는 고객만 "
                    "개별 진단합니다."
                ),
                "evidence": (
                    f"집단 평균 예측확률 {format_probability(group_probability)} < "
                    f"운영 기준 {format_probability(threshold)}"
                ),
            }
        ]

    actions: list[dict] = []
    positive = shap_frame[shap_frame["shap_value"] > 0].sort_values(
        "abs_shap", ascending=False
    ).head(3)
    for rank, row in enumerate(positive.itertuples(index=False), start=1):
        feature = str(row.feature)
        value = profile[feature]
        candidate = _driver_action(feature, value)
        candidate["evidence"] = (
            f"집단 위험 증가 요인 {rank}위 · {feature_label(feature)} "
            f"대표값 {_format_feature_value(feature, value)} · "
            f"집단 평균 예측위험 {float(row.shap_value) * 100:+.1f}%p 기여"
        )
        candidate["hypothesis"] = (
            f"이 집단에서 {candidate['hypothesis']} 개인별 원인은 다를 수 있습니다."
        )
        candidate["description"] = (
            f"집단 캠페인의 우선 확인 항목으로 설정하고, 실제 상담에서는 "
            f"{candidate['description']}"
        )
        actions.append(candidate)

    while len(actions) < 3:
        actions.append(
            {
                "timing": "모니터링 · 집단 보완",
                "title": "추가 집단 위험 신호 확인",
                "hypothesis": "현재 집단 설명에서는 뚜렷한 양(+)의 SHAP 요인이 세 개 미만입니다.",
                "description": "최근 활동 변화와 상담 이력을 추가로 집계한 뒤 캠페인 가설을 보완합니다.",
                "evidence": f"설명 표본 평균 예측확률 {format_probability(group_probability)}",
            }
        )
    return actions[:3]


def render_action_cards(actions: list[dict]) -> None:
    for action in actions:
        st.markdown(
            f"""
            <div class="action-card">
              <div class="timing">{action['timing']}</div>
              <div class="action-title">{action['title']}</div>
              <div class="evidence"><b>예측 근거</b> · {action['evidence']}</div>
              <div class="hypothesis"><b>확인 가설</b> · {action['hypothesis']}</div>
              <div class="recommendation"><b>권장 액션</b> · {action['description']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
