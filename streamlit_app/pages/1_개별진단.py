"""Step 2 — find a sealed-Test customer, explain risk, and suggest actions."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import (
    build_action_plan,
    build_group_action_plan,
    explain_customer,
    explain_group,
    feature_label,
    format_probability,
    get_raw_data,
    get_scored_customers,
    get_v2_artifact,
    get_v2_metadata,
    page_header,
    render_action_cards,
    render_workflow,
)


AGE_BANDS = ["18–29세", "30–39세", "40–49세", "50–59세", "60세 이상"]
GENDER_OPTIONS = [("Female", "여성"), ("Male", "남성")]
GEOGRAPHY_OPTIONS = [("France", "프랑스"), ("Germany", "독일"), ("Spain", "스페인")]
PRODUCT_OPTIONS = [(1, "1개"), (2, "2개"), (3, "3개"), (4, "4개")]
ACTIVITY_OPTIONS = [(1, "활성"), (0, "비활성")]


def _option_key(prefix: str, index: int) -> str:
    return f"segment_filter_{prefix}_{index}"


def _all_key(prefix: str) -> str:
    return f"segment_filter_{prefix}_all"


def _on_all_change(prefix: str, option_count: int) -> None:
    all_key = _all_key(prefix)
    if st.session_state.get(all_key, False):
        for index in range(option_count):
            st.session_state[_option_key(prefix, index)] = False
    elif not any(
        st.session_state.get(_option_key(prefix, index), False)
        for index in range(option_count)
    ):
        # A row must always mean either '전체' or one or more classes.
        st.session_state[all_key] = True


def _on_option_change(prefix: str, option_count: int) -> None:
    any_selected = any(
        st.session_state.get(_option_key(prefix, index), False)
        for index in range(option_count)
    )
    st.session_state[_all_key(prefix)] = not any_selected


def _reset_segment_filters() -> None:
    """Reset every row to its explicit '전체' state."""

    for key in list(st.session_state):
        if key.startswith("segment_filter_"):
            st.session_state[key] = key.endswith("_all")
        elif key.startswith("saved_segment_filter_"):
            del st.session_state[key]


def _render_checkbox_group(
    label: str,
    prefix: str,
    options: list[tuple[object, str]],
) -> list[object]:
    """Render one ecommerce-style multi-check row and return selected values."""

    all_key = _all_key(prefix)
    option_keys = [_option_key(prefix, index) for index in range(len(options))]
    if all_key not in st.session_state:
        saved = st.session_state.get(f"saved_segment_filter_{prefix}")
        if saved is None:
            st.session_state[all_key] = True
            for key in option_keys:
                st.session_state[key] = False
        else:
            st.session_state[all_key] = bool(saved["all"])
            for key, checked in zip(option_keys, saved["options"]):
                st.session_state[key] = bool(checked)

    label_col, option_col = st.columns([1.25, 5.75], vertical_alignment="center")
    with label_col:
        st.markdown(f"**{label}**")
    with option_col:
        option_count = len(options) + 1
        layout_columns = st.columns(6)
        columns = layout_columns[:option_count]
        with columns[0]:
            st.checkbox(
                "전체",
                key=all_key,
                on_change=_on_all_change,
                args=(prefix, len(options)),
                help="개별 항목을 선택하지 않으면 이 행의 전체 클래스가 포함됩니다.",
            )
        for index, (_, display) in enumerate(options):
            with columns[index + 1]:
                st.checkbox(
                    display,
                    key=option_keys[index],
                    on_change=_on_option_change,
                    args=(prefix, len(options)),
                )

    selected = [
        value
        for index, (value, _) in enumerate(options)
        if st.session_state.get(option_keys[index], False)
    ]
    st.session_state[f"saved_segment_filter_{prefix}"] = {
        "all": bool(st.session_state.get(all_key, False)),
        "options": [
            bool(st.session_state.get(option_key, False))
            for option_key in option_keys
        ],
    }
    if st.session_state.get(all_key, False):
        return [value for value, _ in options]
    return selected


def _customer_payload(row: pd.Series, feature_names: list[str]) -> dict:
    return {feature: row[feature] for feature in feature_names}


def _customer_info_frame(row: pd.Series) -> pd.DataFrame:
    """Return all v2 input features as a readable two-column customer profile."""

    values = {
        "신용점수": f"{int(row['CreditScore']):,}",
        "지역": {"France": "프랑스", "Germany": "독일", "Spain": "스페인"}.get(
            row["Geography"], row["Geography"]
        ),
        "성별": "여성" if row["Gender"] == "Female" else "남성",
        "연령": f"{int(row['Age'])}세",
        "거래기간": f"{int(row['Tenure'])}년",
        "계좌잔액": f"{float(row['Balance']):,.0f}",
        "이용상품 수": f"{int(row['NumOfProducts'])}개",
        "신용카드 보유": "보유" if int(row["HasCrCard"]) == 1 else "미보유",
        "활성회원 여부": "활성" if int(row["IsActiveMember"]) == 1 else "비활성",
        "추정연봉": f"{float(row['EstimatedSalary']):,.0f}",
    }
    return pd.DataFrame({"항목": values.keys(), "값": values.values()})


def _customer_list_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Build one consistent, exportable customer list for the diagnosis screen."""

    output = frame.copy()
    output["성별"] = output["Gender"].map({"Female": "여성", "Male": "남성"})
    output["지역"] = output["Geography"].map(
        {"France": "프랑스", "Germany": "독일", "Spain": "스페인"}
    )
    output["활성회원 여부"] = output["IsActiveMember"].map(
        {1: "활성", 0: "비활성"}
    )
    output["실제 결과"] = output["Exited"].map({1: "이탈", 0: "유지"})
    output["예측 이탈확률"] = output["predicted_probability"] * 100
    return output[
        [
            "id",
            "age_band",
            "Age",
            "성별",
            "지역",
            "NumOfProducts",
            "활성회원 여부",
            "예측 이탈확률",
            "실제 결과",
        ]
    ].rename(
        columns={
            "id": "고객 ID",
            "age_band": "연령대",
            "Age": "연령",
            "NumOfProducts": "이용상품 수",
        }
    )


def _open_existing_customer(customer_id: int, customer: dict) -> None:
    """Move from a selected list row to the personal diagnosis without losing filters."""

    st.session_state["diagnosis_customer_id"] = int(customer_id)
    st.session_state["diagnosis_customer_id_input"] = str(int(customer_id))
    st.session_state["diagnosis_selection_mode"] = "개인"
    st.session_state["diagnosis_lookup_error"] = ""
    st.session_state["diagnosis_request"] = {
        "mode": "existing",
        "customer_id": int(customer_id),
        "customer": customer,
    }


def _group_profile(frame: pd.DataFrame, feature_names: list[str]) -> dict:
    """Create readable median/mode values for aggregate SHAP action labels."""

    profile: dict[str, object] = {}
    integer_features = {
        "CreditScore",
        "Age",
        "Tenure",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
    }
    for feature in feature_names:
        if feature in {"Geography", "Gender"}:
            profile[feature] = frame[feature].mode().iloc[0]
        elif feature in integer_features:
            profile[feature] = int(round(float(frame[feature].median())))
        else:
            profile[feature] = float(frame[feature].median())
    return profile


def _representative_group_sample(
    frame: pd.DataFrame,
    feature_names: list[str],
    max_rows: int = 500,
) -> pd.DataFrame:
    """Select deterministic probability-quantile representatives of a group."""

    ordered = frame.sort_values("predicted_probability", kind="mergesort")
    if len(ordered) <= max_rows:
        return ordered[feature_names].reset_index(drop=True)
    positions = np.floor(
        (np.arange(max_rows, dtype=float) + 0.5) * len(ordered) / max_rows
    ).astype(int)
    return ordered.iloc[positions][feature_names].reset_index(drop=True)


page_header(
    "CUSTOMER WORKFLOW · STEP 2",
    "집단·개인·신규 고객을 목적에 맞게 진단합니다",
    "집단 조건으로 고객을 탐색하거나, 기존 고객 ID 또는 신규 고객 정보를 입력해 v2 이탈확률·permutation SHAP·권장 액션을 확인합니다.",
)
render_workflow(2)

raw = get_raw_data()
scored = get_scored_customers()
bundle = get_v2_artifact()
metadata = get_v2_metadata()
threshold = float(metadata["best_threshold"])
features = list(bundle.feature_names)

selection_options = [
    "집단",
    "개인",
    "신규",
]
default_mode = 1 if "diagnosis_customer_id" in st.session_state else 0
mode_aliases = {
    "구간으로 간편 선택": "집단",
    "고객 ID로 불러오기": "개인",
    "새 고객 직접 입력": "신규",
}
stored_mode = st.session_state.get("diagnosis_selection_mode")
if stored_mode in mode_aliases:
    st.session_state["diagnosis_selection_mode"] = mode_aliases[stored_mode]
elif stored_mode is not None and stored_mode not in selection_options:
    del st.session_state["diagnosis_selection_mode"]
selection_mode = st.radio(
    "진단 대상",
    selection_options,
    index=default_mode,
    horizontal=True,
    key="diagnosis_selection_mode",
)

request = st.session_state.get("diagnosis_request")
selected_customer_id = None
group_signature = None

if selection_mode == "집단":
    st.markdown("#### 집단 진단")
    st.caption(
        "조건 조합으로 집단을 정의하고, 구성 고객 목록을 확인한 뒤 집단 평균 SHAP과 권장 액션을 확인합니다. "
        "목록은 학습에 사용하지 않은 sealed Test 33,007명만 대상으로 합니다."
    )

    finder = scored.copy()
    finder["age_band"] = pd.cut(
        finder["Age"],
        bins=[17, 29, 39, 49, 59, 93],
        labels=AGE_BANDS,
    ).astype(str)

    st.markdown("##### 1. 집단 조건 선택")
    with st.container(border=True):
        selected_age = _render_checkbox_group(
            "연령대", "age", [(value, value) for value in AGE_BANDS]
        )
        selected_gender = _render_checkbox_group(
            "성별", "gender", GENDER_OPTIONS
        )
        selected_geography = _render_checkbox_group(
            "지역", "geography", GEOGRAPHY_OPTIONS
        )
        selected_products = _render_checkbox_group(
            "이용상품 수", "products", PRODUCT_OPTIONS
        )
        selected_activity = _render_checkbox_group(
            "활성회원 여부", "activity", ACTIVITY_OPTIONS
        )
        st.button(
            "선택 초기화",
            on_click=_reset_segment_filters,
            help="모든 행을 전체로 되돌립니다.",
        )

    group_signature = (
        tuple(selected_age),
        tuple(selected_gender),
        tuple(selected_geography),
        tuple(selected_products),
        tuple(selected_activity),
    )

    filtered = finder[
        finder["age_band"].isin(selected_age)
        & finder["Gender"].isin(selected_gender)
        & finder["Geography"].isin(selected_geography)
        & finder["NumOfProducts"].isin(selected_products)
        & finder["IsActiveMember"].isin(selected_activity)
    ].copy()

    st.markdown("##### 2. 집단에 속하는 고객 목록")
    f1, f2, f3 = st.columns(3)
    f1.metric("조건 일치 고객", f"{len(filtered):,}명")
    f2.metric(
        "우선 관리 대상",
        f"{int(filtered['management_target'].sum()):,}명",
        format_probability(filtered["management_target"].mean())
        if len(filtered)
        else "0.0%",
    )
    f3.metric(
        "검증용 실제 이탈",
        f"{int(filtered['Exited'].sum()):,}명",
        format_probability(filtered["Exited"].mean()) if len(filtered) else "0.0%",
        help="Exited는 모델 입력이 아니라 sealed Test에서만 확인하는 정답입니다.",
    )

    sort_columns = {
        "예측 이탈확률": "predicted_probability",
        "연령": "Age",
        "성별": "Gender",
        "지역": "Geography",
        "이용상품 수": "NumOfProducts",
        "활성회원 여부": "IsActiveMember",
        "고객 ID": "id",
    }
    sort_left, sort_middle, sort_right = st.columns([1.5, 1, 1])
    with sort_left:
        sort_label = st.selectbox("정렬 기준", list(sort_columns))
    with sort_middle:
        descending = st.toggle("내림차순", value=True)
    with sort_right:
        row_count = st.selectbox("표시 인원", [20, 50, 100, 200], index=1)

    filtered = filtered.sort_values(
        sort_columns[sort_label],
        ascending=not descending,
        kind="mergesort",
    )

    if filtered.empty:
        st.info("현재 조합에 해당하는 Test 고객이 없습니다. 조건을 하나 이상 넓혀주세요.")
    else:
        full_display = _customer_list_frame(filtered)
        display = full_display.head(row_count)
        table_event = st.dataframe(
            display,
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="group_customer_table",
            column_config={
                "예측 이탈확률": st.column_config.ProgressColumn(
                    "예측 이탈확률",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                )
            },
        )
        st.caption(
            "행을 선택하면 해당 고객의 개인 진단으로 바로 이동할 수 있습니다. 실제 결과는 검증용이며 모델 입력에는 사용되지 않습니다."
        )
        export_col, customer_col = st.columns(2)
        with export_col:
            st.download_button(
                f"전체 {len(full_display):,}명 CSV 다운로드",
                data=full_display.to_csv(index=False).encode("utf-8-sig"),
                file_name="v2_group_customers.csv",
                mime="text/csv",
                width="stretch",
            )
        selected_rows = list(table_event.selection.rows)
        if selected_rows:
            selected_id = int(display.iloc[selected_rows[0]]["고객 ID"])
            selected_row = filtered[filtered["id"].eq(selected_id)].iloc[0]
            selected_payload = _customer_payload(selected_row, features)
        else:
            selected_id = None
            selected_payload = None
        with customer_col:
            st.button(
                "선택 고객 개인 진단",
                disabled=selected_id is None,
                on_click=_open_existing_customer,
                args=(selected_id, selected_payload),
                width="stretch",
            )
        if st.button(
            "이 집단 진단 및 권장 액션 보기",
            type="primary",
            width="stretch",
        ):
            profile = _group_profile(filtered, features)
            sample = _representative_group_sample(filtered, features)
            st.session_state["diagnosis_request"] = {
                "mode": "group",
                "filter_signature": group_signature,
                "group_rows": tuple(sample.itertuples(index=False, name=None)),
                "profile": tuple((feature, profile[feature]) for feature in features),
                "population_size": len(filtered),
                "mean_probability": float(filtered["predicted_probability"].mean()),
                "management_rate": float(filtered["management_target"].mean()),
                "actual_churn_rate": float(filtered["Exited"].mean()),
            }
            request = st.session_state["diagnosis_request"]

elif selection_mode == "개인":
    st.markdown("#### 개인 고객 진단")
    st.caption("기존 고객 ID를 입력해 고객 정보를 확인한 뒤 진단과 권장 액션을 조회합니다.")
    st.markdown("##### 1. 고객 ID 입력")
    if "diagnosis_customer_id_input" not in st.session_state:
        st.session_state["diagnosis_customer_id_input"] = str(
            st.session_state.get("diagnosis_customer_id", "")
        )
    with st.form("existing_customer_lookup"):
        st.text_input(
            "sealed Test 고객 ID",
            key="diagnosis_customer_id_input",
            placeholder="예: 54684",
        )
        lookup_submitted = st.form_submit_button(
            "고객 조회",
            type="primary",
            width="stretch",
        )

    if lookup_submitted:
        lookup_value = st.session_state["diagnosis_customer_id_input"].strip()
        try:
            lookup_customer_id = int(lookup_value)
        except ValueError:
            lookup_customer_id = None
        lookup_match = (
            scored[scored["id"].eq(lookup_customer_id)]
            if lookup_customer_id is not None
            else scored.iloc[0:0]
        )
        if lookup_match.empty:
            st.session_state["diagnosis_lookup_error"] = (
                "sealed Test에 포함된 고객 ID가 아닙니다. 숫자로 된 고객 ID를 다시 확인해주세요."
            )
        else:
            selected_customer_id = int(lookup_customer_id)
            st.session_state["diagnosis_customer_id"] = selected_customer_id
            st.session_state["diagnosis_lookup_error"] = ""

    lookup_error = st.session_state.get("diagnosis_lookup_error", "")
    if lookup_error:
        st.error(lookup_error)

    selected_customer_id = st.session_state.get("diagnosis_customer_id")
    match = (
        scored[scored["id"].eq(int(selected_customer_id))]
        if selected_customer_id is not None
        else scored.iloc[0:0]
    )
    if not match.empty:
        selected_row = match.iloc[0]
        st.markdown("##### 2. 고객 정보")
        st.dataframe(
            _customer_info_frame(selected_row),
            width="stretch",
            hide_index=True,
        )
        if st.button(
            "개인 고객 진단 및 권장 액션 보기",
            type="primary",
            width="stretch",
        ):
            st.session_state["diagnosis_customer_id"] = selected_customer_id
            st.session_state["diagnosis_request"] = {
                "mode": "existing",
                "customer_id": selected_customer_id,
                "customer": _customer_payload(selected_row, features),
            }
            request = st.session_state["diagnosis_request"]

else:
    st.markdown("#### 신규 고객 진단")
    st.caption("신규 고객의 10개 모델 입력 정보를 작성해 예상 이탈위험과 권장 액션을 확인합니다.")
    st.markdown("##### 1. 신규 고객 정보 입력")
    defaults = {
        feature: raw[feature].median()
        for feature in features
        if feature not in ["Geography", "Gender"]
    }
    defaults.update(
        {
            "Geography": raw["Geography"].mode().iloc[0],
            "Gender": raw["Gender"].mode().iloc[0],
        }
    )
    geography_options = sorted(raw["Geography"].dropna().unique().tolist())
    gender_options = sorted(raw["Gender"].dropna().unique().tolist())

    scenario_presets = {
        "general": {
            "Age": int(defaults["Age"]), "Gender": defaults["Gender"],
            "Geography": defaults["Geography"], "CreditScore": int(defaults["CreditScore"]),
            "Balance": float(defaults["Balance"]), "EstimatedSalary": float(defaults["EstimatedSalary"]),
            "Tenure": int(defaults["Tenure"]), "NumOfProducts": int(defaults["NumOfProducts"]),
            "HasCrCard": int(defaults["HasCrCard"]), "IsActiveMember": int(defaults["IsActiveMember"]),
        },
        "stable": {
            "Age": 35, "Gender": "Male", "Geography": "France", "CreditScore": 760,
            "Balance": 90000.0, "EstimatedSalary": 100000.0, "Tenure": 7,
            "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1,
        },
        "attention": {
            "Age": 52, "Gender": "Female", "Geography": "Germany", "CreditScore": 590,
            "Balance": 125000.0, "EstimatedSalary": 85000.0, "Tenure": 2,
            "NumOfProducts": 1, "HasCrCard": 0, "IsActiveMember": 0,
        },
    }
    scenario_labels = {
        "general": "\uc77c\ubc18 \uace0\uac1d",
        "stable": "\uc548\uc815 \uace0\uac1d",
        "attention": "\uc774\ud0c8 \uc8fc\uc758 \uace0\uac1d",
        "manual": "\uc9c1\uc811 \uc785\ub825",
    }
    scenario = st.radio(
        "\u26a1 \ube60\ub978 \uc2dc\ub098\ub9ac\uc624",
        list(scenario_labels),
        format_func=scenario_labels.get,
        horizontal=True,
        key="manual_customer_scenario",
        help="\uc2dc\ub098\ub9ac\uc624\ub97c \uc120\ud0dd\ud55c \ub4a4 \uc6d0\ud558\ub294 \uac12\uc744 \uc9c1\uc811 \uc218\uc815\ud560 \uc218 \uc788\uc2b5\ub2c8\ub2e4.",
    )
    if st.session_state.get("manual_customer_scenario_applied") != scenario:
        if scenario in scenario_presets:
            for feature, value in scenario_presets[scenario].items():
                st.session_state[f"manual_{feature}"] = value
        st.session_state["manual_customer_scenario_applied"] = scenario

    input_panel, guide_panel = st.columns([1.8, 1], gap="medium")
    with input_panel:
        with st.form("manual_v2_customer_diagnosis"):
            st.markdown(
                '<div class="manual-section-title"><span class="manual-section-icon">&#9817;</span>\uc2e0\uaddc \uace0\uac1d \uc815\ubcf4 \uc785\ub825</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="manual-row-label">\uae30\ubcf8 \uc815\ubcf4</div>', unsafe_allow_html=True)
            basic_1, basic_2, basic_3, basic_4 = st.columns(4)
            with basic_1:
                age = st.number_input("\uc5f0\ub839", 18, 92, key="manual_Age")
            with basic_2:
                gender = st.selectbox("\uc131\ubcc4", gender_options, key="manual_Gender")
            with basic_3:
                geography = st.selectbox("\uc9c0\uc5ed", geography_options, key="manual_Geography")
            with basic_4:
                credit_score = st.number_input("\uc2e0\uc6a9\uc810\uc218", 350, 850, key="manual_CreditScore")

            st.markdown('<div class="manual-row-label">\uae08\uc735 \ud604\ud669</div>', unsafe_allow_html=True)
            finance_1, finance_2 = st.columns(2)
            with finance_1:
                balance = st.number_input(
                    "\uacc4\uc88c\uc794\uc561", 0.0, 250_000.0, step=1_000.0, key="manual_Balance"
                )
            with finance_2:
                salary = st.number_input(
                    "\ucd94\uc815\uc5f0\ubd09", 0.0, 250_000.0, step=1_000.0,
                    key="manual_EstimatedSalary",
                )

            st.markdown('<div class="manual-row-label">\uac70\ub798 \uad00\uacc4</div>', unsafe_allow_html=True)
            relation_1, relation_2, relation_3, relation_4 = st.columns(4)
            with relation_1:
                tenure = st.number_input("\uac70\ub798\uae30\uac04(\ub144)", 0, 10, key="manual_Tenure")
            with relation_2:
                num_products = st.selectbox(
                    "\uc774\uc6a9\uc0c1\ud488 \uc218", [1, 2, 3, 4], key="manual_NumOfProducts"
                )
            with relation_3:
                has_card = st.selectbox(
                    "\uc2e0\uc6a9\uce74\ub4dc \ubcf4\uc720", [1, 0],
                    format_func=lambda value: "\ubcf4\uc720" if value else "\ubbf8\ubcf4\uc720",
                    key="manual_HasCrCard",
                )
            with relation_4:
                is_active = st.selectbox(
                    "\ud65c\uc131\ud68c\uc6d0 \uc5ec\ubd80", [1, 0],
                    format_func=lambda value: "\ud65c\uc131" if value else "\ube44\ud65c\uc131",
                    key="manual_IsActiveMember",
                )

            geography_label = {
                "France": "\ud504\ub791\uc2a4", "Germany": "\ub3c5\uc77c", "Spain": "\uc2a4\ud398\uc778"
            }.get(geography, geography)
            gender_label = "\uc5ec\uc131" if gender == "Female" else "\ub0a8\uc131"
            active_member_label = "\ud65c\uc131 \ud68c\uc6d0" if is_active else "\ube44\ud65c\uc131 \ud68c\uc6d0"
            st.markdown(
                f'<div class="manual-summary">{int(age)}\uc138 &nbsp;&middot;&nbsp; '
                f'{gender_label} &nbsp;&middot;&nbsp; '
                f'{geography_label} &nbsp;&middot;&nbsp; \uc2e0\uc6a9\uc810\uc218 {int(credit_score)} '
                f'&nbsp;&middot;&nbsp; \uc0c1\ud488 {int(num_products)}\uac1c &nbsp;&middot;&nbsp; '
                f'{active_member_label}</div>',
                unsafe_allow_html=True,
            )
            submitted = st.form_submit_button(
                "\uc774\ud0c8 \uc704\ud5d8 \ubd84\uc11d \ubc0f \uad8c\uc7a5 \uc561\uc158 \ubcf4\uae30  \u2192",
                type="primary",
                width="stretch",
            )

    with guide_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="manual-section-title"><span class="manual-section-icon">&#9635;</span>\uc785\ub825 \uac00\uc774\ub4dc</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="guide-card"><strong>\uc2e0\uc6a9\uc810\uc218</strong> — \ub192\uc744\uc218\ub85d \uc77c\ubc18\uc801\uc73c\ub85c \uc2e0\uc6a9 \uc0c1\ud0dc\uac00 \uc591\ud638\ud569\ub2c8\ub2e4.</div>', unsafe_allow_html=True)
            st.markdown('<div class="guide-card"><strong>\ud65c\uc131 \ud68c\uc6d0</strong> — \ucd5c\uadfc \uac70\ub798 \ud65c\ub3d9 \uc5ec\ubd80\ub97c \uc758\ubbf8\ud569\ub2c8\ub2e4.</div>', unsafe_allow_html=True)
            st.markdown('<div class="guide-card"><strong>\uc774\uc6a9\uc0c1\ud488 \uc218</strong> — \uc608\uae08·\uce74\ub4dc \ub4f1 \uc774\uc6a9 \uc911\uc778 \uc0c1\ud488 \uc218\uc785\ub2c8\ub2e4.</div>', unsafe_allow_html=True)
            st.markdown('<div class="guide-card"><strong>\uc785\ub825 \ubc94\uc704</strong> — \ubaa8\ub378 \ud559\uc2b5 \ub370\uc774\ud130 \ubc94\uc704 \uc548\uc5d0\uc11c \uc124\uc815\ub429\ub2c8\ub2e4.</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="model-guide"><span class="model-guide-badge">v2</span>'
                f'\uc559\uc0c1\ube14 &nbsp;&middot;&nbsp; \uc6b4\uc601 \uae30\uc900 {format_probability(threshold)}</div>',
                unsafe_allow_html=True,
            )

    if submitted:
        st.session_state["diagnosis_request"] = {
            "mode": "manual",
            "customer_id": None,
            "customer": {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_products,
                "HasCrCard": has_card,
                "IsActiveMember": is_active,
                "EstimatedSalary": salary,
            },
        }
        request = st.session_state["diagnosis_request"]

expected_mode = {
    "집단": "group",
    "개인": "existing",
    "신규": "manual",
}[selection_mode]
request_matches_screen = request is not None and request.get("mode") == expected_mode
if expected_mode == "group" and request_matches_screen:
    request_matches_screen = request.get("filter_signature") == group_signature
elif expected_mode == "existing" and request_matches_screen:
    request_matches_screen = int(request.get("customer_id", -1)) == selected_customer_id

if not request_matches_screen:
    if expected_mode == "group":
        st.info("집단 조건을 확인한 뒤 집단 진단 및 권장 액션 버튼을 눌러주세요.")
    else:
        st.info("고객을 선택하거나 정보를 입력한 뒤 진단 및 권장 액션 버튼을 눌러주세요.")
    st.stop()

if expected_mode == "group":
    with st.spinner("집단 평균 확률에 대한 앙상블 permutation SHAP을 계산하고 있습니다."):
        group_explanation = explain_group(
            request["group_rows"],
            request["profile"],
            int(request["population_size"]),
        )

    group_shap = group_explanation["shap"].copy()
    group_shap["label"] = group_shap["feature"].map(feature_label)
    profile = dict(request["profile"])

    st.divider()
    st.markdown("### 3. 집단 진단 및 권장 액션")
    g1, g2, g3 = st.columns(3)
    g1.metric(
        "집단 평균 예측 이탈확률",
        format_probability(float(request["mean_probability"])),
    )
    g2.metric(
        "우선 관리 대상 비율",
        format_probability(float(request["management_rate"])),
    )
    g3.metric(
        "검증용 실제 이탈률",
        format_probability(float(request["actual_churn_rate"])),
        help="Exited는 SHAP이나 예측 입력에 사용하지 않은 sealed Test 정답입니다.",
    )
    st.caption(
        f"집단 {int(request['population_size']):,}명 중 고정 표본 "
        f"{int(group_explanation['sample_size']):,}명의 평균 예측확률을 설명합니다. "
        f"SHAP 기준확률 {format_probability(group_explanation['base_value'])} · "
        f"설명 표본 평균 {format_probability(group_explanation['prediction'])} · "
        f"재구성 오차 {group_explanation['additivity_error']:.2e}"
    )

    st.markdown("#### 이 집단의 주요 위험·완화 요인")
    group_top = group_shap.head(7).sort_values("shap_value")
    group_top["기여도(%p)"] = group_top["shap_value"] * 100
    group_top["방향"] = group_top["shap_value"].map(
        lambda value: "위험 증가" if value > 0 else "위험 감소"
    )
    group_figure = px.bar(
        group_top,
        x="기여도(%p)",
        y="label",
        orientation="h",
        color="방향",
        color_discrete_map={"위험 증가": "#d95d52", "위험 감소": "#2f8f78"},
        labels={"label": "", "기여도(%p)": "집단 평균 이탈확률 기여(%p)"},
    )
    group_figure.update_layout(height=370, margin=dict(l=0, r=10, t=5, b=5))
    st.plotly_chart(group_figure, width="stretch")

    group_probability = float(group_explanation["prediction"])
    if group_probability >= threshold:
        st.markdown("#### 집단 SHAP에 따른 권장 액션")
        st.caption(
            "위험 증가 방향의 집단 SHAP 상위 3개를 캠페인 가설로 번역했습니다. "
            "집단 SHAP은 평균적인 예측 근거이며 모든 구성원의 개인 원인이나 개입 효과를 의미하지 않습니다."
        )
    else:
        st.markdown("#### 집단 관리 제안")
        st.caption(
            "집단 평균 예측확률이 운영 기준보다 낮아 Top 3 유지 캠페인 대신 모니터링 원칙을 제시합니다."
        )
    render_action_cards(
        build_group_action_plan(
            profile=profile,
            group_probability=group_probability,
            shap_frame=group_shap,
            threshold=threshold,
        )
    )
    st.warning(
        "집단 SHAP은 이 집단과 기준 모집단의 평균 예측 차이를 설명하는 연관성 정보입니다. "
        "캠페인 적용 전 개인별 동의와 상담 확인이 필요하며 효과는 개입군·비교군으로 검증해야 합니다."
    )
    st.stop()

customer = request["customer"]
diagnosed_customer_id = request.get("customer_id")
items = tuple((feature, customer[feature]) for feature in features)
with st.spinner("최종 앙상블 확률과 고객별 SHAP을 계산하고 있습니다."):
    explanation = explain_customer(items)

probability = float(explanation["prediction"])
base_value = float(explanation["base_value"])
shap_frame = explanation["shap"].copy()
shap_frame["label"] = shap_frame["feature"].map(feature_label)

st.divider()
result_step = 2 if selection_mode == "신규" else 3
st.markdown(f"### {result_step}. 진단 및 권장 액션")
if diagnosed_customer_id is None:
    st.markdown("#### 진단 결과 · 직접 입력 고객")
else:
    st.markdown(f"#### 진단 결과 · 고객 ID {int(diagnosed_customer_id)}")
st.caption("아래 확률과 SHAP은 선택한 고객 한 명의 정확한 입력값으로 계산했습니다.")
status_col, explanation_col = st.columns([0.85, 1.45])
with status_col:
    if probability >= threshold:
        st.error("우선 관리 대상")
    else:
        st.success("우선 관리 대상 아님")
    st.metric("예측 이탈확률", format_probability(probability))
    st.progress(
        min(max(probability, 0.0), 1.0),
        text=f"운영 기준 {format_probability(threshold)}",
    )
    delta = probability - threshold
    st.write(
        f"운영 기준보다 **{abs(delta) * 100:.1f}%p {'높습니다' if delta >= 0 else '낮습니다'}**."
    )
    if diagnosed_customer_id is not None:
        actual = scored.loc[scored["id"].eq(int(diagnosed_customer_id)), "Exited"]
        if not actual.empty:
            st.caption(
                f"sealed Test 실제 결과 · {'이탈' if int(actual.iloc[0]) == 1 else '유지'}"
            )
    st.caption(
        f"SHAP 기준확률 {format_probability(base_value)} · 재구성 오차 {explanation['additivity_error']:.2e}"
    )

with explanation_col:
    st.markdown("#### 이 고객의 주요 위험 요인")
    top = shap_frame.head(7).sort_values("shap_value")
    top["기여도(%p)"] = top["shap_value"] * 100
    top["방향"] = top["shap_value"].map(
        lambda value: "위험 증가" if value > 0 else "위험 감소"
    )
    figure = px.bar(
        top,
        x="기여도(%p)",
        y="label",
        orientation="h",
        color="방향",
        color_discrete_map={"위험 증가": "#d95d52", "위험 감소": "#2f8f78"},
        labels={"label": "", "기여도(%p)": "최종 이탈확률 기여(%p)"},
    )
    figure.update_layout(height=360, margin=dict(l=0, r=10, t=5, b=5))
    st.plotly_chart(figure, width="stretch")

st.markdown(
    "#### 분석 근거에 따른 권장 액션"
    if probability >= threshold
    else "#### 관리 제안"
)
if probability >= threshold:
    st.caption(
        "위험 증가 방향의 개별 SHAP 상위 3개를 고객 입력값과 연결해 상담 가설과 액션으로 번역했습니다. "
        "SHAP 기여도는 예측 근거이며 실제 이탈 원인이나 개입 효과를 증명하지 않습니다."
    )
else:
    st.caption(
        "예측확률이 운영 기준보다 낮으므로 즉시 유지 상담이나 혜택을 권하지 않습니다. "
        "SHAP 그래프는 현재 예측을 이해하기 위한 참고 정보입니다."
    )
actions = build_action_plan(
    customer=customer,
    probability=probability,
    threshold=threshold,
    shap_frame=shap_frame,
)
render_action_cards(actions)

st.warning(
    "SHAP은 예측 근거의 방향과 크기를 설명하지만 인과효과를 증명하지 않습니다. "
    "권장 액션은 고객에게 불이익을 주는 자동 결정이 아니라 상담 시 확인할 출발점입니다."
)
