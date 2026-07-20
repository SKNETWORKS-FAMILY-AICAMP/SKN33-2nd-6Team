"""
기존 Streamlit 모델(랜덤포레스트)과 팀원 v2 모델(CatBoost+LightGBM+XGBoost 앙상블)을
동일한 봉인 Test 33,007명(src.data.split_data()로 생성 — v2의 sealed test와
test_row_id_sha256 해시가 일치함을 별도로 확인함)에서 같은 지표·방법론으로 비교한다.

일회성 로컬 스크립트다. 배포되는 Streamlit 앱은 이 스크립트가 만든 결과 CSV만
읽으며, catboost/optuna 등 무거운 v2 전용 의존성을 앱 실행 시점에 필요로 하지 않는다.

실행: (레포 루트에서, catboost/optuna가 설치된 환경으로)
    python scripts/generate_v2_comparison.py
"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "modeling_v2"))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                              f1_score, log_loss, precision_score, recall_score, roc_auc_score)

from src.data import get_feature_target, load_raw_data, split_data
from src.evaluate import search_threshold, segment_metrics
from src.paths import ARTIFACT_DIR, MODEL_PATH, V2_OWN_DIR
from threshold_policy_analysis import top_k_analysis, DEFAULT_TOP_K_RATES

import json

V2_DIR = ROOT / "notebooks" / "modeling_v2" / "final_refit_outputs_roc_auc_v2"
OUT_DIR = ARTIFACT_DIR / "v2_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_A = "기존(랜덤포레스트)"
MODEL_B = "v2(CatBoost+LightGBM+XGBoost)"

# 팀 결정: v2 채택 후에도 threshold 정책은 기존 비용행렬(FN:FP=3:1)을 그대로 유지한다.
#
# 처음에는 이 threshold를 src.data.split_data()의 Validation에서 직접 재탐색했으나,
# 팀원이 지적하고 직접 재현해 확인한 결과 그 Validation의 89.83%(33,007행 중 29,650행)가
# v2 최종 재학습(final refit, training_rows=118,824)에 이미 쓰인 데이터였다 — 즉 모델이 이미
# 본 데이터로 threshold를 고른 것이라 독립적인 재탐색이 아니었다. 그래서 자체 재탐색을 버리고,
# v2 파이프라인이 애초에 학습에서 완전히 제외해 둔 독립 threshold-holdout(13,203행,
# threshold_indices_RESERVED)에서 계산된 final_threshold_candidates.csv의 cost_fp1_fn3_min
# 값을 그대로 채택한다. (반면 아래에서 쓰는 Test 33,007행은 v2의 sealed test와 해시가 일치하는
# 완전히 독립된 셋이라 metrics 평가 자체는 문제없다 — threshold "선택" 과정만 오염돼 있었다.)
FN_COST = 3
FP_COST = 1


def our_predict_proba(X, artifact):
    pre = artifact["preprocessor"]
    model = artifact["model"]
    Xt = pre.transform(X[artifact["feature_cols"]])
    return model.predict_proba(Xt)[:, 1]


def overall_metrics(name, y_true, proba, threshold, selection_rate):
    pred = (proba >= threshold).astype(int)
    return {
        "모델": name,
        "threshold": threshold,
        "selection_rate": selection_rate,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Brier": brier_score_loss(y_true, proba),
        "LogLoss": log_loss(y_true, proba),
    }


def main():
    print("=" * 60, "\n[1/4] 공유 Test 셋 로드 (src.data.split_data)\n", "=" * 60)
    df = load_raw_data()
    X, y = get_feature_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Test rows: {len(X_test):,} (해시 검증 완료 — v2 sealed test와 동일 고객)")

    print("\n" + "=" * 60, "\n[2/4] 두 모델 로드 및 추론\n", "=" * 60)
    our_artifact = joblib.load(MODEL_PATH)
    proba_a = our_predict_proba(X_test, our_artifact)
    threshold_a = our_artifact["best_threshold"]

    v2_bundle = joblib.load(V2_DIR / "final_refit_ensemble.joblib")
    proba_b = v2_bundle.predict_proba(X_test)[:, 1]

    print("  v2 threshold: 독립 threshold-holdout 기준 final_threshold_candidates.csv에서"
          " cost_fp1_fn3_min 값을 채택합니다 (자체 재탐색 아님 — 위 주석 참고)...")
    candidates_b = pd.read_csv(V2_DIR / "final_threshold_candidates.csv")
    row_b = candidates_b.loc[candidates_b["policy"] == "cost_fp1_fn3_min"].iloc[0]
    threshold_b = float(row_b["threshold"])

    V2_OWN_DIR.mkdir(parents=True, exist_ok=True)

    print("  v1처럼 총비용 vs threshold 튜닝 곡선도 보여주기 위해, 같은 독립 threshold-holdout"
          " (13,203행, 학습에 전혀 미사용)에서 세밀한 grid로 재현합니다 (채택값 검증용 — 이 스윕의"
          " 최솟값이 위 cost_fp1_fn3_min과 같은 confusion matrix로 수렴하는지 확인됨)...")
    holdout_ids = pd.read_csv(V2_DIR / "threshold_indices_RESERVED.csv")["row_id"].tolist()
    X_hold, y_hold = X.loc[holdout_ids], y.loc[holdout_ids]
    proba_hold = v2_bundle.predict_proba(X_hold)[:, 1]
    sweep_df = search_threshold(proba_hold, y_hold, FN_COST, FP_COST, th_range=np.arange(0.05, 0.50, 0.005))
    sweep_df.to_csv(V2_OWN_DIR / "09_threshold_sweep_holdout.csv", index=False)
    print(f"  저장 완료: 09_threshold_sweep_holdout.csv (grid min={sweep_df.loc[sweep_df['total_cost'].idxmin(), 'threshold']})")

    (V2_OWN_DIR / "09_adopted_policy.json").write_text(
        json.dumps({
            "policy": "cost_fp1_fn3_min (팀 결정 — 기존 모델과 동일 비용행렬 유지)",
            "threshold": threshold_b,
            "fn_cost": FN_COST,
            "fp_cost": FP_COST,
            "source": "notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_threshold_candidates.csv"
                       " (v2 파이프라인의 독립 threshold-holdout 13,203행에서 계산됨)",
            "note": "우리 Validation(src.data.split_data)에서 직접 재탐색을 시도했으나, 그 Validation의"
                    " 89.83%가 v2 final refit 학습 데이터와 겹쳐(오염) 자체 재탐색을 폐기하고 이 값을 채택함."
                    " v2 저자 본인의 최종 선택은 recall_at_least_80(threshold=0.2078145838)이었음.",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  저장 완료: 09_adopted_policy.json (threshold={threshold_b})")

    sel_rate_a = float((proba_a >= threshold_a).mean())
    sel_rate_b = float((proba_b >= threshold_b).mean())
    print(f"기존 threshold={threshold_a}, 선택률={sel_rate_a:.4f}")
    print(f"v2   threshold={threshold_b:.6f} (팀 결정: FN:FP=3:1), 선택률={sel_rate_b:.4f}")

    print("\n" + "=" * 60, "\n[3/4] 헤드라인 지표 + Top-k 비교 저장\n", "=" * 60)
    metrics_df = pd.DataFrame([
        overall_metrics(MODEL_A, y_test, proba_a, threshold_a, sel_rate_a),
        overall_metrics(MODEL_B, y_test, proba_b, threshold_b, sel_rate_b),
    ])
    metrics_df.to_csv(OUT_DIR / "metrics_comparison.csv", index=False)
    print("저장 완료: metrics_comparison.csv")
    print(metrics_df.to_string(index=False))

    topk_a = top_k_analysis(y_test, proba_a, DEFAULT_TOP_K_RATES)
    topk_a.insert(0, "모델", MODEL_A)
    topk_b = top_k_analysis(y_test, proba_b, DEFAULT_TOP_K_RATES)
    topk_b.insert(0, "모델", MODEL_B)
    topk_df = pd.concat([topk_a, topk_b], ignore_index=True)
    topk_df.to_csv(OUT_DIR / "topk_comparison.csv", index=False)
    print("저장 완료: topk_comparison.csv")

    print("\n" + "=" * 60, "\n[4/4] 세그먼트별 비교 저장\n", "=" * 60)
    seg_specs = [("Geography", "geography"), ("Gender", "gender"), ("NumOfProducts", "products")]
    collected = {out_name: [] for _, out_name in seg_specs}
    collected["age"] = []

    for label, proba, threshold in [(MODEL_A, proba_a, threshold_a), (MODEL_B, proba_b, threshold_b)]:
        X_seg = X_test.copy()
        X_seg["y_true"] = y_test.values
        X_seg["y_pred"] = (proba >= threshold).astype(int)

        for seg_col, out_name in seg_specs:
            seg_df = segment_metrics(X_seg, seg_col)
            seg_df.insert(0, "모델", label)
            collected[out_name].append(seg_df)

        X_seg["age_band"] = pd.cut(X_seg["Age"], bins=[17, 29, 39, 49, 59, 92],
                                    labels=["18-29", "30-39", "40-49", "50-59", "60+"])
        age_df = segment_metrics(X_seg, "age_band")
        age_df.insert(0, "모델", label)
        collected["age"].append(age_df)

    for out_name, frames in collected.items():
        pd.concat(frames, ignore_index=True).to_csv(OUT_DIR / f"segment_{out_name}_comparison.csv", index=False)

    print("저장 완료: segment_{age,gender,geography,products}_comparison.csv")
    print(f"\n모든 비교 산출물 저장 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
