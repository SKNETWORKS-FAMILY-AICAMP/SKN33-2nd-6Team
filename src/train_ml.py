"""
Kaggle Playground S4E1 은행 고객 이탈(Exited) 예측 모델 학습
- 원본 Churn_Modelling(10,000행)을 딥러닝 생성모델로 증폭한 데이터(165,034행)
- id/CustomerId/Surname은 식별자이므로 모델 피처에서 제외
- Train(60%) / Validation(20%) / Test(20%) 3-way 분할
  - Validation: 모델 선정 + threshold 결정 + 파라미터 튜닝에 사용
  - Test: 모든 결정이 끝난 뒤 최종 1회 평가에만 사용

수행 내용:
1. 4개 모델(로지스틱회귀/XGBoost/LightGBM은 RandomizedSearchCV 튜닝, 랜덤포레스트는 기본 파라미터)
   -> artifacts/param_search_results.csv 저장
2. 튜닝된 모델 + 앙상블(Voting 2종, Stacking) 비교 -> artifacts/model_comparison.csv 저장
3. Validation에서 비용행렬(FN:FP=3:1) 기준 threshold 1차 탐색 -> artifacts/threshold_search.csv (임시)
4. 참고용 Test 스냅샷 (보정 전, threshold=0.5)
5. 개별 고객 설명(SHAP)용 explainer 준비
6. 확률 보정(Isotonic Regression) 적용 + 보정된 확률 기준 threshold 재탐색
   -> artifacts/calibration_before.csv, calibration_after.csv, threshold_search.csv(최종본) 저장
7. 세그먼트별(국가/성별/상품수/연령대) 성능 분해 (Test, 보정모델+최종threshold 기준)
   -> artifacts/segment_*.csv 저장, models/churn_pipeline.joblib 최종 저장

python -m src.train_ml 로 실행한다 (프로젝트 루트에서).
"""
import json
import time
import warnings

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                              precision_score, recall_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import shap

from src.data import get_feature_target, load_raw_data, split_data
from src.evaluate import (best_threshold_by_cost, compute_calibration_curve,
                           evaluate, search_threshold, segment_metrics)
from src.features import build_preprocessor, get_num_cols
from src.paths import ARTIFACT_DIR, MODEL_PATH

warnings.filterwarnings("ignore")

SCORING = "f1"
N_ITER = 10
N_SPLITS = 5
FN_COST = 3   # 이탈 고객을 놓쳤을 때 비용 (고객·향후 수익 손실)
FP_COST = 1   # 안 그만둘 고객을 위험군으로 오판했을 때 비용 (불필요한 상담 비용)


def get_search_spaces(scale_pos_weight):
    return {
        "로지스틱회귀": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            {"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30], "penalty": ["l2"], "solver": ["lbfgs"]},
        ),
        "XGBoost": (
            XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric="logloss"),
            {"n_estimators": [100, 200, 300], "max_depth": [3, 4, 5, 6],
             "learning_rate": [0.03, 0.05, 0.1, 0.2], "subsample": [0.7, 0.85, 1.0],
             "colsample_bytree": [0.7, 0.85, 1.0]},
        ),
        "LightGBM": (
            LGBMClassifier(scale_pos_weight=scale_pos_weight, random_state=42, verbose=-1),
            {"n_estimators": [100, 200, 300], "max_depth": [3, 4, 5, 6, -1],
             "learning_rate": [0.03, 0.05, 0.1, 0.2], "num_leaves": [15, 31, 63],
             "subsample": [0.7, 0.85, 1.0]},
        ),
    }


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data()
    X, y = get_feature_target(df_raw)
    cat_cols = ["Geography", "Gender"]
    num_cols = get_num_cols(X, cat_cols)

    print("=" * 60, "\n[0/7] Train/Validation/Test 3-way 분할\n", "=" * 60)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Train: {len(X_train):,} ({y_train.mean():.1%} 이탈) / "
          f"Val: {len(X_val):,} ({y_val.mean():.1%} 이탈) / "
          f"Test: {len(X_test):,} ({y_test.mean():.1%} 이탈)")

    pre = build_preprocessor(num_cols, cat_cols)
    X_train_t = pre.fit_transform(X_train)
    X_val_t = pre.transform(X_val)
    X_test_t = pre.transform(X_test)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    print("\n" + "=" * 60, "\n[1/7] 모델별 하이퍼파라미터 튜닝\n", "=" * 60)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    search_spaces = get_search_spaces(scale_pos_weight)
    tuned_models = {}
    param_search_rows = []

    for name, (est, space) in search_spaces.items():
        rs = RandomizedSearchCV(est, space, n_iter=N_ITER, scoring=SCORING, cv=cv, random_state=42, n_jobs=1)
        rs.fit(X_train_t, y_train)
        tuned_models[name] = rs.best_estimator_
        print(f"  [{name}] best CV {SCORING} = {rs.best_score_:.4f} | params = {rs.best_params_}")

        cvres = pd.DataFrame(rs.cv_results_)
        for _, row in cvres.iterrows():
            params = row["params"]
            param_search_rows.append({
                "모델": name, **{f"param_{k}": v for k, v in params.items()},
                "mean_cv_f1": row["mean_test_score"], "std_cv_f1": row["std_test_score"],
                "mean_fit_time": row["mean_fit_time"], "params_str": json.dumps(params, ensure_ascii=False),
            })

    pd.DataFrame(param_search_rows).to_csv(ARTIFACT_DIR / "param_search_results.csv", index=False)
    print("저장 완료: artifacts/param_search_results.csv")

    print("  [랜덤포레스트] 튜닝 생략(대용량 데이터 - 시간 절약), 기본 파라미터로 1회 학습")
    rf_default = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=1)
    rf_default.fit(X_train_t, y_train)
    tuned_models["랜덤포레스트"] = rf_default

    print("\n" + "=" * 60, "\n[2/7] 튜닝된 모델 + 앙상블 성능 비교 (Validation)\n", "=" * 60)
    rows = []
    fitted = {}
    for name, model in tuned_models.items():
        t0 = time.perf_counter()
        m = clone(model)
        m.fit(X_train_t, y_train)
        fit_time = time.perf_counter() - t0
        res = evaluate(m, X_val_t, y_val)
        rows.append({"모델": name, **res, "학습시간(초)": fit_time})
        fitted[name] = m
        print(f"  [{name}] F1={res['F1']:.4f} Recall={res['Recall']:.4f} ROC-AUC={res['ROC-AUC']:.4f}")

    top3 = ["랜덤포레스트", "XGBoost", "LightGBM"]
    estimators_all = [(k, clone(m)) for k, m in fitted.items()]
    estimators_top3 = [(k, clone(fitted[k])) for k in top3]

    ensemble_defs = {
        "Voting(4개 전체)": VotingClassifier(estimators=estimators_all, voting="soft", n_jobs=1),
        "Voting(RF+XGB+LGBM)": VotingClassifier(estimators=estimators_top3, voting="soft", n_jobs=1),
        "Stacking(RF+XGB+LGBM→LR)": StackingClassifier(
            estimators=estimators_top3,
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            cv=3, n_jobs=1,
        ),
    }
    for name, ens in ensemble_defs.items():
        t0 = time.perf_counter()
        ens.fit(X_train_t, y_train)
        fit_time = time.perf_counter() - t0
        res = evaluate(ens, X_val_t, y_val)
        rows.append({"모델": name, **res, "학습시간(초)": fit_time})
        fitted[name] = ens
        print(f"  [{name}] F1={res['F1']:.4f} Recall={res['Recall']:.4f} ROC-AUC={res['ROC-AUC']:.4f}")

    val_result_df = pd.DataFrame(rows)
    best_name = val_result_df.loc[val_result_df["F1"].idxmax(), "모델"]
    best_model = fitted[best_name]
    print(f"\n최종 선정 모델(Validation F1 기준): {best_name}")

    print("\n" + "=" * 60, f"\n[3/7] Threshold 탐색 (Validation, FN:FP={FN_COST}:{FP_COST} 비용행렬)\n", "=" * 60)
    proba_val = best_model.predict_proba(X_val_t)[:, 1]
    th_df = search_threshold(proba_val, y_val, FN_COST, FP_COST)
    th_df.to_csv(ARTIFACT_DIR / "threshold_search.csv", index=False)
    best_threshold = best_threshold_by_cost(th_df)
    print(f"비용 최적 threshold: {best_threshold} (기본값 0.5 비용={th_df[th_df['threshold']==0.5]['total_cost'].values[0]}, "
          f"최적 비용={th_df['total_cost'].min()})")
    print("저장 완료: artifacts/threshold_search.csv")

    print("\n" + "=" * 60, "\n[4/7] 참고용 Test 스냅샷 (튜닝 직후 기본 threshold=0.5 기준, 보정 전)\n", "=" * 60)
    proba_test_snapshot = best_model.predict_proba(X_test_t)[:, 1]
    pred_snapshot = (proba_test_snapshot >= 0.5).astype(int)
    print(f"  Accuracy={accuracy_score(y_test, pred_snapshot):.4f} Recall={recall_score(y_test, pred_snapshot):.4f} "
          f"F1={f1_score(y_test, pred_snapshot):.4f}  (※ 최종 지표는 6~7단계의 보정+재탐색 threshold 기준을 따름)")

    val_result_df.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
    print("저장 완료: artifacts/model_comparison.csv")

    print("\n" + "=" * 60, "\n[5/7] 개별 설명용(SHAP) 아티팩트 준비\n", "=" * 60)
    # 예측(model)과 설명(SHAP)이 서로 다른 모델을 쓰면 개별진단 화면에서
    # "예측값"과 "왜 그런지 설명"이 불일치하는 문제가 생기므로, 트리 기반 단일모델이면
    # best_model을 그대로 설명하고, 앙상블/로지스틱회귀처럼 TreeExplainer가 안 되는 경우만
    # XGBoost로 예측·설명을 함께 대체한다.
    tree_based_single = {"랜덤포레스트", "XGBoost", "LightGBM"}
    if best_name in tree_based_single:
        explain_model = best_model
        predict_model = best_model
    else:
        explain_model = fitted.get("XGBoost", best_model)
        predict_model = explain_model
        print(f"  '{best_name}'은 SHAP TreeExplainer를 직접 못 써서, 개별진단 화면은 XGBoost로 예측·설명을 함께 사용합니다.")

    explainer = shap.TreeExplainer(explain_model)
    feat_names = pre.get_feature_names_out()
    cat_options = {c: sorted(X[c].dropna().unique().tolist()) for c in cat_cols}

    # ---------- 6. 확률 보정(Calibration) — Isotonic Regression ----------
    print("\n" + "=" * 60, "\n[6/7] 확률 보정(Calibration) 적용 및 threshold 재탐색\n", "=" * 60)
    proba_test_raw = predict_model.predict_proba(X_test_t)[:, 1]
    brier_before = brier_score_loss(y_test, proba_test_raw)

    calibrated_model = CalibratedClassifierCV(FrozenEstimator(predict_model), method="isotonic")
    calibrated_model.fit(X_val_t, y_val)

    proba_val_cal = calibrated_model.predict_proba(X_val_t)[:, 1]
    proba_test_cal = calibrated_model.predict_proba(X_test_t)[:, 1]
    brier_after = brier_score_loss(y_test, proba_test_cal)
    print(f"  Brier Score: 보정 전 {brier_before:.4f} -> 보정 후 {brier_after:.4f}")

    compute_calibration_curve(y_test, proba_test_raw).to_csv(ARTIFACT_DIR / "calibration_before.csv", index=False)
    compute_calibration_curve(y_test, proba_test_cal).to_csv(ARTIFACT_DIR / "calibration_after.csv", index=False)

    # 보정된 확률 스케일에 맞춰 threshold 재탐색 (Validation, 비용행렬 동일 기준)
    th_df = search_threshold(proba_val_cal, y_val, FN_COST, FP_COST)
    th_df.to_csv(ARTIFACT_DIR / "threshold_search.csv", index=False)
    best_threshold = best_threshold_by_cost(th_df)
    print(f"  보정 후 재탐색된 threshold: {best_threshold}")

    # ---------- 7. 세그먼트별 성능 분해 (Test, 보정모델+새threshold 기준) ----------
    print("\n" + "=" * 60, "\n[7/7] 세그먼트별 성능 분해\n", "=" * 60)
    pred_test = (proba_test_cal >= best_threshold).astype(int)
    print(f"  최종 Test: Acc={accuracy_score(y_test,pred_test):.4f} Recall={recall_score(y_test,pred_test):.4f} "
          f"Precision={precision_score(y_test,pred_test):.4f} F1={f1_score(y_test,pred_test):.4f}")

    X_test_seg = X_test.copy()
    X_test_seg["y_true"] = y_test.values
    X_test_seg["y_pred"] = pred_test

    # streamlit_app/pages/6_세그먼트.py가 읽는 파일명과 맞춰야 한다 (NumOfProducts -> "products").
    seg_file_names = {"Geography": "geography", "Gender": "gender", "NumOfProducts": "products"}
    for seg_col, file_name in seg_file_names.items():
        if seg_col in X_test_seg.columns:
            segment_metrics(X_test_seg, seg_col).to_csv(ARTIFACT_DIR / f"segment_{file_name}.csv", index=False)
    if "Age" in X_test_seg.columns:
        X_test_seg["age_band"] = pd.cut(X_test_seg["Age"], bins=[17, 29, 39, 49, 59, 92]).astype(str)
        segment_metrics(X_test_seg, "age_band").to_csv(ARTIFACT_DIR / "segment_age.csv", index=False)
    print("  세그먼트별 CSV 저장 완료")

    artifact = {
        "model": calibrated_model,          # 예측 확률은 보정된 모델 사용
        "raw_model": predict_model,         # SHAP explainer는 보정 전 원본 트리모델 그대로 사용
        "best_model_name": best_name,
        "predict_model_name": best_name if predict_model is best_model else "XGBoost(대체)",
        "explainer": explainer,
        "preprocessor": pre,
        "feature_names": feat_names,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_cols": list(X.columns),
        "cat_options": cat_options,
        "medians": X[num_cols].median().to_dict(),
        "best_threshold": best_threshold,
        "brier_score": float(brier_after),
        "brier_score_before_calibration": float(brier_before),
        "calibrated": True,
        "fn_cost": FN_COST,
        "fp_cost": FP_COST,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"저장 완료: {MODEL_PATH}")
    print(f"\n최종 모델: {best_name} | threshold(보정후): {best_threshold} | Brier(보정후): {brier_after:.4f}")


if __name__ == "__main__":
    main()
