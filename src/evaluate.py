"""모델 평가, threshold 탐색, 확률보정 곡선, 세그먼트별 성능 분해."""
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              precision_score, recall_score, roc_auc_score)


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
    }


def search_threshold(proba, y_true, fn_cost, fp_cost, th_range=None):
    """threshold별 비용행렬(FN×fn_cost + FP×fp_cost) 기반 탐색표를 반환."""
    if th_range is None:
        th_range = np.arange(0.1, 0.95, 0.05)
    rows = []
    for th in th_range:
        pred = (proba >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        total_cost = fn_cost * fn + fp_cost * fp
        rows.append({
            "threshold": round(th, 2), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "total_cost": int(total_cost),
        })
    return pd.DataFrame(rows)


def best_threshold_by_cost(threshold_df):
    return float(threshold_df.loc[threshold_df["total_cost"].idxmin(), "threshold"])


def compute_calibration_curve(y_true, proba, n_bins=10, strategy="quantile"):
    frac, mean = calibration_curve(y_true, proba, n_bins=n_bins, strategy=strategy)
    return pd.DataFrame({"예측확률": mean, "실제비율": frac})


def segment_metrics(df, col):
    """df는 y_true/y_pred 컬럼을 포함해야 함. col 값별로 그룹핑해 성능을 분해."""
    rows = []
    for val, g in df.groupby(col, observed=True):
        rows.append({
            col: val, "표본수": len(g), "실제이탈률": g["y_true"].mean(),
            "Recall": recall_score(g["y_true"], g["y_pred"], zero_division=0),
            "Precision": precision_score(g["y_true"], g["y_pred"], zero_division=0),
            "F1": f1_score(g["y_true"], g["y_pred"], zero_division=0),
            "Accuracy": accuracy_score(g["y_true"], g["y_pred"]),
        })
    return pd.DataFrame(rows)
