# 인공지능 모델 학습 결과서

> 대상 과제: 은행 고객 이탈 예측  
> 기준 브랜치: `feature/v2-shap-next`  
> 기준 커밋: `49122b40d4bb571b90b88bcafde2ee064bc3f719`  
> 최종 산출물: `models/v2/churn_pipeline_v2.joblib`

## 1. 문서 목적과 최종 결론

이 문서는 은행 고객의 이탈 여부(`Exited`)를 예측하는 v2 모델을 만들기 위해 수행한 데이터 분리, 기준 모델 비교, 피처 실험, 하이퍼파라미터 튜닝, 앙상블, 확률 보정, 운영 기준 선정 및 최종 Test 평가 결과를 정리한다.

최종 모델은 **CatBoost·LightGBM·XGBoost의 예측확률을 각각 1/3씩 평균한 앙상블**이다. Model-selection 데이터에서 모델과 파라미터를 선택한 뒤, 별도 Calibration 및 Threshold 데이터를 순차적으로 사용하고, 모든 결정을 고정한 후 Sealed Test를 한 번 평가했다.

최종 Sealed Test 확률 성능은 다음과 같다.

| 지표 | 결과 |
| --- | ---: |
| ROC-AUC | **0.890498** |
| PR-AUC | **0.731492** |
| Brier score | **0.097719** |
| Log loss | **0.318452** |

## 2. 비즈니스 문제와 데이터

### 2.1 문제 정의

> 은행의 고객 유지·상담 담당자가 한정된 상담 인력을 우선 배치할 수 있도록 현재 고객 정보로 `Exited=1` 위험을 예측하고, 고위험 고객과 세그먼트에 확인 질문 및 유지 활동을 제안한다.

| 항목 | 정의 |
| --- | --- |
| 서비스 사용자 | 은행 고객 유지·상담 담당자 및 운영 관리자 |
| 의사결정 | 누구를 우선 상담하고, 상담 가능 인원에 따라 상위 몇 %까지 관리할 것인가? |
| Target | `Exited=1`: 이탈, `Exited=0`: 유지 |
| 예측 시점 | 날짜 정보가 없는 정적 스냅샷이므로 현재 정보 기준 위험 분류 |
| 더 큰 오류비용 | 이탈 고객을 유지로 판단하는 FN을 FP보다 중요하게 관리 |
| 결과 활용 | 고위험 고객 선별, Top-K 상담 대상 결정, 세그먼트·개인별 유지 활동 검토 |
| 완료 조건 | 저장 모델 재로딩, 신규 고객 확률 예측, threshold 적용, Streamlit 실제 호출 |

모델 선정 단계에서는 고객의 위험 순서를 안정적으로 정렬하는 ROC-AUC를 1순위로 사용하고 PR-AUC를 함께 확인했다. 운영 단계에서는 가이드의 취지에 맞게 이탈 고객 Recall을 우선 확인하면서 Precision, F1 및 실제 상담 인원을 함께 비교했다. 현재 비용 정책은 FN 비용을 FP의 3배로 가정한다.

이 데이터에는 관찰 기간과 이탈 결과 기간을 구분할 날짜가 없다. 따라서 이 결과는 “미래 일정 기간의 이탈”을 예측하는 시간 모델이 아니라, 제공된 현재 고객 특성으로 이탈 위험을 분류하는 정적 모델로 해석해야 한다.

### 2.2 데이터 개요

| 항목 | 내용 |
| --- | --- |
| 데이터 이름 | Binary Classification with a Bank Churn Dataset |
| 출처 | [Kaggle Playground Series S4E1](https://www.kaggle.com/competitions/playground-series-s4e1) |
| 원천 파일 | `data/raw/train.csv` |
| 전체 행 수 | 165,034 |
| 목표 변수 | `Exited` — 이탈 1, 유지 0 |
| 전체 이탈 고객 수 | 34,921 |
| 전체 이탈률 | 21.16% |
| 문제 유형 | 이진 분류 및 이탈확률 예측 |
| 데이터 성격 | 원 은행 이탈 데이터의 분포를 학습한 생성모델 기반 합성 데이터 |

한 행은 고객 레코드 하나다. 결측값과 완전히 동일한 행은 없지만 `CustomerId`는 반복된다. 공식적으로 확인되지 않은 “원본 고객을 단순 복제했다”는 가정을 사용하지 않고, 합성 데이터와 반복 식별자라는 관찰만 한계로 기록했다.

### 2.3 최종 입력 피처

최종 모델은 아래 원본 피처 10개를 사용한다.

`CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`

식별자이거나 일반화 위험이 있는 `id`, `CustomerId`, `Surname`은 제외했다.

### 2.4 평가 지표의 우선순위

| 우선순위 | 지표 | 사용 목적 |
| ---: | --- | --- |
| 1 | ROC-AUC | 모델·피처·하이퍼파라미터·앙상블 선택 |
| 2 | PR-AUC | 이탈 고객 탐지 품질을 보조적으로 확인 |
| 3 | Precision·Recall·F1·혼동행렬 | 운영 threshold에 따른 상담 효율과 누락 확인 |
| 4 | Brier score·Log loss·ECE | 예측확률 자체의 신뢰도와 보정 필요성 확인 |

ROC-AUC와 PR-AUC는 특정 threshold에 의존하지 않는다. Precision, Recall, F1 및 혼동행렬은 선택한 threshold에 따라 달라지므로 모델 자체의 순위 성능과 운영 정책을 분리해 해석했다.

## 3. 데이터 분할과 누수 방지

전체 데이터를 `Exited` 기준으로 층화하고 `random_state=42`를 고정해 다음과 같이 분리했다.

```mermaid
flowchart LR
    A["전체 165,034"] --> B["Development 132,027 · 80%"]
    A --> T["Sealed Test 33,007 · 20%"]
    B --> M["Model selection 105,621 · 64%"]
    B --> C["Calibration reserved 13,203 · 8%"]
    B --> H["Threshold reserved 13,203 · 8%"]
```

| Partition | 행 수 | 전체 대비 | 역할 |
| --- | ---: | ---: | --- |
| Model selection | 105,621 | 64% | CV 기반 모델·피처·하이퍼파라미터·앙상블 선택 |
| Calibration reserved | 13,203 | 8% | Raw·Platt·Isotonic 확률 보정 방법 비교 |
| Threshold reserved | 13,203 | 8% | 운영 threshold와 Top-K 정책 결정 |
| Sealed Test | 33,007 | 20% | 모든 결정을 고정한 뒤 최종 1회 평가 |

누수 방지를 위해 01~06 단계에서는 Model-selection 데이터만 사용했다. 07 단계에서 Calibration을, 08 단계에서 Threshold 데이터를 처음 개봉했다. 최종 모델은 Model-selection과 Calibration을 합친 118,824행으로 재학습했으며 Threshold와 Test는 모델 학습에 사용하지 않았다.

`CustomerId`를 그룹으로 묶는 Group CV도 탐색했지만, 같은 ID가 같은 실고객을 의미한다는 생성 규칙을 확인할 수 없었다. 따라서 최종 모델 선정에는 일반적인 Stratified CV를 사용했다.

## 4. 전처리

- 수치형 피처: fold의 학습 부분에서 구한 중앙값으로 결측치를 대체했다.
- `Geography`, `Gender`: fold의 학습 부분에서 최빈값을 구하고 One-Hot Encoding을 적용했다.
- 미관측 범주는 `handle_unknown="ignore"`로 처리했다.
- Logistic Regression과 KNN처럼 거리·계수 크기에 민감한 모델은 스케일링을 적용했다.
- CatBoost는 범주형 피처를 원본 범주로 전달하고, 결측 대체 통계는 학습 fold에서만 계산했다.
- 전처리기는 각 CV fold 내부에서 학습해 Validation 정보가 학습 전처리에 들어가지 않게 했다.

## 5. 기준 모델 비교

Model-selection 105,621행에 동일한 Stratified 5-fold를 적용했다. Accuracy·Precision·Recall·F1은 기본 threshold 0.5의 참고값이며, 모델 선정의 1순위는 ROC-AUC이다.

| 모델 | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 0.865709 | 0.752739 | 0.544051 | 0.631596 | 0.730314 | **0.889123** |
| LightGBM | 0.865671 | 0.741778 | 0.560160 | 0.638298 | 0.729988 | 0.888879 |
| XGBoost | 0.865765 | 0.742067 | 0.560383 | **0.638551** | 0.729287 | 0.888469 |
| Random Forest | 0.858646 | 0.723451 | 0.537384 | 0.616682 | 0.701525 | 0.874420 |
| KNN | 0.858276 | 0.734567 | 0.517070 | 0.606919 | 0.696066 | 0.870148 |
| Linear SVM | 0.831558 | 0.708195 | 0.346862 | 0.465643 | 0.590577 | 0.819306 |
| Logistic Regression | 0.834522 | 0.696956 | 0.385611 | 0.496489 | 0.594473 | 0.818867 |

ROC-AUC가 가장 높았던 CatBoost와 성능이 근접한 LightGBM, XGBoost를 다음 단계 후보로 선정했다.

명시적인 `DummyClassifier`는 실행하지 않았다. 이 데이터에서 참고할 수 있는 이론적 무작위 기준은 ROC-AUC 0.5, PR-AUC 약 0.2116이며, 다수 클래스만 예측하는 Accuracy 기준은 약 0.7884이다.

## 6. 피처 엔지니어링과 변수 선택

연령 구간·제곱항, 비율·로그, 단순 상호작용, Ridge·Lasso·Elastic Net, Mutual Information, 카이제곱, 효과크기 및 트리 중요도 기반 변수 선택을 비교했다.

최고 결과인 CatBoost ratios/logs의 ROC-AUC는 0.889139로 baseline CatBoost보다 약 0.000016 높았다. 이 차이는 실질적인 개선으로 보기 어려웠다. 트리 모델이 단조 변환, 구간 및 단순 상호작용을 자체 분할로 이미 표현할 수 있고, 파생피처를 모두 추가하면 중복 표현과 분할 후보만 늘어나는 경향을 확인했다.

`Surname` 메타피처는 초기 탐색에서 PR-AUC를 높였지만 반복 합성 구조 의존, 개인정보 및 신규 데이터 일반화 위험 때문에 최종 피처에서 제외했다. 최종 모델에는 원본 10개 피처를 사용했다.

## 7. 하이퍼파라미터 튜닝

Optuna의 목적함수는 Model-selection의 5-fold ROC-AUC로 고정했다. Calibration, Threshold 및 Test 데이터는 trial 선택에 사용하지 않았다. 표준 실행에서 LightGBM·XGBoost는 각 30 trials, CatBoost는 20 trials를 탐색했다.

| 모델 | Baseline ROC-AUC | Tuned ROC-AUC | 변화 | 개선 fold |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.888469 | **0.889491** | +0.001022 | 5/5 |
| CatBoost | 0.889123 | **0.889452** | +0.000329 | 5/5 |
| LightGBM | 0.888879 | **0.889408** | +0.000529 | 4/5 |

세 모델 모두 소폭 개선됐지만 성능 차이가 작아 단일 모델 하나를 고르기보다 예측 다양성을 활용하는 앙상블을 추가로 검토했다.

## 8. 앙상블 선택

2×5 Repeated Stratified CV에서 70개 고정 가중치 조합과 rank average를 비교했다.

| 후보 | CatBoost | LightGBM | XGBoost | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 탐색 최고 가중치 | 0.30 | 0.50 | 0.20 | **0.889779** | **0.731704** |
| 동일가중 | 1/3 | 1/3 | 1/3 | 0.889762 | 0.731683 |

탐색 최고 조합이 동일가중보다 높인 ROC-AUC는 약 0.000017로, 사전에 정한 최소 개선 기준 0.0001보다 작았다. 작은 우연 변동에 맞춘 복잡한 가중치를 피하고 재현성을 높이기 위해 세 모델의 확률을 동일가중으로 평균했다.

## 9. 확률 보정

확률 보정은 “예측확률 20%인 고객 집단에서 실제 이탈이 약 20% 발생하는가”를 맞추는 과정이다. Calibration reserved 13,203행 내부에서 5-fold cross-fitting을 사용해 Raw, Platt 및 Isotonic을 비교했다.

| 방법 | Brier ↓ | Log loss ↓ | ECE ↓ | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | **0.098762** | **0.321924** | 0.006834 | **0.727861** | **0.887316** |
| Platt | 0.098795 | 0.322090 | **0.006790** | 0.727580 | 0.887149 |
| Isotonic | 0.099203 | 0.324567 | 0.006915 | 0.719594 | 0.885210 |

Platt는 ECE만 미세하게 개선했지만 Brier와 Log loss가 악화됐고, Isotonic은 순위 지표까지 낮췄다. 따라서 별도 보정기를 덧붙이지 않고 **Raw 앙상블 확률**을 최종 채택했다.

## 10. 최종 재학습과 Threshold 정책

모델 종류, 원본 피처 10개, 하이퍼파라미터, 동일가중 및 Raw 확률 사용을 고정한 뒤 Model-selection과 Calibration을 합친 118,824행으로 세 모델을 처음부터 다시 학습했다. Threshold reserved 13,203행에서 재학습 모델의 확률을 새로 계산해 운영 정책을 산출했다.

### 10.1 최초 봉인 Test 정책

Test를 열기 전에 고정한 최초 정책은 Recall 80% 이상 중 Precision이 가장 높은 기준이다.

| 항목 | 결과 |
| --- | ---: |
| Threshold | 0.207814584 |
| 선택률 | 31.38% |
| Accuracy | 0.813300 |
| Precision | 0.539706 |
| Recall | 0.800286 |
| F1 | 0.644659 |

### 10.2 현재 Streamlit 운영 정책

현재 서비스는 기존 모델과 같은 오류비용 가정으로 비교하기 위해 FN 비용을 FP의 3배로 둔 정책을 사용한다.

| 항목 | 내용 |
| --- | --- |
| 정책 | `cost_fp1_fn3_min` |
| Threshold | `0.2320968952` |
| 비용 가정 | FN:FP = 3:1 |

두 threshold는 서로 다른 목적의 운영 정책이다. 0.20781은 최초 Sealed Test 계약이고, 0.23210은 같은 독립 Threshold 데이터에서 이미 계산된 후보 중 팀이 현재 앱에 채택한 기준이다. 후자는 Test에서 재탐색한 값이 아니다.

## 11. 최종 Sealed Test 결과

Sealed Test는 33,007행이며 실제 이탈 고객은 6,984명, 이탈률은 21.16%이다. 모든 모델 선택이 끝난 뒤 한 번 평가했다.

### 11.1 Threshold와 무관한 확률 성능

| 지표 | 결과 |
| --- | ---: |
| ROC-AUC | **0.890497954** |
| PR-AUC | **0.731491606** |
| Brier score | **0.097718907** |
| Log loss | **0.318451680** |

### 11.2 최초 고정 정책 0.207814584의 분류 결과

| 지표 | 결과 |
| --- | ---: |
| 관리 대상 | 10,280명 · 31.14% |
| Accuracy | 0.814221 |
| Precision | 0.541440 |
| Recall | 0.796964 |
| Specificity | 0.818853 |
| F1 | 0.644810 |
| F2 | 0.728229 |
| TN / FP / FN / TP | 21,309 / 4,714 / 1,418 / 5,566 |

Precision의 95% 신뢰구간은 0.531794-0.551055, Recall의 95% 신뢰구간은 0.787368-0.806234이다.

### 11.3 현재 앱 정책 0.232096895의 참고 결과

| 지표 | 결과 |
| --- | ---: |
| 관리 대상 비율 | 28.93% |
| Accuracy | 0.827006 |
| Precision | 0.566716 |
| Recall | 0.774771 |
| F1 | 0.654609 |

이 표는 현재 앱 운영 기준을 같은 Test 확률에 적용한 설명용 참고값이다. 최초 one-time Test 계약은 0.207814584 정책의 결과이며 두 정책을 혼동하지 않는다.

## 12. 한계와 주의사항

1. 데이터의 합성 생성 이력과 반복 `CustomerId`가 실제 동일 고객을 뜻하는지는 확인되지 않았다.
2. 층화 무작위 Test는 동일 분포 일반화를 측정하며, 시간 변화·다른 은행·실제 운영 환경의 성능을 보장하지 않는다.
3. 연령·성별·지역 및 SHAP 값은 예측 연관성을 나타낼 뿐 이탈의 인과 원인을 증명하지 않는다.
4. ROI 분석에 사용한 비용은 예시 가정이므로 실제 수익 최적 정책이라고 단정할 수 없다.
5. Sealed Test는 이미 한 번 개봉했다. Test 결과나 오류 고객을 보고 모델·피처·파라미터를 다시 선택해서는 안 되며, 추가 개선을 검증하려면 새로운 외부 holdout이 필요하다.
6. Optuna 탐색은 유한한 trial 범위에서 수행되어 전역 최적해를 보장하지 않는다.
7. 명시적 DummyClassifier 및 최적화된 선형 benchmark는 포함하지 않았다. 특히 Logistic Regression에서 `NumOfProducts`를 One-Hot Encoding한 별도 ablation은 수행하지 않았다. 이는 선형 baseline의 한계이며 최종 트리 앙상블의 독립 Test 결과를 무효화하지는 않는다.
8. v1 개발 과정에는 Validation 및 Test 재사용 이력이 있어 v1·v2의 개발 절차를 엄격히 동등 비교하기 어렵다. v2 채택 근거는 v2의 분리 정책과 독립 Test 결과를 우선한다.

## 13. 재현 근거

| 내용 | 파일 |
| --- | --- |
| Baseline 비교 | [`../artifacts/v2_own/01_baseline_cv_summary.csv`](../artifacts/v2_own/01_baseline_cv_summary.csv) |
| 튜닝 결과 | [`../artifacts/v2_own/05_tuned_model_cv_summary.csv`](../artifacts/v2_own/05_tuned_model_cv_summary.csv) |
| 앙상블 비교 | [`../artifacts/v2_own/06_ensemble_candidate_summary.csv`](../artifacts/v2_own/06_ensemble_candidate_summary.csv) |
| 보정 비교 | [`../artifacts/v2_own/07_calibration_method_comparison.csv`](../artifacts/v2_own/07_calibration_method_comparison.csv) |
| Threshold 후보 | [`../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_threshold_candidates.csv`](../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_threshold_candidates.csv) |
| 최종 재학습 명세 | [`../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_refit_manifest.json`](../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_refit_manifest.json) |
| Sealed Test 결과 | [`../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/sealed_test_metrics.csv`](../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/sealed_test_metrics.csv) |
| Sealed Test 명세 | [`../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/sealed_test_manifest.json`](../notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/sealed_test_manifest.json) |
| 현재 앱 운영 정책 | [`../artifacts/v2_own/09_adopted_policy.json`](../artifacts/v2_own/09_adopted_policy.json) |

학습된 모델의 파일 계약과 신규 고객 추론 검증은 [`final_model_report.md`](final_model_report.md)에 별도로 기록한다.
