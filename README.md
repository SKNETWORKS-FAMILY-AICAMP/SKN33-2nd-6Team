# 은행 고객 이탈 조기경보 및 유지전략 서비스

> 은행 CRM·고객 유지 담당자가 전체 이탈 현황을 파악하고, 한정된 상담 인력을 위험도가 높은 고객에게 우선 배분하며, 집단·개인별 예측 근거에 맞춘 유지 활동을 설계하도록 돕는 의사결정 지원 프로젝트입니다.

## 한눈에 보기

| 항목 | 최종 내용 |
| --- | --- |
| 데이터 | Kaggle Playground Series S4E1 은행 고객 이탈 데이터, 165,034행 × 14열 |
| Target | Exited: 1=이탈, 0=유지 |
| 이탈률 | 21.16% (34,921명) |
| 모델 입력 | 신용점수·국가·성별·연령·거래기간·잔액·상품수·카드·활동성·추정연봉 10개 |
| 최종 모델 | 튜닝된 CatBoost + LightGBM + XGBoost 확률 동일가중 앙상블 |
| 모델 선정 지표 | ROC-AUC 1순위, PR-AUC 2순위 |
| 확률 보정 | raw 확률 유지: Platt·Isotonic보다 Brier/Log loss가 좋았음 |
| 현재 앱 운영 기준 | FN 비용을 FP의 3배로 둔 threshold 0.23210 |
| 봉인 Test 확률 성능 | ROC-AUC 0.89050 · PR-AUC 0.73149 · Brier 0.09772 |
| 현재 운영 기준의 Test 참고값 | Accuracy 0.82701 · Precision 0.56672 · Recall 0.77477 · F1 0.65461 |
| 설명 모델 | 최종 3모델 앙상블 확률을 직접 설명하는 permutation SHAP |
| 서비스 | v2 모델로 고정된 Streamlit 의사결정 지원 화면 |

빠른 실행은 [SETUP_GUIDE.md](./SETUP_GUIDE.md)를 참고합니다.

## 1. 문제 정의

### 1.1 분석 대상과 목적

이 데이터의 한 행은 한 고객의 현재 신용·거래·활동 상태를 나타냅니다. 목표는 Exited=1인 고객에게 더 높은 이탈확률을 부여하고, 그 결과를 다음 의사결정에 연결하는 것입니다.

1. 어떤 고객 집단에서 실제 이탈이 많이 발생하는가?
2. 모델이 어떤 고객을 우선 관리 대상으로 선별하는가?
3. 상담 인력 규모에 따라 상위 몇 %까지 관리해야 하는가?
4. 집단·개인별로 어떤 요인이 예측위험을 높이거나 낮추는가?
5. 그 근거를 어떤 확인 질문과 유지 활동으로 연결할 수 있는가?

예측확률과 SHAP은 자동 거절이나 차별적 처우를 위한 점수가 아니라, 상담 우선순위와 추가 확인 항목을 정하는 보조 정보입니다.

### 1.2 왜 분석을 다시 수행했는가

초기 v1 RandomForest 모델은 Isotonic 보정과 낮은 threshold를 통해 높은 Recall을 보였습니다. 다만 기존 Validation이 모델 선택, 보정 학습, threshold 탐색에 반복 사용됐고 Test도 중간 단계에서 확인되어 결과가 낙관적으로 보일 위험이 있었습니다.

v2에서는 다음 원칙으로 전 과정을 다시 설계했습니다.

- Test 20%를 가장 먼저 분리하고 최종 평가 전까지 봉인
- 모델·피처·파라미터 선택, 확률 보정, threshold 결정을 서로 다른 데이터 역할로 분리
- 모든 학습형 전처리를 CV의 train fold 안에서만 적합
- threshold 0.5의 Recall보다 모델 자체의 순위 판별력인 ROC-AUC를 우선 개선
- 모델·보정·운영 정책을 고정한 뒤 Test를 단 한 번 평가

## 2. 데이터 설명

### 2.1 Data Card

| 항목 | 내용 |
| --- | --- |
| 데이터 이름 | Binary Classification with a Bank Churn Dataset |
| 출처 | [Kaggle Playground Series S4E1](https://www.kaggle.com/competitions/playground-series-s4e1) |
| 파일 | data/raw/train.csv |
| 크기 | 165,034행 × 14열 |
| 분석 단위 | 고객 레코드 1행 |
| Target | Exited |
| 클래스 | 유지 130,113명(78.84%) · 이탈 34,921명(21.16%) |
| 결측 | 0건 |
| 완전 중복행 | 0건 |
| 데이터 성격 | 원 은행 이탈 데이터의 분포를 학습한 생성모델 기반 합성 데이터 |
| 예측 시점 | 날짜 정보가 없는 정적 스냅샷이므로 “현재 정보 기준 위험 분류”로 해석 |

“원본 1만 고객을 단순히 16만 행으로 복제했다”는 생성 이력은 확인되지 않았으므로 전제로 사용하지 않습니다. CustomerId가 반복된다는 관찰과 합성 데이터라는 공식 설명만 구분해 기록합니다.

### 2.2 컬럼 명세

| 컬럼 | 유형 | 의미 | 사용 |
| --- | --- | --- | --- |
| id | 식별 | 행 식별 번호 | 제외 |
| CustomerId | 식별 | 고객 식별값 | 제외 |
| Surname | 식별/문자 | 성씨 | 제외 |
| CreditScore | 수치 | 신용점수(350~850) | 사용 |
| Geography | 범주 | France/Germany/Spain | 사용 |
| Gender | 범주 | Female/Male | 사용 |
| Age | 수치 | 연령(18~92) | 사용 |
| Tenure | 수치 | 거래기간(0~10) | 사용 |
| Balance | 수치 | 계좌잔액 | 사용 |
| NumOfProducts | 수치 | 이용 상품 수(1~4) | 사용 |
| HasCrCard | 이진 | 신용카드 보유 여부 | 사용 |
| IsActiveMember | 이진 | 활성회원 여부 | 사용 |
| EstimatedSalary | 수치 | 추정연봉 | 사용 |
| Exited | Target | 1=이탈, 0=유지 | 정답 |

CustomerId는 23,221개의 값이 165,034행에 반복되고 한 ID가 최대 121회 등장합니다. Surname도 2,797개 값이 반복됩니다. 이 반복 구조가 실제 동일 고객을 뜻하는지 생성 과정에서 재사용된 값인지 확인할 수 없어, 두 컬럼 모두 모델 입력과 최종 CV 분할 기준에서 제외했습니다.

## 3. 평가 지표와 우선순위

Accuracy 하나로 결론 내리지 않습니다. 지표는 역할에 따라 나눕니다.

| 우선순위 | 지표 | 사용 단계 | 해석 |
| --- | --- | --- | --- |
| 1 | ROC-AUC | 피처·모델·튜닝·앙상블 선정 | 임의의 이탈 고객을 유지 고객보다 높은 위험도로 정렬할 능력 |
| 2 | PR-AUC | 모델 선정 보조·이탈자 관리 품질 | 여러 threshold에서 Precision과 Recall의 조합 |
| 3 | Precision·Recall·F1·혼동행렬 | 운영 threshold 선정 | 상담 효율, 이탈자 포착, 두 지표의 균형과 실제 인원 |
| 4 | Brier score·Log loss·ECE | 확률 보정 검증 | 예측확률 자체가 실제 빈도와 얼마나 일치하는지 |
| 5 | Top-K Precision·Recall·Lift | 상담 인력 배분 | 상위 K% 관리 시 실제 이탈자를 얼마나 효율적으로 포착하는지 |
| 참고 | Accuracy | 결과 보고 | 다수 클래스 비중의 영향을 받으므로 단독 사용 금지 |

ROC-AUC는 이 대회의 공식 평가 방향과 고객 우선순위 정렬 목적에 맞습니다. PR-AUC의 무작위 기준은 양성 비율에 영향을 받으므로 이 데이터에서는 약 0.2116과 비교합니다. Precision·Recall·F1은 threshold가 달라지면 바뀌지만 ROC-AUC와 PR-AUC는 특정 운영 threshold에 종속되지 않습니다.

### 3.1 처음 보는 사람을 위한 지표 읽는 법

- **예측확률**은 모델이 한 고객에게 부여한 이탈 위험 점수입니다. 예를 들어 0.20은 20%를 뜻하지만, 그 고객이 반드시 이탈한다는 뜻은 아닙니다.
- **ROC-AUC**는 이탈 고객을 유지 고객보다 위쪽에 정렬하는 능력입니다. 0.5는 무작위 수준이고 1에 가까울수록 좋습니다.
- **PR-AUC**는 실제 이탈 고객을 찾는 과정에서 Precision과 Recall이 얼마나 잘 유지되는지 봅니다. 이탈 고객처럼 상대적으로 적은 집단에 더 집중한 지표입니다.
- **Precision**은 모델이 “관리 필요”라고 고른 고객 중 실제 이탈 고객의 비율입니다. 높을수록 상담 인력의 낭비가 줄어듭니다.
- **Recall**은 실제 이탈 고객 중 모델이 찾아낸 비율입니다. 높을수록 놓치는 이탈 고객이 줄어듭니다.
- **F1**은 Precision과 Recall의 균형을 하나의 값으로 요약합니다.
- **Brier score**는 예측확률과 실제 결과(이탈 1, 유지 0)의 평균 제곱오차입니다. 0에 가까울수록 확률이 정확합니다.
- **Threshold**는 예측확률을 실제 업무 대상으로 바꾸는 경계선입니다. 모델이 같아도 threshold를 낮추면 더 많은 이탈자를 찾는 대신 불필요한 상담이 늘어날 수 있습니다.

즉 ROC-AUC·PR-AUC는 주로 **위험 고객을 올바른 순서로 세우는 능력**, Brier score는 **표시된 확률을 믿을 수 있는 정도**, Precision·Recall·F1은 **선택한 운영 기준으로 실제 누구를 관리하게 되는지**를 설명합니다.

## 4. 데이터 분리와 누수 방지

~~~mermaid
flowchart LR
    A["전체 165,034"] --> B["Development 132,027"]
    A --> T["Sealed Test 33,007"]
    B --> M["Model selection 105,621"]
    B --> C["Calibration 13,203"]
    B --> H["Threshold validation 13,203"]
    M --> S["01~06 모델·피처·튜닝·앙상블"]
    C --> P["07 확률 보정 비교"]
    H --> O["08 운영 threshold·Top-K"]
    S --> R["Model selection + Calibration 118,824 최종 재학습"]
    P --> R
    R --> F["모델·피처·가중치·보정·정책 고정"]
    F --> T
~~~

| Partition | 행 수 | 전체 대비 | 역할 |
| --- | ---: | ---: | --- |
| Model selection | 105,621 | 64% | CV 기반 모델·피처·하이퍼파라미터·앙상블 선택 |
| Calibration reserved | 13,203 | 8% | raw·Platt·Isotonic 비교, 이후 최종 재학습에 편입 |
| Threshold reserved | 13,203 | 8% | threshold·Top-K·ROI 정책 선택, 모델 학습에는 미사용 |
| Sealed Test | 33,007 | 20% | 모든 결정을 고정한 뒤 최종 1회 평가 |

- Exited 비율을 유지하는 stratified random split, random_state=42를 사용했습니다.
- 분할 인덱스와 데이터 SHA-256을 저장해 동일한 데이터·설정에서만 재사용했습니다.
- Test의 피처와 정답은 모델 개발 단계에서 불러오지 않았습니다.
- Calibration 데이터에서 보정법을 비교한 뒤 같은 데이터로 threshold를 찾지 않았습니다.
- CustomerId Group CV도 탐색했지만 “반복 ID=동일 고객”이라는 생성 가정을 확인할 수 없어 최종 절차에서는 ordinary Stratified CV를 채택했습니다.

## 5. EDA와 전처리

### 5.1 주요 EDA

| 관찰 | 수치 | 모델링·서비스 결정 |
| --- | --- | --- |
| 전체 이탈률 | 21.16% | Accuracy 단독 사용 금지, PR-AUC와 Recall 병행 |
| Germany 이탈률 | 37.90% | 국가별 현황과 세그먼트 성능을 별도로 표시 |
| France / Spain | 16.53% / 17.22% | Germany와 큰 차이가 있으나 인과로 단정하지 않음 |
| 상품 1개 / 2개 | 34.71% / 6.04% | NumOfProducts를 핵심 비선형 신호로 확인 |
| 상품 3개 / 4개 | 88.25% / 87.58% | 매우 높은 위험이나 전체 표본이 작아 표본수와 함께 해석 |
| 비활성 / 활성 | 29.71% / 12.53% | IsActiveMember와 상품 수를 함께 확인 |
| Female / Male | 27.97% / 15.91% | 집단 차이는 표시하되 개인 원인으로 해석하지 않음 |
| 잔액 0 | 전체의 54.32% | 결측이 아니라 실제 0으로 유지 |

연령은 단순 선형이 아니라 50대에서 위험이 정점에 가까운 형태를 보였습니다. Sealed Test에서 실제 이탈률은 18~29세 8.27%, 30~39세 10.90%, 40~49세 35.18%, 50~59세 60.60%, 60세 이상 34.25%였습니다.

### 5.2 전처리

- 원본을 분리한 뒤 전처리기를 train fold에만 fit했습니다.
- 결측은 없지만 재사용 안정성을 위해 수치형 median, 범주형 most_frequent imputer를 Pipeline에 포함했습니다.
- LightGBM·XGBoost·선형 모델은 Geography와 Gender를 OneHotEncoder(handle_unknown="ignore")로 처리했습니다.
- Logistic Regression·KNN·Linear SVM만 수치형 StandardScaler를 사용했습니다.
- 트리 모델에는 불필요한 스케일링을 적용하지 않았습니다.
- CatBoost는 Geography와 Gender를 native categorical feature로 전달했습니다.
- SMOTE와 전체 데이터 사전 스케일링은 사용하지 않았습니다.
- id, CustomerId, Surname은 production 모델에서 제외했습니다.

## 6. 모델 개발 전 과정

### 6.1 단계별 실험

| 단계 | 파일 | 수행 내용 | 결론 |
| --- | --- | --- | --- |
| 01 | 01_data_split_and_baseline_cv.ipynb | Test 봉인, 7개 모델 Stratified 5-fold 비교 | CatBoost·LightGBM·XGBoost를 후보로 유지 |
| 02 | 02_feature_engineering_cv.ipynb | 구간·비선형·상호작용·비율·로그 ablation | 최고 개선 +0.000016, 원본 10개 유지 |
| 03 | 03_variable_selection_cv.ipynb | Elastic Net·트리 중요도 기반 nested selection | 변수 선택 이득 없음 |
| 04 | 04_group_cv_feature_selection.ipynb | 효과크기·카이제곱·MI·Ridge/Lasso/Elastic Net 검증 | 복잡한 피처보다 원본 10개가 안정적 |
| 05 | 05_hyperparameter_tuning.ipynb | Optuna, 5-fold ROC-AUC objective | 세 부스팅 모델 모두 개선 |
| 06 | 06_statistical_ensemble.ipynb | 2×5 repeated Stratified CV, 가중치 70개와 rank average | 3모델 동일가중 채택 |
| 07 | 07_probability_calibration.ipynb | raw·Platt·Isotonic cross-fitting 비교 | raw 확률 유지 |
| 08 | 08_threshold_topk_roi_age.ipynb | threshold·Top-K·ROI·연령 효과·최종 refit·Test 잠금 | 모델과 운영 정책 고정 후 Test 1회 |
| 설명 | src/explain_v2.py | 최종 앙상블 probability permutation SHAP | 전역·집단·개인 설명을 같은 모델에 연결 |

### 6.2 Baseline 7개 모델

Model-selection 105,621행의 동일한 5개 fold에서 비교했습니다. 아래 Accuracy·Precision·Recall·F1은 기본 분류 기준의 참고값이고 선정 우선순위는 ROC-AUC입니다.

| 모델 | ROC-AUC | PR-AUC | F1 |
| --- | ---: | ---: | ---: |
| CatBoost | **0.889123** | **0.730314** | 0.631596 |
| LightGBM | 0.888879 | 0.729988 | 0.638298 |
| XGBoost | 0.888469 | 0.729287 | 0.638551 |
| Random Forest | 0.874420 | 0.701525 | 0.616682 |
| KNN | 0.870148 | 0.696066 | 0.606919 |
| Linear SVM | 0.819306 | 0.590577 | 0.465643 |
| Logistic Regression | 0.818867 | 0.594473 | 0.496489 |

세 부스팅 모델의 차이가 작고 서로 다른 학습 구조가 앙상블 다양성을 줄 수 있어 모두 다음 단계로 보냈습니다.

### 6.3 Feature Engineering과 변수 선택

실험한 피처는 AgeBand·AgeSquared 같은 비선형/구간, Geography×Gender·상품수×활동성 같은 상호작용, BalancePerProduct·BalanceSalaryRatio·TenureAgeRatio 같은 비율, 로그 변환 등이었습니다.

최고 결과는 CatBoost ratios/logs ROC-AUC 0.889139로 baseline 대비 +0.000016에 불과했습니다. 트리 모델은 단조 변환, 구간, 단순 상호작용을 자체 분할로 이미 표현할 수 있어 수작업 피처가 새 정보를 거의 더하지 못했습니다. 모든 파생피처를 함께 넣으면 중복 표현과 분할 후보만 늘어 성능이 하락했습니다.

Elastic Net, Lasso, Ridge, Mutual Information, 카이제곱, 효과크기, 트리 gain 선택도 비교했지만 원본 10개를 이기지 못했습니다. 초기 탐색에서 Surname 메타피처가 PR-AUC를 높였으나 반복 합성 구조 의존과 개인정보·일반화 위험 때문에 최종 후보에서 제외했습니다.

“피처 엔지니어링이 성능을 올리지 못했다”는 것도 검증 결과입니다. 이 프로젝트에서는 더 많은 피처보다 누수 없는 검증과 튜닝·앙상블이 더 유효했습니다.

### 6.4 Optuna 하이퍼파라미터 튜닝

Optuna objective는 model-selection partition의 5-fold ROC-AUC만 사용했습니다. Calibration, threshold, Test는 trial 선택에 사용하지 않았습니다.

| 모델 | Baseline ROC-AUC | Tuned ROC-AUC | 변화 | 개선 fold |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.888469 | **0.889491** | +0.001022 | 5/5 |
| CatBoost | 0.889123 | 0.889452 | +0.000329 | 5/5 |
| LightGBM | 0.888879 | 0.889408 | +0.000529 | 4/5 |

최종 반복 수는 CatBoost 395, LightGBM 624, XGBoost 349입니다. 전체 파라미터와 Optuna study 재현 방법은 [modeling_v2 상세 기록](./notebooks/modeling_v2/MODEL_VALIDATION_V2_DETAILED_KR.md)과 05 노트북에 있습니다.

### 6.5 앙상블

05 OOF에서 탐색한 가중치는 최고 단일 모델보다 약 +0.00022 개선됐습니다. 같은 OOF에서 가중치를 선택한 과적합을 피하려고 06에서 2×5 repeated Stratified CV로 다시 확인했습니다.

| 후보 | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| Cat 0.3 / LGB 0.5 / XGB 0.2 | **0.889779** | **0.731704** |
| Cat/LGB/XGB 각 1/3 | 0.889762 | 0.731683 |
| 단일 LightGBM | 0.889662 | 0.731320 |

탐색 가중치가 동일가중보다 ROC-AUC +0.000017만 높아 사전 최소 개선 기준 0.0001을 통과하지 못했습니다. 복잡도와 재현성을 고려해 세 모델 확률의 단순 평균을 채택했습니다.

### 6.6 확률 보정

Calibration reserved 13,203행에서 5-fold cross-fitting으로 비교했습니다.

**확률 보정(calibration)**은 모델이 출력한 점수를 실제 발생 빈도에 맞추는 과정입니다. 예를 들어 예측확률이 20%인 고객 100명을 모았을 때 실제로 약 20명이 이탈한다면 20%라는 숫자가 비교적 잘 보정된 것입니다. 위험 순서를 잘 매기는 모델도 20%를 지나치게 높거나 낮게 출력할 수 있으므로 ROC-AUC와 별도로 확인해야 합니다.

- **raw**: 앙상블이 출력한 원래 확률을 그대로 사용
- **Platt**: 로지스틱 함수로 확률을 부드럽게 다시 조정
- **Isotonic**: 정해진 함수 모양 없이 단조 증가 관계를 학습해 더 유연하게 조정

보정은 무조건 추가한다고 좋아지는 단계가 아닙니다. 별도 데이터에서 Brier score와 Log loss가 실제로 개선될 때만 채택합니다.

| 방법 | Brier ↓ | Log loss ↓ | ECE ↓ | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | **0.098762** | **0.321924** | 0.006834 | **0.727861** | **0.887316** |
| Platt | 0.098795 | 0.322090 | **0.006790** | 0.727580 | 0.887149 |
| Isotonic | 0.099203 | 0.324567 | 0.006915 | 0.719594 | 0.885210 |

Platt는 ECE만 미세하게 낮았고 Brier와 Log loss가 악화됐습니다. Isotonic은 순위 지표까지 손상했습니다. 따라서 별도 calibrator를 추가하지 않고 raw 앙상블 확률을 사용합니다. Brier score는 필수 장식이 아니라 “20% 예측확률을 실제 20% 위험으로 해석해도 되는지”를 점검하는 확률 품질 지표로 사용했습니다.

### 6.7 Threshold와 운영 정책

Threshold는 모델 성능 자체가 아니라 어떤 고객을 실제 관리 대상으로 지정할지 정하는 운영 기준입니다. 독립 threshold-validation 13,203행에서 여러 정책을 비교했습니다.

| 정책 | Threshold | 대상 비율 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기본 0.5 | 0.50000 | 15.67% | 0.7419 | 0.5494 | 0.6313 |
| F1 최대 | 0.30857 | 23.99% | 0.6206 | 0.7037 | **0.6595** |
| Recall 80% 이상 | 0.20781 | 31.38% | 0.5397 | 0.8003 | 0.6447 |
| FN:FP=3:1 비용 최소 | **0.23210** | **29.28%** | **0.5618** | **0.7774** | **0.6523** |
| FN:FP=5:1 비용 최소 | 0.14912 | 38.46% | 0.4734 | 0.8604 | 0.6108 |

분석 파이프라인의 최초 봉인 Test 정책은 Recall 80% 이상인 0.20781이었습니다. 이후 팀은 기존 모델과 같은 오류비용 가정으로 비교하고 상담 효율을 높이기 위해, 같은 독립 threshold-validation에서 계산된 FN:FP=3:1 정책 0.23210을 현재 앱 운영 기준으로 채택했습니다. 이 값은 Test에서 재탐색한 값이 아닙니다.

## 7. 최종 모델과 Test 결과

### 7.1 최종 모델 계약

- 피처: 원본 10개
- 제외: id, CustomerId, Surname
- 모델: tuned CatBoost + LightGBM + XGBoost
- 가중치: 각 1/3
- Calibration: raw
- 최종 학습: Model selection + Calibration = 118,824행
- 운영 threshold: 0.2320968952, FN:FP=3:1
- 모델 SHA-256: 0ef9a30193de747c995dbcdfd7e02e0d5f3f36985f3687bce630b3f93f3a32a6

모델·피처·가중치·보정법이 바뀌면 확률 분포도 달라지므로 threshold를 그대로 재사용하면 안 됩니다.

### 7.2 Threshold와 무관한 확률 성능

| 지표 | Sealed Test |
| --- | ---: |
| ROC-AUC | **0.890498** |
| PR-AUC | **0.731492** |
| Brier score | **0.097719** |
| Log loss | **0.318452** |

Threshold-validation ROC-AUC 0.890460과 Test 0.890498이 거의 같아 동일 분포에서 뚜렷한 과적합 징후는 확인되지 않았습니다.

### 7.3 최초 봉인 정책과 현재 앱 정책

| 구분 | Threshold | 대상 비율 | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 최초 Test 평가: Recall 80% 정책 | 0.20781 | 31.14% | 0.81422 | 0.54144 | 0.79696 | 0.64481 |
| 현재 앱 참고: FN:FP=3:1 정책 | 0.23210 | 28.93% | **0.82701** | **0.56672** | 0.77477 | **0.65461** |

현재 정책은 관리 대상 수를 줄이고 Precision·Accuracy·F1을 높이는 대신 Recall이 약 2.22%p 낮아지는 선택입니다. 정책 변경은 모델을 다시 학습한 것이 아니라 같은 확률을 다른 기준으로 분류한 것입니다.

### 7.4 v1과 v2 비교

동일한 Test 행에서 현재 비용 정책을 적용한 비교입니다.

| 모델 | ROC-AUC | PR-AUC | Brier ↓ | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 RandomForest + Isotonic | 0.88479 | 0.69584 | 0.10122 | 0.55304 | **0.77864** | 0.64673 |
| **v2 3모델 앙상블** | **0.89050** | **0.73149** | **0.09772** | **0.56672** | 0.77477 | **0.65461** |

v2는 Recall이 0.39%p 낮지만 순위 판별력, 양성 탐지 품질, 확률 품질, Precision과 F1에서 우세합니다. 무엇보다 모델 선정부터 Test까지 역할을 분리한 검증 절차가 더 엄격해 최종 서비스 모델로 채택했습니다. Streamlit의 모델 토글은 제거됐고 v2만 사용합니다.

## 8. Top-K 상담 인력 전략

현재 운영 threshold와 별도로, 상담 가능 인원이 정해졌다면 예측확률 상위 K%를 직접 선택할 수 있습니다.

| 관리 범위 | 대상 고객 | 실제 이탈자 포착 | Precision | Recall | Lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| 상위 5% | 1,651명 | 1,515명 | 91.76% | 21.69% | 4.34배 |
| 상위 10% | 3,301명 | 2,774명 | 84.04% | 39.72% | 3.97배 |
| 상위 15% | 4,952명 | 3,760명 | 75.93% | 53.84% | 3.59배 |
| 상위 20% | 6,602명 | 4,497명 | 68.12% | 64.39% | 3.22배 |
| 상위 30% | 9,903명 | 5,496명 | 55.50% | 78.69% | 2.62배 |

예를 들어 상위 10% 정책은 상담 효율이 높지만 전체 이탈자의 약 60%를 놓칩니다. 상위 30%는 약 79%를 포착하지만 상담 대상 중 비이탈 고객도 늘어납니다. Streamlit “성능과 운영 기준” 화면은 이 트레이드오프를 인력 규모와 함께 보여줍니다.

## 9. SHAP 모델 설명

### 9.1 SHAP이란? Feature importance와 무엇이 다른가?

**SHAP**은 한 예측값을 기준확률과 각 Feature의 기여도로 나누어 설명하는 방법입니다. 예를 들어 기준 이탈확률이 20%이고 특정 고객의 최종 확률이 35%라면, 상품 수가 +10%p, 연령이 +8%p, 활동 여부가 -3%p처럼 어떤 값이 확률을 올리고 내렸는지 보여줍니다. 모든 기여도를 기준확률에 더하면 최종 예측확률로 돌아와야 합니다.

| 구분 | 일반적인 Feature importance | SHAP |
| --- | --- | --- |
| 주된 질문 | 모델이 전체적으로 어떤 변수를 많이 사용했는가? | 이 고객·집단의 확률이 왜 높거나 낮은가? |
| 결과 범위 | 주로 전체 모델 기준 | 개인·집단 기준으로 계산하고 전체로 집계 가능 |
| 방향 | 중요도 크기는 알지만 위험 증가·감소 방향은 보통 알기 어려움 | 양수는 이탈확률 증가, 음수는 감소 방향 |
| 고객별 설명 | 어려움 | 가능 |
| 모델 간 비교 | 알고리즘마다 중요도 정의가 다를 수 있음 | 같은 최종 예측함수를 직접 설명 가능 |

이 프로젝트의 “전역 SHAP 중요도”는 개인별 SHAP의 절댓값을 평균낸 값입니다. 따라서 일반 Feature importance처럼 전체 순위를 보여주면서도, 필요하면 같은 계산 체계로 집단과 개인의 방향·크기까지 내려가 확인할 수 있습니다. 다만 SHAP은 모델이 **무엇을 근거로 예측했는지** 설명할 뿐, 실제 이탈의 원인이나 해당 요인을 바꿨을 때의 효과를 증명하지 않습니다.

### 9.2 왜 permutation SHAP인가

최종 예측은 세 모델 확률의 평균이므로 CatBoost 하나만 설명하면 실제 서비스 확률과 설명 대상이 달라집니다. src/explain_v2.py는 최종 bundle.predict_probability을 직접 호출하는 interventional Monte Carlo permutation SHAP을 구현합니다.

쉽게 말하면 대표 고객 데이터에서 시작해 한 고객의 Feature를 하나씩 여러 순서로 바꿔 넣고, 그때마다 최종 앙상블 확률이 얼마나 변하는지 반복 측정해 평균냅니다. 이 방식은 세 모델 내부 구조가 달라도 실제 서비스가 출력한 최종 확률 자체를 설명할 수 있습니다.

- 기준 모집단: 최종 학습 모집단 118,824행
- background: 고정 100행
- 전역 설명 표본: 200행
- permutation: 5회, forward/reverse 총 10개 경로
- 설명 단위: 이탈확률 변화량
- 최대 additivity 오차: 2.22e-16
- Test와 threshold-validation은 SHAP background 생성에 사용하지 않음

### 9.3 전역 중요도

| 순위 | Feature | 평균 절대 SHAP | 전체 중요도 비중 |
| --- | --- | ---: | ---: |
| 1 | NumOfProducts | 0.11585 | 30.17% |
| 2 | Age | 0.09157 | 23.85% |
| 3 | IsActiveMember | 0.06169 | 16.07% |
| 4 | Gender | 0.03342 | 8.70% |
| 5 | Geography | 0.03226 | 8.40% |
| 6 | Balance | 0.02213 | 5.76% |

Germany의 실제 이탈률이 높더라도 Geography가 항상 1위가 되는 것은 아닙니다. 전역 SHAP은 모든 고객에서 해당 변수가 최종 확률을 평균적으로 얼마나 바꿨는지 측정하며, 상품 수와 연령이 더 큰 변화를 만들었습니다. 특정 Germany 고객의 개별 SHAP에서는 지역 기여가 크게 나타날 수 있습니다.

### 9.4 설명 범위

- 전역 SHAP: 전체 모델이 어떤 Feature에 많이 의존하는지 설명
- 집단 SHAP: 선택한 세그먼트의 평균확률이 기준 모집단과 다른 이유 설명
- 개인 SHAP: 한 고객의 입력값이 기준확률에서 최종확률로 이동한 이유 설명

SHAP은 예측 근거이지 이탈의 원인이나 개입 효과가 아닙니다. 권장 액션은 양(+)의 SHAP 상위 요인을 상담 가설과 확인 항목으로 번역한 것이며, 실제 효과는 개입군·비교군으로 검증해야 합니다.

## 10. Streamlit 서비스

현재 서비스는 v2 최종 모델로 고정되어 있습니다.

| 화면 | 사용자 질문 | 주요 기능 |
| --- | --- | --- |
| 서비스 안내 | 무엇을 어떤 순서로 보면 되는가? | 목적, 3단계 고객 관리 흐름, sealed Test 진단 고객 요약, 핵심 운영 기준 |
| 세그먼트 전략 | 어느 집단에서 이탈이 많고 어디에서 놓치는가? | 연령·지역·성별·상품수·활동 여부별 실제/탐지/누락 현황과 대응 방향 |
| 고객 이탈 진단 | 선택한 집단·개인·신규 고객은 왜 위험한가? | 집단 필터와 목록, ID 조회, 신규 입력, 앙상블 SHAP, 권장 액션 |
| 고위험군 관리 대상 | 누구에게 먼저 연락할 것인가? | 전체 예측확률, 위험 순위, 관리 대상 목록, 개인 진단 연결 |
| 모델 설명 | 모델은 전반적으로 무엇을 보는가? | 전역 permutation SHAP와 해석 주의 |
| 성능과 운영 기준 | threshold와 상담 인원을 어떻게 정할 것인가? | ROC/PR/Brier, 정책별 threshold, Precision-Recall, Top-K |
| 분석 과정 | 이 모델을 어떻게 만들고 검증했는가? | 분리·baseline·튜닝·앙상블·보정·Test 흐름 |

Streamlit은 모델을 다시 학습하지 않습니다. 저장된 v2 artifact를 src/predict_v2.py로 불러와 예측하고 같은 bundle을 SHAP 설명에 사용합니다.

## 11. 프로젝트 구조

~~~text
2nd_project_team6/
├── README.md
├── SETUP_GUIDE.md
├── requirements.txt
├── data/raw/train.csv
├── notebooks/modeling_v2/
│   ├── 01_data_split_and_baseline_cv.ipynb
│   ├── 02_feature_engineering_cv.ipynb
│   ├── 03_variable_selection_cv.ipynb
│   ├── 04_group_cv_feature_selection.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   ├── 06_statistical_ensemble.ipynb
│   ├── 07_probability_calibration.ipynb
│   ├── 08_threshold_topk_roi_age.ipynb
│   ├── final_model_evaluation.py
│   ├── MODEL_VALIDATION_V2_SUMMARY_KR.md
│   └── MODEL_VALIDATION_V2_DETAILED_KR.md
├── models/
│   ├── churn_pipeline.joblib          # 비교 재생성에만 필요한 v1 모델, Git 제외
│   └── v2/
│       └── churn_pipeline_v2.joblib   # Streamlit 최종 모델, Git 제외
├── artifacts/
│   ├── v2_own/                        # v2 단계별 요약
│   ├── v2_comparison/                 # generate_v2_comparison.py가 만든 동일 Test 비교
│   │   ├── metrics_comparison.csv
│   │   ├── topk_comparison.csv
│   │   └── segment_*_comparison.csv
│   └── v2_shap/                       # ensemble SHAP background·중요도·manifest
├── src/
│   ├── paths.py
│   ├── predict_v2.py
│   └── explain_v2.py
├── scripts/
│   └── generate_v2_comparison.py      # 동일 Test의 지표·Top-K·세그먼트 비교 재생성
└── streamlit_app/
    ├── app.py
    ├── common.py
    └── pages/
~~~

## 12. 실행

~~~bash
git clone https://github.com/naeuneo/2nd_project_team6.git
cd 2nd_project_team6
pip install -r requirements.txt
streamlit run streamlit_app/app.py
~~~

실행 전에 팀 공유 모델 churn_pipeline_v2.joblib을 models/v2/에 배치해야 합니다. 상세한 가상환경, PyCharm, 모델 재현, 오류 해결 방법은 [SETUP_GUIDE.md](./SETUP_GUIDE.md)에 있습니다.

## 13. 재현 자료

`artifacts/v2_comparison`은 손으로 수정하는 고정 표가 아니라 다음 스크립트가 동일한 sealed Test에서 다시 계산한 결과입니다.

~~~bash
python scripts/generate_v2_comparison.py
~~~

이 스크립트는 `metrics_comparison.csv`, `topk_comparison.csv`, 연령·성별·지역·상품 수 세그먼트 비교 CSV와 비용정책 확인 자료를 함께 갱신합니다. 활동 여부 세그먼트는 Streamlit이 같은 sealed Test 예측에서 실시간 계산하므로 별도 CSV가 없습니다. 실행에는 비교 대상인 v1 모델 `models/churn_pipeline.joblib`과 재학습 직후의 v2 파일 `notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_refit_ensemble.joblib`이 모두 필요합니다. 앱만 실행할 때는 v1 모델이나 이 스크립트가 필요하지 않습니다.

- [modeling_v2 실행 안내](./notebooks/modeling_v2/README.md)
- [모델 재검증 요약](./notebooks/modeling_v2/MODEL_VALIDATION_V2_SUMMARY_KR.md)
- [모델 재검증 상세 기록](./notebooks/modeling_v2/MODEL_VALIDATION_V2_DETAILED_KR.md)
- [최종 Test 지표](./notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/sealed_test_metrics.csv)
- [최종 Top-K 지표](./notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/sealed_test_top_k.csv)
- [현재 앱 운영 정책](./artifacts/v2_own/09_adopted_policy.json)
- [v1/v2 비교 산출물 생성 스크립트](./scripts/generate_v2_comparison.py)
- [동일 Test 모델 비교 지표](./artifacts/v2_comparison/metrics_comparison.csv)
- [앙상블 SHAP manifest](./artifacts/v2_shap/ensemble_shap_manifest.json)

## 14. 한계와 주의사항

1. 합성 데이터에서 얻은 성능이 실제 은행 고객에게 그대로 일반화된다고 볼 수 없습니다.
2. 날짜와 관찰·결과 기간이 없어 미래 N개월 이탈을 예측하는 모델로 해석할 수 없습니다.
3. Stratified random Test는 같은 분포의 일반화만 확인하며 시간 이동·외부 은행 성능을 보장하지 않습니다.
4. CustomerId와 Surname의 반복 생성 구조를 확인할 수 없어 식별 피처로 사용하지 않았습니다.
5. Test는 이미 개봉됐습니다. Test 결과나 오류 사례를 이용해 모델·피처·파라미터를 다시 튜닝하면 안 됩니다. 추가 개발에는 새로운 외부 holdout이 필요합니다.
6. FN:FP=3:1은 실제 비용자료가 아닌 팀의 운영 가정입니다. 실제 고객가치·접촉비용·혜택비용·유지 성공률이 확보되면 다시 산정해야 합니다.
7. 18~29세, 상품 2개 고객 등 일부 세그먼트에서 Recall이 낮습니다. 전체 평균만으로 취약 집단의 성능을 가리지 않습니다.
8. SHAP과 세그먼트 차이는 연관성이지 인과관계가 아닙니다.

## 15. Git 협업 원칙

- main에 직접 작업하지 않습니다.
- 최신 origin/main에서 기능 브랜치를 새로 만듭니다.
- 코드·산출물·README의 지표를 함께 갱신합니다.
- 모델, 가상환경, API Key, 비밀번호, 불필요한 대용량 중간 산출물은 커밋하지 않습니다.
- Pull Request에서 전체 앱 실행과 주요 수치를 검토한 뒤 병합합니다.

## 16. 참고

- 데이터: [Kaggle Playground Series S4E1](https://www.kaggle.com/competitions/playground-series-s4e1)
- 평가 지표: [scikit-learn Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- 주요 라이브러리: scikit-learn, CatBoost, LightGBM, XGBoost, Optuna, Streamlit, Plotly, pandas, joblib

프로젝트 코드는 교육 목적의 팀 프로젝트입니다. 데이터 사용과 재배포는 Kaggle 대회 규칙을 별도로 확인해야 합니다.
