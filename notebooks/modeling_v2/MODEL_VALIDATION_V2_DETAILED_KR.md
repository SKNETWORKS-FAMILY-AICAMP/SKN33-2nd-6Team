# 고객 이탈 예측 모델 재분석 상세 기록

> 문서 목적: 개인 복기, 팀원 검토, 향후 README·발표 자료 작성의 근거 문서  
> 최초 작성일: 2026-07-16 / 최종 갱신일: 2026-07-18  
> 공식 저장소: `C:\SKN_AI\2nd_project_team6`  
> 작업 브랜치: `feature/model-validation-v2`  
> 현재 완료 범위: 01~08, 최종 재학습, 봉인 Test 1회 평가  
> 현재 미수행: 팀 리뷰, Streamlit 연동 여부 결정, 커밋·푸시  
> Git 상태: 실험 파일은 아직 커밋·푸시하지 않음

> **문서 구조 안내:** 1~16장은 최초 PR-AUC 중심 실험의 상세 진행 이력입니다.
> 2026-07-17에 ROC-AUC를 1순위로 바꾸고 01부터 다시 실행했으며, 최종 의사결정과
> 수치는 문서 끝의 **17장 이후 최종 기록**이 우선합니다. 초기 CatBoost 제외와
> CustomerId Group CV 채택 결론은 최종 절차에서 철회했습니다.

---

## 1. 문서 요약

이번 재분석의 핵심 목적은 단순히 기존 Streamlit 모델보다 높은 숫자를 만드는
것이 아니라, 모델 선택부터 최종 평가까지 데이터 누수가 없는 절차를 만들고
그 절차 안에서 실제로 재현 가능한 성능 개선을 찾는 것이었습니다.

현재까지 얻은 가장 중요한 결론은 다음과 같습니다.

1. 기존 baseline의 PR-AUC 약 0.729는 CustomerId 중복만으로 부풀려진 결과가
   아니었습니다. CustomerId Group CV에서도 약 0.728을 유지했습니다.
2. 수작업 feature engineering과 변수 선택은 원본 10개 피처의 부스팅 모델을
   이기지 못했습니다.
3. Surname 메타피처는 random CV에서 PR-AUC를 약 0.011 높였지만, 합성 데이터의
   반복 Surname 구조에 의존하는 신호로 판단되어 production-safe 모델에서는
   제외했습니다.
4. Optuna 튜닝은 LightGBM과 XGBoost의 PR-AUC를 모든 fold에서 일관되게
   개선했습니다.
5. 현재 최고 단일 모델은 Tuned LightGBM이고, 단순한
   LightGBM+XGBoost 50:50 평균이 작은 추가 개선을 만들었습니다.
6. CatBoost는 계산시간이 약 13배 이상 길면서 성능과 앙상블 기여도가 낮아
   다음 단계부터 제외합니다.
7. Calibration, threshold, Test는 아직 남아 있습니다. 현재 결과를 최종
   Precision·Recall·F1로 해석하면 안 됩니다.

---

## 2. 왜 분석을 다시 수행했는가

### 2.1 기존 모델의 장점

기존 팀 Streamlit 모델은 다음 요소를 이미 포함하고 있었습니다.

- Logistic Regression, XGBoost, LightGBM, RandomForest 및 앙상블 비교
- 일부 하이퍼파라미터 탐색
- `class_weight` 또는 `scale_pos_weight`를 통한 불균형 대응
- Isotonic calibration
- FN:FP 비용 3:1을 반영한 threshold 탐색
- 세그먼트별 성능 분석
- Streamlit 화면과 SHAP 설명

따라서 기존 작업을 폐기한 것이 아니라, 기존 결과를 비교 기준으로 유지하면서
검증 설계를 더 엄격하게 다시 구성했습니다.

### 2.2 Validation 재사용 문제

기존 `src/train_ml.py` 흐름에서는 Validation이 다음 작업에 반복 사용됐습니다.

1. 모델별 하이퍼파라미터 탐색
2. 모델 선택
3. threshold 1차 탐색
4. Isotonic calibration 학습
5. 보정된 확률에서 threshold 재탐색

특히 calibration 모델을 Validation에 적합한 뒤 같은 Validation의 보정 확률로
threshold를 선택하면, calibration과 threshold가 같은 데이터의 우연한 패턴에
동시에 맞춰질 수 있습니다.

이 구조에서는 Validation 성능이 좋아 보여도 새로운 데이터에서 동일한 성능이
나올지 판단하기 어렵습니다.

### 2.3 Test 반복 확인 문제

기존 흐름은 중간 Test 스냅샷, calibration 전후 Brier score, calibration curve,
최종 세그먼트 분석 등 여러 단계에서 Test를 확인했습니다.

Test를 여러 의사결정 과정에서 확인하면, 직접 Test에 학습하지 않았더라도
사람의 모델 선택이 Test 결과에 적응하게 됩니다. 따라서 이번 재분석에서는
Test 행 인덱스만 저장하고 모델 선택 단계에서는 Test feature와 label을
불러오지 않는 정책을 적용했습니다.

### 2.4 합성 데이터 반복 구조

현재 데이터가 원본 약 1만 건 규모의 은행 고객 데이터를 약 16.5만 건으로
확장했을 가능성을 초기 가정으로 두었습니다. 다만 실제 생성 이력으로 확인된
사실은 아니므로 최종 분석에서는 이 가정을 검증 설계의 전제로 사용하지 않았습니다.

따라서 원본에서는 고유했을 수 있는 `CustomerId`가 반복되고, 같은 `Surname`도
train과 validation에 다수 중복됩니다.

일반적인 random CV에서는 같은 고객 ID나 성씨가 train과 validation에 동시에
들어갈 수 있습니다. 이때 모델이 고객의 일반적인 이탈 규칙보다 반복 식별자의
통계적 패턴을 학습할 위험이 있습니다.

### 2.5 지표 해석 문제

기존 Streamlit 모델의 높은 Recall은 좋은 결과지만, 다음 요소가 함께 반영된
운영 지표입니다.

- RandomForest `class_weight="balanced"`
- Isotonic calibration
- 기본 0.5보다 낮은 threshold 0.2

반면 새 baseline 모델의 Recall은 threshold 0.5에서 계산됐습니다.
따라서 Recall만 직접 비교하면 기존 모델이 압도적으로 좋아 보이지만,
이는 모델의 순위 판별 성능과 threshold 효과가 섞인 비교입니다.

이번 분석에서는 단계별 역할을 분리했습니다.

- 모델 선택: PR-AUC 중심
- 확률 품질: calibration 단계에서 Brier score·Log loss 확인
- 운영 지표: threshold 단계에서 Precision·Recall·F1·비용 확인

---

## 3. 데이터와 검증 정책

### 3.1 전체 데이터

| 항목 | 값 |
|---|---:|
| 전체 행 | 165,034 |
| 타깃 | `Exited` |
| 전체 이탈률 | 약 21.16% |
| 기본 모델 피처 | 10개 |

기본 10개 피처:

1. `CreditScore`
2. `Geography`
3. `Gender`
4. `Age`
5. `Tenure`
6. `Balance`
7. `NumOfProducts`
8. `HasCrCard`
9. `IsActiveMember`
10. `EstimatedSalary`

모델에서 제외한 컬럼:

- `id`
- `CustomerId`
- `Surname`

`CustomerId`는 최종 모델 피처와 최종 CV 분할 기준에서 모두 제외합니다.

### 3.2 최초 Development/Test 분리

전체 데이터에서 `Exited`를 기준으로 층화 분리했습니다.

| partition | 행 수 | 비율 | 용도 |
|---|---:|---:|---|
| Development | 132,027 | 80% | EDA, 모델·피처·파라미터 선택 |
| Test | 33,007 | 20% | 모든 절차가 끝난 뒤 최종 1회 평가 |

분할 설정:

- `test_size=0.20`
- `random_state=42`
- 데이터 SHA-256과 분할 인덱스를 저장
- 데이터·설정이 일치할 때만 기존 분할 재사용

### 3.3 Development 내부 추가 분리

Calibration과 threshold를 서로 다른 데이터에서 수행하기 위해 Development를
`Exited` 기준으로 층화 분리했습니다. CustomerId 생성 구조가 확인되지 않았기
때문에 최종 분할에는 CustomerId grouping을 사용하지 않았습니다.

| partition | 행 수 | 비율 | 현재 상태 |
|---|---:|---:|---|
| Model selection | 105,621 | 80% | 01~06 모델·피처·파라미터 선택 |
| Calibration reserved | 13,203 | 10% | 07 보정 방법 비교 후 최종 재학습에 편입 |
| Threshold reserved | 13,203 | 10% | 08 운영 정책 및 최종 재학습 후 재검증 |

각 partition의 행 인덱스는 서로 겹치지 않으며 전체 Development를 정확히 덮습니다.

### 3.4 지표 정책

모델 선택의 우선순위:

1. ROC-AUC
2. PR-AUC
3. fold별 개선 방향과 안정성
4. 계산비용과 모델 복잡도
5. F1·Recall·Precision은 threshold 0.5 참고값

클래스 비율이 약 21:79로 불균형하므로 Accuracy만으로 모델을 선정하지
않았습니다.

---

## 4. 기존 Streamlit 모델 상태

기존 최종 모델은 RandomForest입니다.

주요 설정:

- `n_estimators=150`
- `max_depth=10`
- `class_weight="balanced"`
- `random_state=42`
- Isotonic calibration 적용
- 비용 기준 threshold `0.2`
- FN:FP 비용 `3:1`

저장된 모델을 기존 분할로 다시 계산한 Test 참고값:

| 지표 | 값 |
|---|---:|
| Accuracy | 약 0.8200 |
| Precision | 약 0.5530 |
| Recall | 약 0.7786 |
| F1 | 약 0.6467 |
| ROC-AUC | 약 0.8848 |
| 보정 전 PR-AUC | 약 0.7042 |
| 보정 후 PR-AUC | 약 0.6958 |

주의:

- 위 Test는 기존 파이프라인에서 여러 차례 확인된 Test입니다.
- 기존 Validation이 모델 선택·calibration·threshold에 반복 사용됐습니다.
- 따라서 기존 모델의 운영 성능 참고값으로는 사용할 수 있지만,
  새 파이프라인과의 최종 공정 비교는 새 봉인 Test에서 다시 해야 합니다.

Calibration은 순위 자체를 개선하기보다 확률 크기를 조정합니다.
Isotonic의 계단형 변환 때문에 PR-AUC가 소폭 낮아지는 것도 가능하며,
이는 calibration 실패와 동일한 의미는 아닙니다.

---

## 5. 01 — 데이터 분리와 Baseline CV

### 5.1 목적

- Test 봉인 절차 생성
- 동일 전처리·동일 fold에서 여러 모델 공정 비교
- 성능 상위 모델을 다음 단계 후보로 압축
- Notebook에서 fold별 진행률과 결과를 직접 확인

### 5.2 실험 모델

- Logistic Regression
- KNN
- Linear SVM
- Random Forest
- XGBoost
- CatBoost
- LightGBM

Development에서 3-fold `StratifiedKFold`를 사용했습니다.
수치형 결측 대치, 범주형 결측 대치, One-hot encoding, scaling 등은
Pipeline 안에서 각 train fold에만 적합했습니다.

### 5.3 결과

| 모델 | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.86544 | 0.74163 | 0.55879 | 0.63734 | **0.72876** | 0.88866 |
| LightGBM | 0.86549 | 0.74261 | 0.55758 | 0.63691 | 0.72874 | 0.88883 |
| CatBoost | 0.86518 | 0.75197 | 0.54147 | 0.62957 | 0.72824 | **0.88892** |
| Random Forest | 0.85952 | 0.72563 | 0.54047 | 0.61950 | 0.70130 | 0.87494 |
| KNN | 0.85854 | 0.73591 | 0.51698 | 0.60729 | 0.69474 | 0.87030 |
| Logistic Regression | 0.83431 | 0.69655 | 0.38451 | 0.49549 | 0.59340 | 0.81849 |
| Linear SVM | 0.83110 | 0.70762 | 0.34399 | 0.46292 | 0.58944 | 0.81894 |

### 5.4 해석과 결정

- XGBoost와 LightGBM의 PR-AUC 차이는 약 0.00002로 사실상 동률입니다.
- CatBoost도 PR-AUC가 약 0.0005 낮을 뿐 경쟁력이 있었습니다.
- RandomForest 이하 모델은 PR-AUC 차이가 비교적 컸습니다.
- 다음 feature engineering 단계는 XGBoost, LightGBM, CatBoost 중심으로
  진행했습니다.

---

## 6. 02 — Feature Engineering CV

### 6.1 실험한 피처 그룹

#### 비선형·구간 피처

- `AgeBand`
- `AgeSquared`
- `IsYoung`
- `IsSenior`
- 상품수 그룹 등

#### 상호작용 피처

- 국가 × 성별
- 연령 × 상품수
- 독일 × 비활성
- 다상품 × 비활성
- 활동성 관련 결합

#### 비율·로그 피처

- `BalancePerProduct`
- `SalaryPerProduct`
- `BalanceSalaryRatio`
- `TenureAgeRatio`
- `LogBalance`
- `LogEstimatedSalary`

#### 전체 결합

위 피처를 모두 포함한 `all_engineered`도 비교했습니다.

### 6.2 주요 결과

| 후보 | 모델 | PR-AUC | Baseline 대비 |
|---|---|---:|---:|
| 비선형 피처 | LightGBM | **0.72926** | 약 +0.00052 |
| 비선형 피처 | XGBoost | 0.72924 | 약 +0.00048 |
| 비율·로그 | CatBoost | 0.72883 | 약 +0.00058 |
| 전체 피처 | LightGBM | 0.72819 | 약 -0.00055 |
| 전체 피처 | XGBoost | 0.72798 | 약 -0.00078 |

### 6.3 왜 큰 폭으로 오르지 않았는가

트리 부스팅 모델 관점에서 다음 피처는 새로운 정보량이 작습니다.

- `log1p(Balance)`처럼 순서가 같은 단조 변환
- `Age < 30`처럼 트리가 직접 찾을 수 있는 구간
- 두 번의 split으로 표현 가능한 단순 상호작용

실제 새로운 기하 구조를 제공하는 비율 피처도 있었지만 상승폭은 매우
작았습니다.

모든 파생피처를 동시에 넣었을 때 하락한 이유는 중복 표현과 불필요한
분할 후보가 늘었기 때문으로 해석했습니다.

### 6.4 결정

- Feature engineering이 완전히 실패한 것은 아니지만 실용적인 상승폭은 작음
- 피처를 더 많이 넣기보다 변수 선택과 합성 데이터 반복 구조를 점검

---

## 7. 03 — 변수 선택과 Surname 실험

### 7.1 목적

- Lasso·Elastic Net 규제를 이용해 영향력이 낮은 피처 제거
- 트리 중요도와 규제 모델 선택 결과 결합
- Surname의 빈도·문자열 메타정보가 추가 신호를 갖는지 확인

### 7.2 비교 후보

- `A_baseline`: 원본 10개
- `B_surname_meta`: 원본 + Surname 메타피처
- `C_elastic_selected`: Inner CV Elastic Net 선택 피처
- `D_elastic_tree_union`: Elastic Net과 트리 중요도 피처 합집합

### 7.3 결과

| 후보 | 모델 | 평균 피처 수 | PR-AUC |
|---|---|---:|---:|
| Surname 메타 | XGBoost | 15.0 | **0.73942** |
| Elastic 선택 | XGBoost | 33.7 | 0.73914 |
| Elastic+트리 합집합 | XGBoost | 33.7 | 0.73875 |
| Surname 메타 | LightGBM | 15.0 | 0.73847 |
| Baseline | XGBoost | 10.0 | 0.72876 |

### 7.4 처음에는 성공처럼 보였던 이유

Surname 메타피처의 상승폭은 약 `+0.0107`로 02의 모든 피처 실험보다
훨씬 컸습니다. 단순한 fold 변동으로 보기 어려운 크기였습니다.

Surname 빈도, 길이, 이니셜만으로도 큰 상승이 발생했다는 것은 데이터 내부에
Surname 반복과 타깃 사이의 강한 통계적 연관이 있다는 뜻입니다.

### 7.5 추가 검증에서 발견한 문제

일반 random CV에서는 validation Surname의 약 99% 이상이 train에도 존재했습니다.
따라서 Surname 빈도와 메타정보가 새로운 고객 일반화보다 반복 성씨 구조를
활용했을 가능성이 있습니다.

Surname 기준 Group CV를 별도로 확인했을 때:

- Surname 제외 baseline PR-AUC는 약 0.727
- Surname 메타 후보는 약 0.708

수준으로 오히려 크게 하락했습니다.

이는 Surname 피처가 “이미 학습 데이터에 등장한 성씨”에는 강하지만
“완전히 새로운 성씨”에는 일반화되지 않는다는 신호입니다.

### 7.6 Elastic Net 변수 선택 문제

Elastic Net이 34개 중 평균 약 33.7개를 선택했습니다.
즉 규제가 실제 변수 제거 역할을 거의 하지 못했습니다.

가능한 원인:

- `C` 범위의 규제가 충분히 강하지 않았음
- One-hot 더미 중 하나만 살아도 원본 피처 전체를 선택한 것으로 집계
- 원본과 파생피처 간 중복 신호가 많아 계수가 분산

### 7.7 결정

- Surname은 Kaggle 최적화 트랙에서는 후보가 될 수 있음
- 현재 목표인 production-safe 일반화 모델에서는 제외
- CustomerId 반복까지 통제하는 Group CV를 다음 단계의 기본 검증으로 변경

---

## 8. 외부 Kaggle 분석 검토에서 얻은 인사이트

검토한 Kaggle 노트북은 동일 Playground S4E1 데이터에서 다음 상호작용을
강조했습니다.

- 비활성 × 독일
- 비활성 × 상품 3개 이상
- 여성 × 독일
- 연령 구간
- 잔액 보유 여부

이 인사이트는 도메인 설명과 Logistic Regression의 비선형 보완에는
유용했습니다.

다만 해당 노트북은:

- 단일 80:20 분할
- CV 없음
- 동일 Validation에서 피처 선택과 threshold 탐색
- calibration 없음
- 가상 CLV와 유지비용 사용

등의 제한이 있었습니다.

따라서 관계 자체는 04의 안전한 feature group에 포함해 검증하되,
노트북의 검증 방식은 그대로 따르지 않았습니다.

---

## 9. 04 — CustomerId Group CV와 통계·규제 기반 선택

### 9.1 목적

- 같은 CustomerId가 train/validation에 동시에 들어가는 문제 제거
- Surname 없는 production-safe 피처만 검증
- 통계적 효과크기, Mutual Information, Ridge/Lasso/Elastic Net 비교
- 모든 변수 선택을 Outer train 내부에서 수행하는 nested Group CV

### 9.2 Group CV 진단

3개 fold 모두:

- train 이탈률 약 21.160%
- validation 이탈률 약 21.160%
- train/validation CustomerId overlap 0

CustomerId 그룹을 분리하면서 클래스 비율도 거의 동일하게 유지했습니다.

### 9.3 통계 탐색

효과크기와 Mutual Information 상위 피처:

- `ProductActivity`
- `ProductsSquared`
- `NumOfProducts`
- `AgeActiveGroup`
- `ProductGroup`
- `GeographyAgeBand`
- `AgeSquared`
- `Age`
- `GenderAgeBand`
- `IsActiveMember`

통계적 연관은 명확했지만, 강한 단변량 연관이 부스팅 모델에 새로운 예측
정보를 제공한다는 뜻은 아닙니다.

### 9.4 안전한 피처 ablation 결과

| Feature set | 모델 | 피처 수 | PR-AUC |
|---|---|---:|---:|
| Baseline | LightGBM | 10 | **0.72801** |
| Activity behavior | XGBoost | 20 | 0.72763 |
| Geography demographic | LightGBM | 16 | 0.72762 |
| Age nonlinear | LightGBM | 16 | 0.72757 |
| Product finance | LightGBM | 20 | 0.72725 |
| All safe | LightGBM | 34 | 0.72694 |
| All safe | XGBoost | 34 | 0.72641 |

Baseline 10개 피처가 최고였습니다.

`all_safe`는 LightGBM과 XGBoost 모두 모든 fold에서 baseline보다
PR-AUC가 낮았습니다.

### 9.5 규제 Logistic 결과

| 모델 | 비영 계수 피처 | PR-AUC | F1 |
|---|---:|---:|---:|
| Ridge C=1.0 | 34 | **0.71654** | 0.62410 |
| Lasso C=0.03 | 약 29.7 | 0.71509 | 0.61865 |
| Elastic Net | 약 31.7 | 0.71506 | 0.61859 |
| Lasso C=0.003 | 약 17.3 | 0.70528 | 0.60405 |

규제를 강하게 할수록 피처 수는 줄었지만 Recall과 PR-AUC가 함께 하락했습니다.

### 9.6 Nested 변수 선택 결과

| 선택법 | 모델 | 평균 피처 수 | PR-AUC |
|---|---|---:|---:|
| L1 selected | LightGBM | 29.7 | 0.72707 |
| All safe | LightGBM | 34 | 0.72694 |
| Elastic selected | LightGBM | 31.7 | 0.72683 |
| MI Top 15 | LightGBM | 15 | 0.70574 |

L1 선택은 all-safe보다 약간 나았지만 원본 baseline보다 낮았습니다.
MI Top 15는 연령·상품수의 유사한 파생피처를 중복 선택하면서 다른 보완
피처를 제거해 큰 폭으로 하락했습니다.

### 9.7 04의 최종 결정

- CustomerId 중복 누수를 막아도 원본 baseline 성능은 유지됨
- 수작업 feature engineering과 변수 선택은 성능 개선 근거가 없음
- 원본 10개 production-safe 피처를 05에 사용
- 모델 복잡도를 늘리기보다 하이퍼파라미터와 앙상블을 검증

---

## 10. 05 — Optuna 하이퍼파라미터 튜닝

### 10.1 데이터 정책

05부터는 Development 전체를 튜닝에 사용하지 않았습니다.

CustomerId 단위로:

- Model selection 105,622행
- Calibration reserved 13,202행
- Threshold reserved 13,203행

으로 나눴습니다.

Optuna와 OOF 모델 비교는 Model selection partition에서만 수행했습니다.
Calibration, threshold, 봉인 Test는 읽지 않았습니다.

### 10.2 튜닝 구조

- 모델: LightGBM, XGBoost, CatBoost
- 목적함수: 평균 PR-AUC
- 검증: 3-fold `StratifiedGroupKFold`
- 그룹: `CustomerId`
- 모델당 목표 trial: 20
- early stopping 사용
- Median pruning 사용
- SQLite study 저장으로 중단 후 재시작 지원
- fold별 PR-AUC·ROC-AUC·F1·Recall·학습시간 실시간 출력

### 10.3 Optuna search 결과

| 모델 | 전체 trial | 완료 | Pruned | 최고 objective PR-AUC | 총 탐색시간 |
|---|---:|---:|---:|---:|---:|
| LightGBM | 20 | 12 | 8 | **0.73044** | 약 2.57분 |
| XGBoost | 20 | 14 | 6 | 0.73040 | 약 2.67분 |
| CatBoost | 20 | 11 | 9 | 0.72967 | 약 34.64분 |

#### LightGBM 최적 파라미터

```text
learning_rate      0.0446345
num_leaves         20
max_depth          5
min_child_samples  59
min_split_gain     0.0029448
subsample          0.8744849
colsample_bytree   0.9277828
reg_alpha          8.2710327
reg_lambda         0.0708296
```

#### XGBoost 최적 파라미터

```text
learning_rate        0.0527402
max_depth            6
min_child_weight     5.6301466
gamma                1.0521471
subsample            0.7946949
colsample_bytree     0.6569097
reg_alpha            0.1969209
reg_lambda          28.4197945
max_bin            128
```

#### CatBoost 최적 파라미터

```text
learning_rate        0.1096031
depth                5
l2_leaf_reg         17.3131110
random_strength      0.6860243
bagging_temperature  3.9178470
border_count       254
```

### 10.4 동일 fold Baseline vs Tuned 재평가

Optuna objective만 보고 선택하지 않고, 같은 Group CV fold에서 baseline과
tuned 모델의 OOF 확률을 다시 생성했습니다.

| 버전 | 모델 | PR-AUC | ROC-AUC | F1@0.5 | Recall@0.5 | Precision@0.5 |
|---|---|---:|---:|---:|---:|---:|
| Tuned | LightGBM | **0.73062** | **0.88994** | **0.64099** | **0.56443** | 0.74167 |
| Tuned | XGBoost | 0.73040 | 0.88982 | 0.63578 | 0.55360 | 0.74669 |
| Tuned | CatBoost | 0.72911 | 0.88977 | 0.63127 | 0.54344 | **0.75305** |
| Baseline | CatBoost | 0.72884 | 0.88970 | 0.63025 | 0.54170 | 0.75351 |
| Baseline | XGBoost | 0.72760 | 0.88865 | 0.63776 | 0.56000 | 0.74069 |
| Baseline | LightGBM | 0.72685 | 0.88892 | 0.63795 | 0.55910 | 0.74284 |

### 10.5 Fold별 튜닝 개선

#### LightGBM PR-AUC 변화

| Fold | Baseline | Tuned | 변화 |
|---|---:|---:|---:|
| 1 | 0.73230 | 0.73706 | +0.00476 |
| 2 | 0.72664 | 0.72982 | +0.00317 |
| 3 | 0.72159 | 0.72500 | +0.00341 |

#### XGBoost PR-AUC 변화

| Fold | Baseline | Tuned | 변화 |
|---|---:|---:|---:|
| 1 | 0.73333 | 0.73649 | +0.00316 |
| 2 | 0.72767 | 0.73000 | +0.00233 |
| 3 | 0.72181 | 0.72473 | +0.00292 |

LightGBM과 XGBoost는 모든 fold에서 상승했습니다.
이번 튜닝의 가장 중요한 근거는 최고 평균 점수보다 이 방향 일관성입니다.

XGBoost는 PR-AUC가 올랐지만 threshold 0.5의 Recall과 F1은 하락했습니다.
이는 순위화는 좋아졌지만 확률 스케일과 0.5 운영점이 바뀌었다는 의미입니다.
향후 threshold 단계에서 다시 판단해야 합니다.

CatBoost는 PR-AUC 변화가:

- Fold 1: +0.00011
- Fold 2: +0.00081
- Fold 3: -0.00012

로 작고 일관되지 않았습니다.

### 10.6 OOF 블렌딩

Tuned 세 모델의 OOF 확률을 사용해 다음을 비교했습니다.

| 후보 | Fold 평균 PR-AUC | LightGBM 단일 대비 |
|---|---:|---:|
| Coarse 최적 가중치 | **0.73111** | +0.00049 |
| 3모델 동일 평균 | 0.73102 | +0.00040 |
| LightGBM+XGBoost 동일 평균 | 0.73101 | +0.00039 |

Coarse 최적 가중치:

```text
LightGBM 0.5
XGBoost  0.3
CatBoost 0.2
```

주의:

- 위 가중치는 같은 OOF 데이터에서 탐색하고 같은 OOF로 평가했습니다.
- 따라서 `+0.00049`에는 가중치 선택 과적합이 포함될 수 있습니다.
- 단순 50:50 평균은 별도 파라미터 선택이 없어 더 안전합니다.

LightGBM+XGBoost 50:50은 LightGBM 대비 모든 fold에서 PR-AUC가 상승했습니다.

| Fold | PR-AUC 변화 |
|---|---:|
| 1 | +0.00020 |
| 2 | +0.00064 |
| 3 | +0.00032 |

개선폭은 작지만 방향이 일관됩니다.

### 10.7 pooled OOF와 fold 평균 차이

결과 파일에는 두 형태의 PR-AUC가 존재합니다.

- `tuned_model_cv_summary.csv`: fold별 PR-AUC의 단순 평균
- `blend_metadata.json`, `blend_weight_search.csv`: 모든 OOF 예측을 합친 pooled PR-AUC

예를 들어 Tuned LightGBM은:

- Fold 평균 PR-AUC: 약 0.73062
- Pooled OOF PR-AUC: 약 0.73052

입니다.

두 값은 계산 방식이 다르므로 소수점 수준의 차이는 정상입니다.
같은 표 안에서는 같은 계산 방식끼리 비교해야 합니다.

### 10.8 모델 예측 상관

Tuned 확률의 Pearson 상관:

| 모델 조합 | 상관 |
|---|---:|
| LightGBM–XGBoost | 0.99768 |
| LightGBM–CatBoost | 0.99586 |
| XGBoost–CatBoost | 0.99582 |

세 모델이 거의 같은 고객에게 비슷한 순위를 부여합니다.
따라서 앙상블 개선폭이 작은 것은 자연스러운 결과입니다.

### 10.9 CatBoost 제외 결정

CatBoost를 다음 단계에서 제외하는 근거:

1. 단일 PR-AUC가 LightGBM·XGBoost보다 낮음
2. 튜닝 개선폭이 작고 fold 방향이 일관되지 않음
3. 20 trials 총시간이 약 34.6분으로 다른 모델의 약 13배
4. 현재 범주형 변수는 `Geography`, `Gender` 두 개뿐
5. Surname을 제외해 CatBoost의 고카디널리티 범주형 처리 이점이 작음
6. 3모델 평균과 2모델 평균의 PR-AUC 차이가 약 0.00001
7. 예측이 다른 모델과 매우 높은 상관을 보임

따라서:

- CatBoost 추가 Optuna 40 trials는 수행하지 않음
- Calibration 단일 후보에서 제외
- 06 통계 앙상블에서도 제외

합니다.

---

## 11. 단계 간 수치를 비교할 때의 주의점

01, 04, 05의 절대 수치를 그대로 한 줄로 비교하면 안 됩니다.

| 단계 | 사용 데이터 | CV |
|---|---|---|
| 01~03 | Development 전체 | 일반 Stratified 3-fold |
| 04 | Development 전체 | CustomerId Group 3-fold |
| 05 | Model-selection partition만 | CustomerId Group 3-fold |

따라서 가장 신뢰할 비교는:

- 같은 단계
- 같은 데이터
- 같은 fold
- baseline과 실험 후보의 paired delta

입니다.

예를 들어 05 LightGBM의 `+0.00378`은 같은 Model-selection partition의
동일 fold baseline과 비교한 수치이므로 해석 가치가 큽니다.

반면 01 PR-AUC 0.72876과 05 PR-AUC 0.73062의 단순 차이는 데이터 범위와
fold가 달라 참고만 해야 합니다.

---

## 12. 현재까지의 최종 결론

### 데이터 측면

- CustomerId 중복을 통제해도 모델 성능은 유지됨
- CustomerId 누수가 기존 baseline의 주된 원인은 아님
- Surname은 강한 합성 데이터 신호지만 새로운 Surname 일반화에는 위험
- production-safe 트랙에서는 식별자와 Surname을 제외하는 것이 타당

### 피처 측면

- 강한 실제 신호: Age, NumOfProducts, IsActiveMember, Geography, Gender
- 수작업 피처의 통계적 연관은 크지만 부스팅 모델에 추가하는 예측 정보는 작음
- 원본 10개 피처가 현재 가장 효율적
- 단변량 MI 상위 변수만 선택하는 전략은 성능을 크게 손상

### 모델 측면

- LightGBM과 XGBoost가 최종 핵심 후보
- Tuned LightGBM이 현재 최고 단일 후보
- LightGBM+XGBoost 50:50 평균이 작지만 일관된 상승
- CatBoost는 계산비용 대비 이점이 없어 제외

### 지표 측면

- 현재 PR-AUC 개선은 모델 순위화 성능 개선
- 현재 Recall·F1은 threshold 0.5 참고값
- 기존 Streamlit의 Recall 약 0.779와 직접 비교하면 안 됨
- 최종 운영 지표는 calibration과 threshold 이후 결정

---

## 13. 다음 단계 실행 계획

## 13.1 06 — 통계 모델 및 앙상블 검증

### 목적

LightGBM+XGBoost 단순 평균 이상의 개선이 통계적으로 재현되는지 확인합니다.
복잡한 모델을 추가하는 것 자체가 목적이 아니라, fold 밖에서 재현되는 작은
개선만 채택하는 것이 목적입니다.

### 후보

1. Tuned LightGBM
2. Tuned XGBoost
3. Penalized GAM
4. LightGBM+XGBoost 50:50 probability average
5. LightGBM+XGBoost rank average
6. 비음수 가중 Super Learner
7. Ridge Logistic stacking

CatBoost는 제외합니다.

### GAM 설계 후보

- `Age`: restricted cubic spline 또는 penalized spline
- `Balance`: `IsZeroBalance` + `log1p(Balance)` spline
- `CreditScore`: spline
- `EstimatedSalary`: spline 또는 선형
- `NumOfProducts`: 범주형
- `IsActiveMember`, `Geography`, `Gender`: 범주형
- 제한된 상호작용:
  - `NumOfProducts × IsActiveMember`
  - `Geography × IsActiveMember`
  - `Geography × Gender`

GAM 단독이 부스팅을 이기기보다, 부스팅 모델과 다른 오차를 제공하는지
확인하는 것이 핵심입니다.

### 검증 설계

- CustomerId Group CV 유지
- 가능하면 2×5 repeated Group CV
- Super Learner와 stacking의 meta-model은 outer validation을 보지 않도록
  outer train 내부의 inner OOF 예측으로 학습
- 가중치는 비음수 제약 또는 강한 Ridge 규제
- 단순 평균을 반드시 기준 후보로 포함
- fold별 paired PR-AUC delta 저장

### 채택 기준

- Tuned LightGBM 대비 PR-AUC 최소 약 +0.0003
- 대부분의 반복 fold에서 같은 상승 방향
- 복잡한 stacking이 단순 평균보다 명확하게 좋아야 채택
- 차이가 미미하면 가장 단순한 LightGBM 또는 50:50 평균 채택

## 13.2 Calibration 단계

06에서 모델 구조를 완전히 고정한 다음 Calibration reserved 13,202행을
사용합니다.

비교 후보:

- 보정 없음
- Sigmoid/Platt scaling
- Isotonic
- Beta calibration

평가:

- Brier score
- Log loss
- Reliability curve
- ECE 보조 확인
- PR-AUC·ROC-AUC는 순위 보존 여부 확인용

같은 Calibration 데이터에서 보정기를 학습하고 그대로 평가하지 않도록,
Calibration reserved 내부에서 cross-fitted 예측으로 보정 방법을 비교한 뒤
선택된 보정기를 Calibration reserved 전체에 적합하는 방식이 적절합니다.

## 13.3 Threshold 단계

선택된 모델과 calibrator를 고정한 뒤 Threshold reserved 13,203행을
처음 사용합니다.

비교 기준:

- FN:FP 비용 3:1
- F1 최대
- Recall 최소 조건
- Precision 최소 조건
- 예산 제한 Top-K
- 운영 가능한 고객 수

최종 threshold는 하나의 수치만 제시하기보다:

- 비용 최적
- Recall 중심
- 균형 F1

시나리오별로 제시한 뒤 팀의 비즈니스 가정에 맞춰 하나를 선택할 수 있습니다.

## 13.4 봉인 Test 최종 평가

모델, 앙상블 구조, calibrator, threshold가 모두 고정된 뒤
Test 33,007행을 한 번만 사용합니다.

최종 보고 지표:

- PR-AUC
- ROC-AUC
- Brier score
- Log loss
- Accuracy
- Precision
- Recall
- F1
- Confusion matrix
- 비용
- Top-K capture
- 국가·성별·상품수·연령 세그먼트 성능

동일 Test에서 기존 Streamlit RandomForest도 함께 평가해 최종 개선 여부를
공정하게 비교합니다.

## 13.5 최종 반영

최종 평가가 끝난 뒤에만:

1. 모델 파일 저장
2. Streamlit 연결
3. README 실제 수치 갱신
4. 분석 문서와 발표 자료 갱신
5. 팀 리뷰
6. 기능 브랜치 커밋·푸시
7. Pull Request 및 merge

순서로 진행합니다.

---

## 14. 현재 파일 구조

| 파일 | 역할 |
|---|---|
| `01_data_split_and_baseline_cv.ipynb` | Test 봉인 및 7개 baseline 비교 |
| `baseline_cv.py` | 분할·전처리·baseline 실행 모듈 |
| `02_feature_engineering_cv.ipynb` | Feature group ablation |
| `feature_engineering_cv.py` | 파생피처 및 CV 모듈 |
| `03_variable_selection_cv.ipynb` | Surname·Elastic Net·트리 선택 |
| `variable_selection_cv.py` | Nested 변수 선택 모듈 |
| `04_group_cv_feature_selection.ipynb` | CustomerId Group CV·통계·규제 실험 |
| `group_cv_feature_selection.py` | 04 실행 모듈 |
| `05_hyperparameter_tuning.ipynb` | Optuna·OOF·blend |
| `hyperparameter_tuning.py` | 05 실행 모듈 |
| `outputs/` | 분할 manifest와 봉인 Test 인덱스 |
| `group_cv_outputs/` | 04 결과 |
| `tuning_outputs/` | 05 결과와 Optuna study |

중간 결과 디렉터리는 `.gitignore` 대상입니다.

---

## 15. 협업 및 Git 상태

- 공식 저장소: `2nd_project_team6`
- 현재 브랜치: `feature/model-validation-v2`
- `main`에 직접 작업하지 않음
- 기존 `src/`, `models/`, `artifacts/`, `streamlit_app/`를 이번 실험으로
  변경하지 않음
- 기존 Streamlit 화면은 비교 기준으로만 사용
- 현재 실험 파일은 아직 커밋·푸시하지 않음
- 팀 리뷰 후 필요한 파일만 선별해 기능 브랜치에 반영 예정

---

## 16. 팀 공유용 결론

기존 모델은 Recall 중심의 운영 결과가 좋았지만 Validation 재사용과 Test 반복
확인 때문에 최종 성능의 독립성이 부족했습니다. 이를 보완하기 위해 Test를
봉인하고 CustomerId Group CV 기반으로 전처리, feature engineering, 변수 선택,
하이퍼파라미터 튜닝을 다시 수행했습니다.

수작업 feature engineering과 변수 선택보다 LightGBM과 XGBoost의 Optuna 튜닝이
가장 크고 일관된 개선을 만들었습니다. 현재 최고 단일 후보는 Tuned LightGBM,
가장 단순한 앙상블 후보는 LightGBM+XGBoost 50:50 평균입니다.

다음에는 통계적 GAM과 leakage-safe Super Learner를 검증하고, 이후 서로
분리해 둔 Calibration 데이터와 Threshold 데이터에서 확률 보정과 운영 기준을
결정합니다. 모든 결정이 끝난 뒤 봉인 Test를 한 번만 사용해 기존 Streamlit
RandomForest와 최종 비교할 예정입니다.

---

## 17. ROC-AUC 중심 재실행과 최종 평가 기록

이 장은 2026-07-17부터 18까지 수행한 최종 트랙입니다. 앞의 1-16장은 최초
PR-AUC 중심 실험의 이력으로 보존하지만, 상충하는 판단과 수치는 이 장의 내용을
우선합니다.

### 17.1 평가 방향 재정립

Kaggle의 공식 평가는 `Exited` 실제값과 예측확률 사이의 ROC-AUC였습니다.
Kaggle 제출 자체가 목적은 아니지만, threshold와 무관한 이탈 여부 순위 판별력을
주 지표로 두면 모델 선택과 운영 정책 선택을 분리할 수 있습니다.

최종 지표 체계:

1. 모델·피처·하이퍼파라미터·앙상블 선택: ROC-AUC
2. 이탈 고객 관리 효율과 희소 양성 탐지: PR-AUC
3. 확률 품질: Brier score, Log loss, ECE, reliability
4. 운영 정책: Precision, Recall, F1/F2, 관리 대상 비율, Top-k
5. Accuracy: 전체 정확도의 보조 지표

CustomerId Group CV는 데이터가 원본 고객을 반복 증강했다는 미확정 가정에
의존했습니다. 이 가정을 최종 절차의 전제로 삼지 않기 위해 CustomerId grouping을
철회하고 ordinary Stratified CV를 사용했습니다. 대신 `id`, `CustomerId`,
`Surname`은 모든 production 후보 피처에서 제외했습니다.

### 17.2 최종 데이터 경계

| partition | 행 수 | 사용 단계 |
|---|---:|---|
| 전체 데이터 | 165,034 | 원본 |
| Development | 132,027 | Test를 제외한 모든 개발 과정 |
| Model selection | 105,621 | 01~06 모델·피처·튜닝·앙상블 선택 |
| Calibration | 13,203 | 07 보정법 비교, 이후 최종 재학습에 편입 |
| Threshold validation | 13,203 | 08 운영 정책, 최종 재학습 후 threshold 재검증 |
| Sealed Test | 33,007 | 모든 설정 고정 후 최종 1회 평가 |

01이 생성한 행 인덱스와 데이터 SHA-256을 이후 모든 단계에서 검증했습니다.
Model selection, Calibration, Threshold validation은 서로 겹치지 않고
Development 전체를 정확히 덮습니다. Test feature와 label은 마지막 평가 함수에서
확인 문구를 입력하기 전까지 로드하지 않았습니다.

### 17.3 01 — ROC-AUC Baseline 5-fold CV

원본 10개 피처와 동일한 Stratified 5-fold에서 7개 모델을 비교했습니다.

| 모델 | ROC-AUC | PR-AUC | Precision@0.5 | Recall@0.5 |
|---|---:|---:|---:|---:|
| CatBoost | **0.889123** | **0.730314** | 0.752739 | 0.544051 |
| LightGBM | 0.888879 | 0.729988 | 0.741778 | 0.560160 |
| XGBoost | 0.888469 | 0.729287 | 0.742067 | 0.560383 |
| Random Forest | 0.874420 | 0.701525 | 0.723451 | 0.537384 |
| KNN | 0.870148 | 0.696066 | 0.734566 | 0.517070 |
| Linear SVM | 0.819306 | 0.590577 | 0.708195 | 0.346862 |
| Logistic Regression | 0.818867 | 0.594473 | 0.696956 | 0.385611 |

CatBoost가 ROC-AUC 1위였지만 LightGBM과 차이는 `+0.000244`로 작았습니다.
계산시간만으로 CatBoost를 제외하지 않고 CatBoost·LightGBM·XGBoost를 02~07의
정식 후보로 유지했습니다.

### 17.4 02 — Feature Engineering 재검증

다음 피처 묶음을 세 부스팅 모델에서 같은 fold로 비교했습니다.

- 연령 구간·제곱 등 비선형 피처
- 국가·성별·활동성·상품수 상호작용
- 잔액/연봉/상품수 비율과 로그 변환
- 전체 engineered 조합

가장 높은 실험값은 CatBoost `ratios_logs`의 ROC-AUC `0.889139`였지만 자기
baseline 대비 `+0.000016`에 불과했습니다. LightGBM 비선형 묶음도
`+0.000002`였습니다. 나머지 묶음은 대부분 하락했습니다.

트리 모델은 단조 변환, 단일 컬럼 구간화, 얕은 상호작용을 자체 분할로 표현할 수
있습니다. 새 피처가 실질적으로 새로운 행 간 정보나 외부 정보를 추가하지 못했기
때문에 복잡도만 늘고 ROC-AUC는 개선되지 않았다고 해석했습니다.

결정: 최종 모델은 원본 10개 피처를 유지합니다.

### 17.5 03 — Variable Selection 재검증

원본 baseline, engineered 29개, Elastic Net 선택, Elastic Net과 tree importance
합집합을 비교했습니다.

| 후보 | 모델 | 피처 수 | ROC-AUC |
|---|---|---:|---:|
| 원본 baseline | CatBoost | 10 | **0.889123** |
| Elastic 선택 | CatBoost | 29 | 0.888884 |
| Engineered/union | CatBoost | 29 | 0.888875 |

Elastic Net은 평균 29개를 전부 유지해 실제 선택압이 걸리지 않았고, 선택 결과도
원본 baseline보다 낮았습니다. 규제 회귀는 설명용 보조 모델로 의미가 있지만
최종 부스팅 모델의 성능 개선 수단으로는 채택하지 않았습니다.

### 17.6 04 — 통계·규제·안전 피처 실험

최종 04는 CustomerId Group CV가 아니라 ordinary Stratified 5-fold를
사용했습니다. 효과크기, 카이제곱, Mutual Information, Ridge/Lasso/Elastic Net,
fold-safe 변수 선택과 안전한 도메인 피처 묶음을 검증했습니다.

주요 결과:

- CatBoost product/finance: ROC-AUC `0.889142`, baseline 대비 `+0.000019`
- XGBoost age nonlinear: `0.888634`, 자기 baseline 대비 `+0.000165`
- 전체 안전 피처 34개 CatBoost: `0.888962`
- L1 선택 CatBoost: `0.888973`

XGBoost 연령 피처의 paired 개선은 보조 신호였지만 절대 ROC-AUC는 CatBoost
원본 baseline `0.889123`보다 낮았습니다. 복잡한 피처 집합이나 변수 선택이
최고 baseline을 이기지 못했으므로 05 입력을 원본 10개로 고정했습니다.

### 17.7 05 — ROC-AUC Optuna 튜닝

Model-selection 105,621행의 Stratified 5-fold에서 ROC-AUC를 objective로
CatBoost·LightGBM·XGBoost를 튜닝했습니다. Accuracy·Precision·Recall·F1은
trial 선택에 사용하지 않았습니다.

| 모델 | Baseline ROC-AUC | Tuned ROC-AUC | 변화 | 개선 fold |
|---|---:|---:|---:|---:|
| XGBoost | 0.888469 | **0.889491** | **+0.001022** | 5/5 |
| CatBoost | 0.889123 | 0.889452 | +0.000329 | 5/5 |
| LightGBM | 0.888879 | 0.889408 | +0.000529 | 4/5 |

최종 고정 파라미터와 반복 수:

#### CatBoost

- iterations: 395
- learning_rate: 0.081824
- depth: 5
- l2_leaf_reg: 14.8232
- random_strength: 0.007751
- bagging_temperature: 3.1628
- border_count: 254

#### LightGBM

- n_estimators: 624
- learning_rate: 0.024021
- num_leaves: 15
- max_depth: 9
- min_child_samples: 98
- min_split_gain: 0.477826
- subsample: 0.724421
- colsample_bytree: 0.650181
- reg_alpha: 0.0000315
- reg_lambda: 0.001146

#### XGBoost

- n_estimators: 349
- learning_rate: 0.046115
- max_depth: 4
- min_child_weight: 4.11614
- gamma: 0.107425
- subsample: 0.650409
- colsample_bytree: 0.996596
- reg_alpha: 0.000349
- reg_lambda: 24.58897
- max_bin: 512

05 OOF blend:

| 후보 | ROC-AUC | 최고 단일 대비 |
|---|---:|---:|
| 최적 coarse weights | 0.889713 | +0.000222 |
| CatBoost+XGBoost 동일 평균 | 0.889701 | +0.000210 |
| 세 모델 동일 평균 | 0.889700 | +0.000210 |

같은 OOF에서 찾은 가중치는 과적합 가능성이 있으므로 06의 repeated CV에서
가중치 안정성을 다시 확인했습니다.

### 17.8 06 — 2×5 Repeated Stratified 앙상블 검증

최종 06은 CustomerId Group CV나 통계 GAM 단계가 아닙니다. 튜닝된 세 부스팅
모델의 단일 확률, rank average, 0.1 간격 고정 가중치를 2×5 repeated
Stratified CV에서 비교했습니다.

| 후보 | ROC-AUC | PR-AUC |
|---|---:|---:|
| Cat 0.3 / LGB 0.5 / XGB 0.2 | **0.889779** | **0.731704** |
| 세 모델 동일 평균 | 0.889762 | 0.731683 |
| 단일 LightGBM | 0.889662 | 0.731320 |
| 단일 XGBoost | 0.889494 | 0.730985 |
| 단일 CatBoost | 0.889379 | 0.730819 |

최적 가중치는 동일 평균보다 ROC-AUC `+0.0000168`만 높았습니다. 사전에 정한
최소 개선 `0.0001`보다 작고 가중치 탐색 복잡도에 비해 이득이 없어 세 모델
`1/3` 동일 평균을 최종 선택했습니다.

### 17.9 07 — 확률 보정

06의 동일 평균 앙상블을 model-selection에 적합하고 Calibration 13,203행 내부
5-fold cross-fitting으로 raw·Platt·Isotonic을 비교했습니다.

| 방법 | Brier | Log loss | ECE | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| raw | **0.098762** | **0.321924** | 0.006834 | **0.727861** | **0.887316** |
| Platt | 0.098795 | 0.322090 | **0.006790** | 0.727580 | 0.887149 |
| Isotonic | 0.099203 | 0.324567 | 0.006915 | 0.719594 | 0.885210 |

Platt의 ECE만 미세하게 낮았지만 Brier와 Log loss가 악화됐고 fold 개선 일관성도
채택 기준을 통과하지 못했습니다. Isotonic은 순위 지표까지 크게 손상했습니다.
따라서 추가 calibrator 없이 raw 확률을 선택했습니다.

이 표의 ROC-AUC가 05~06보다 낮은 이유는 모델이 갑자기 악화된 것이 아니라
서로 다른 Calibration partition을 평가했기 때문입니다. 단계가 다른 절대값은
직접 차감하지 않고 같은 데이터의 방법 간 비교만 사용했습니다.

### 17.10 08 — Threshold·Top-k·ROI·연령 효과

07 artifact를 고정하고 처음으로 Threshold validation 13,203행을 열었습니다.

확률 성능:

- ROC-AUC: 0.890391
- PR-AUC: 0.726945
- Brier: 0.098854
- Log loss: 0.319953

잠정 `recall_at_least_80` 정책:

- threshold: 0.205264
- 관리 대상 비율: 31.53%
- Precision: 53.71%
- Recall: 80.03%
- F1: 0.64281
- TP/FP/FN/TN: 2,236 / 1,927 / 558 / 8,482

연령대별 실제 이탈률:

| 연령 | 이탈률 | 전체 대비 위험비 |
|---|---:|---:|
| 18~29 | 8.69% | 0.41배 |
| 30~39 | 11.20% | 0.53배 |
| 40~49 | 32.67% | 1.54배 |
| 50~59 | **63.45%** | **3.00배** |
| 60~69 | 37.90% | 1.79배 |
| 70+ | 18.06% | 0.85배 |

70+는 72명뿐이므로 작은 표본 경고를 표시했습니다. 연령과 이탈의 관계는 단순
선형이 아니라 50대에서 정점이 나타나는 형태였습니다. 이는 세그먼트 설명과
캠페인 설계에 참고할 수 있지만 인과효과로 해석하면 안 됩니다.

Permutation ROC-AUC 중요도 상위:

1. NumOfProducts: 0.14624 감소
2. Age: 0.08634 감소
3. IsActiveMember: 0.02943 감소
4. Balance: 0.02271 감소
5. Geography: 0.01629 감소
6. Gender: 0.00852 감소

CreditScore, HasCrCard, EstimatedSalary, Tenure의 개별 중요도는 작았습니다.
상관된 피처 사이에서 permutation 중요도가 분산될 수 있으므로 절대적인 인과
순위가 아니라 현재 모델의 예측 의존도로 해석했습니다.

### 17.11 최종 재학습

07 artifact는 base model이 model-selection 105,621행에만 적합돼 있었습니다.
raw 보정, 원본 10개 피처, 세 모델 파라미터와 동일 가중치를 모두 고정했으므로
Calibration 13,203행을 base model 학습에 편입할 수 있었습니다.

최종 절차:

1. model-selection + calibration = 118,824행 결합
2. CatBoost·LightGBM·XGBoost를 고정 파라미터로 처음부터 재학습
3. calibrator는 추가하지 않고 raw 유지
4. Threshold validation 13,203행은 학습에서 제외
5. 새 확률로 threshold와 Top-k를 다시 계산

| 지표 | 07 artifact | 최종 재학습 | 변화 |
|---|---:|---:|---:|
| ROC-AUC | 0.890391 | **0.890460** | +0.000069 |
| PR-AUC | 0.726945 | **0.727944** | +0.001000 |
| Brier | 0.098854 | **0.098766** | -0.000088 |
| Log loss | 0.319953 | **0.319707** | -0.000246 |

새 `recall_at_least_80` 정책:

- threshold: 0.207815
- 관리 대상 비율: 31.38%
- Precision: 53.97%
- Recall: 80.03%
- F1: 0.64466
- TP/FP/FN/TN: 2,236 / 1,907 / 558 / 8,502

동일 TP와 FN을 유지하면서 FP가 20명 줄었습니다. 최종 artifact는
`final_refit_outputs_roc_auc_v2/final_refit_ensemble.joblib`에 저장하고 입력
파일, partition, 파라미터, 가중치, artifact의 SHA-256을 manifest에 기록했습니다.

### 17.12 봉인 Test 1회 평가

최종 artifact, raw 확률, threshold `0.207815`, Top-k 비율을 모두 고정한 뒤
노트북의 이중 잠금값을 명시적으로 변경해 Test를 한 번만 평가했습니다.

```python
UNSEAL_TEST = True
TEST_CONFIRMATION = "UNSEAL_TEST_ONCE"
```

평가 일시: 2026-07-18 02:14:59 KST  
Test 행 수: 33,007  
실제 이탈자: 6,984명, 21.16%

| 확률 지표 | Test 결과 |
|---|---:|
| ROC-AUC | **0.890498** |
| PR-AUC | **0.731492** |
| Brier score | **0.097719** |
| Log loss | **0.318452** |

| 고정 threshold 지표 | Test 결과 |
|---|---:|
| Accuracy | 0.814221 |
| Precision | 0.541440 |
| Precision 95% CI | 0.531794~0.551055 |
| Recall | 0.796964 |
| Recall 95% CI | 0.787368~0.806234 |
| Specificity | 0.818853 |
| NPV | 0.937607 |
| F1 | 0.644810 |
| F2 | 0.728229 |

Confusion matrix:

|  | 예측 비이탈 | 예측 이탈 |
|---|---:|---:|
| 실제 비이탈 | TN 21,309 | FP 4,714 |
| 실제 이탈 | FN 1,418 | TP 5,566 |

관리 대상은 10,280명으로 Test의 31.14%입니다. 실제 이탈자 6,984명 중
5,566명을 포착했고 1,418명을 놓쳤습니다. Test Recall은 79.70%로 Threshold
validation의 80.03%보다 0.33%p 낮지만 95% 신뢰구간이 80%를 포함하므로
정상적인 표본 변동으로 해석했습니다.

### 17.13 Validation과 Test 일반화 비교

| 지표 | Threshold validation | Test | 변화 |
|---|---:|---:|---:|
| ROC-AUC | 0.890460 | **0.890498** | +0.000038 |
| PR-AUC | 0.727944 | **0.731492** | +0.003547 |
| Brier | 0.098766 | **0.097719** | -0.001048 |
| Log loss | 0.319707 | **0.318452** | -0.001255 |
| Precision | 0.539706 | **0.541440** | +0.001734 |
| Recall | 0.800286 | 0.796964 | -0.003322 |
| F1 | 0.644659 | **0.644810** | +0.000151 |

ROC-AUC가 거의 동일하고 PR-AUC·Brier·Log loss는 Test에서 소폭 좋아졌습니다.
최종 모델이 Development의 특정 fold나 threshold partition에 눈에 띄게 과적합됐다는
증거는 확인되지 않았습니다.

### 17.14 최종 Test Top-k

| 관리 범위 | 대상 고객 | 포착 이탈자 | Precision | Recall | Lift |
|---|---:|---:|---:|---:|---:|
| 상위 5% | 1,651 | 1,515 | 91.76% | 21.69% | 4.34배 |
| 상위 10% | 3,301 | 2,774 | 84.04% | 39.72% | 3.97배 |
| 상위 15% | 4,952 | 3,760 | 75.93% | 53.84% | 3.59배 |
| 상위 20% | 6,602 | 4,497 | 68.12% | 64.39% | 3.22배 |
| 상위 30% | 9,903 | 5,496 | 55.50% | 78.69% | 2.62배 |

Recall 80% threshold 정책은 고객 약 31%를 관리할 수 있을 때 적합합니다.
운영 인력이 제한되면 상위 10~20%가 높은 Precision과 Lift를 제공하지만, 실제
정책 선택에는 고객가치, 접촉비용, 혜택비용, 유지 성공률이 필요합니다.

### 17.15 최종 모델 계약

최종 모델을 재현하거나 서비스에 연결할 때 다음 사항을 함께 고정해야 합니다.

- 입력 피처와 순서: 원본 10개
- 제외 컬럼: `id`, `CustomerId`, `Surname`
- CatBoost·LightGBM·XGBoost 고정 파라미터
- 동일 가중치 `1/3, 1/3, 1/3`
- calibration method: `raw`
- threshold 정책: `recall_at_least_80`
- threshold: `0.20781458384198692`
- Top-k 보고 비율: 5%, 10%, 15%, 20%, 30%, 40%, 50%
- final artifact SHA-256:
  `0ef9a30193de747c995dbcdfd7e02e0d5f3f36985f3687bce630b3f93f3a32a6`

Threshold는 artifact가 바뀌면 그대로 재사용하면 안 됩니다. 모델 재학습, 피처
변경, 가중치 변경, calibration 변경이 발생하면 확률 분포도 달라지므로 별도의
독립 데이터에서 다시 결정해야 합니다.

### 17.16 한계와 해석 범위

1. 데이터 생성 이력과 원본 고객 반복 여부가 확정되지 않았습니다.
2. 무작위 층화 Test는 동일 분포 일반화 성능을 측정하지만 시간 이동이나 외부 은행
   데이터에 대한 성능을 보장하지 않습니다.
3. 연령대·국가·성별 결과는 관찰적 연관이며 인과효과가 아닙니다.
4. ROI 입력값은 예시였기 때문에 실제 비용 없이 최종 수익 최적 정책을 주장할 수
   없습니다.
5. 기존 Streamlit RandomForest를 이번과 동일한 봉인 Test에서 함께 평가하지는
   않았습니다. 서로 다른 분할에서 나온 과거 수치만으로 새 모델의 엄밀한 우위를
   단정하면 안 됩니다.
6. Test는 이미 평가됐으므로 Test 결과나 오류 사례를 이용한 추가 튜닝은 금지합니다.

---

## 18. 최종 파일과 공유 상태

### 18.1 주요 실행 파일

| 파일 | 최종 역할 |
|---|---|
| `01_data_split_and_baseline_cv.ipynb` | Test 봉인, Development 및 stage partition, ROC baseline |
| `02_feature_engineering_cv.ipynb` | ROC 기준 feature ablation |
| `03_variable_selection_cv.ipynb` | Elastic Net·tree 변수 선택 검증 |
| `04_group_cv_feature_selection.ipynb` | 최종 ordinary Stratified 통계·규제·피처 검증 |
| `05_hyperparameter_tuning.ipynb` | ROC-AUC Optuna 튜닝 |
| `06_statistical_ensemble.ipynb` | 2×5 repeated Stratified 3모델 앙상블 검증 |
| `07_probability_calibration.ipynb` | raw·Platt·Isotonic 보정 비교 |
| `08_threshold_topk_roi_age.ipynb` | Threshold·Top-k·연령 설명·최종 재학습·Test 1회 평가 |
| `final_model_evaluation.py` | 최종 재학습, threshold 재검증, Test 이중 잠금 평가 |

### 18.2 최종 산출물

| 파일 | 역할 |
|---|---|
| `final_refit_outputs_roc_auc_v2/final_refit_ensemble.joblib` | 최종 추론 artifact |
| `final_refit_outputs_roc_auc_v2/final_refit_manifest.json` | 입력·설정·artifact 해시 |
| `final_refit_outputs_roc_auc_v2/final_policy.json` | 고정 threshold 정책 |
| `final_refit_outputs_roc_auc_v2/final_refit_metrics.csv` | 재학습 전후 비교 |
| `final_refit_outputs_roc_auc_v2/sealed_test_metrics.csv` | 최종 Test 지표 |
| `final_refit_outputs_roc_auc_v2/sealed_test_top_k.csv` | 최종 Test Top-k |
| `final_refit_outputs_roc_auc_v2/sealed_test_manifest.json` | Test 평가 시점과 해시 |

### 18.3 공유와 Git 주의사항

- `modeling_v2` 폴더를 ZIP으로 직접 공유하면 노트북, 코드, 결과 CSV, 최종
  artifact가 함께 전달됩니다.
- 팀원은 저장소의 `data/raw/train.csv`를 사용하므로 원본 데이터는 ZIP에 추가할
  필요가 없습니다.
- 결과 디렉터리는 `.gitignore` 대상입니다. Git push만으로는 결과 CSV와 최종
  artifact가 전달되지 않습니다.
- Git에 어떤 결과물과 모델 파일을 올릴지는 팀 합의 후 결정해야 합니다.
- 기존 `src/`, `models/`, `artifacts/`, `streamlit_app/`는 아직 변경하지 않았습니다.
- 현재 브랜치는 `feature/model-validation-v2`이며 커밋·푸시는 수행하지 않았습니다.

### 18.4 최종 결론

원본 10개 피처를 사용한 튜닝 CatBoost·LightGBM·XGBoost 동일 가중치 앙상블은
독립 Test에서 ROC-AUC `0.890498`, PR-AUC `0.731492`를 기록했습니다. Threshold
validation과 Test 성능이 거의 동일해 안정적인 동일 분포 일반화 성능을
확인했습니다. 이제 분석 단계는 종료하고 팀 리뷰, 문서·발표 정리, Streamlit
연동 여부 결정으로 넘어갑니다. Test가 이미 공개됐으므로 모델 개발을 다시
시작하려면 새로운 외부 holdout 또는 새 데이터가 필요합니다.
