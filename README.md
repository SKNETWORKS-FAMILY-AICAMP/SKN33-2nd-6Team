# 은행 고객 이탈 위험 예측 서비스

> **은행 CRM·고객 유지 마케팅 담당자**가 **한정된 상담 인력을 어떤 고객에게 먼저 배분할지 결정**할 수 있도록, **고객의 신용·거래·활동성 데이터**로 **이탈(Exited) 여부**를 예측하고 **위험 등급별 유지 활동**을 제안하는 프로젝트입니다.

## 프로젝트 개요

| 항목 | 내용 |
| --- | --- |
| 프로젝트 주제 | 은행 고객 이탈(Exited) 예측 — Kaggle Playground Series S4E1 |
| 프로젝트 기간 | 2026.07.16 ~ 2026.07.22 (`[정확한 시작일로 확인 필요]`) |
| 발표일 | 2026년 7월 22일 |
| 팀 구성 | 4명 |
| 분석 단위 | 고객 1명 = 1행 |
| Target | `Exited` — 1=계좌를 폐쇄(이탈)한 고객, 0=계속 거래 중인 고객 |
| 주요 평가 지표 | Validation F1(1차 모델 선정) · 비용행렬(FN:FP=3:1) 기반 총비용(threshold 결정) · Brier Score(확률보정 검증) |
| 최종 모델 | **CatBoost+LightGBM+XGBoost 동일가중 앙상블 (v2)** — 팀원이 데이터 누수 방지 절차로 독립 재검증한 결과 채택. 초기 랜덤포레스트(v1)는 홈 화면 토글로 계속 비교 가능 (§5.7) |
| 서비스 형태 | 저장된 모델을 이용한 Streamlit 예측 서비스 (모델 선택 토글 지원) |

## 1. 프로젝트 배경

### 1.1 해결하려는 문제

은행은 매년 일정 비율의 고객이 계좌를 폐쇄(이탈)하며, 이 데이터에서도 전체 고객의 21.2%가 이탈했습니다. 이탈은 곧 해당 고객의 향후 수익 손실로 이어지지만, 상담 인력은 한정되어 있어 전체 고객에게 동일한 유지 활동을 제공할 수 없습니다. 모델 예측이 없다면 담당자는 어떤 고객이 이탈 위험이 높은지 판단할 근거 없이 임의로(혹은 최근 민원·문의 이력 등 단편적 신호로만) 상담 우선순위를 정해야 하며, 실제로는 위험도가 낮은 고객에게 자원을 낭비하거나 위험도가 높은 고객을 놓치는 문제가 발생합니다.

### 1.2 서비스 사용자와 의사결정

| 구분 | 작성 내용 |
| --- | --- |
| 사용자 | 은행 CRM·고객 유지 마케팅 담당자 |
| 내려야 하는 의사결정 | 한정된 상담 인력으로 어떤 고객에게 우선 연락(유지 활동)할 것인가 |
| 예측 결과의 활용 | 이탈 확률(보정됨) 기준으로 고위험 고객 상담 우선순위 선정, SHAP으로 개인별 위험 요인 설명 |
| 제공할 행동 | 위험 등급별 차등 대응 — 저위험(일반 관리) / 중위험(알림·가벼운 혜택) / 고위험(우선 상담·맞춤형 혜택) |

### 1.3 프로젝트 목표

1. Kaggle Playground S4E1 데이터를 분석해 이탈과 관련된 고객 특성을 파악합니다.
2. 동일한 검증 조건에서 여러 머신러닝 모델을 비교합니다.
3. Validation 데이터에서 비즈니스 목적에 맞는 임계값을 결정합니다.
4. 전처리기와 최종 모델을 하나의 Pipeline으로 저장합니다.
5. 저장 모델이 실제로 동작하는 Streamlit 화면을 구현합니다.
6. 예측 결과를 고객 유지 활동과 연결합니다.

## 2. 프로젝트 범위

| 우선순위 | 구현 범위 |
| --- | --- |
| Must | 데이터 분석, ML 모델 비교, 최종 모델 저장·재로딩, 신규 고객 예측, Streamlit 시연 |
| Should | 임계값 조정, Feature 해석, 위험도별 고객 대응 전략 |
| Could | 배치 예측, CSV 다운로드, SHAP 개인별 설명, DL 비교 |
| Won't | 로그인, 얼굴 인증, 별도 React, 복잡한 DB, 과도한 서비스 기능 |

<!-- 이틀 일정에서는 Must를 완료한 다음 Should와 Could를 진행합니다. -->

## 3. 데이터

### 3.1 Data Card

| 항목 | 내용 |
| --- | --- |
| 데이터 이름 | Binary Classification with a Bank Churn Dataset (Kaggle Playground Series S4E1) |
| 출처 URL | https://www.kaggle.com/competitions/playground-series-s4e1 |
| 다운로드 날짜 | `[다운로드한 팀원이 기록 필요]` |
| 실제/합성 여부 | 합성 — 원본 `Churn_Modelling`(실제 관측 10,000행)을 딥러닝 생성모델로 16배 증폭 |
| 라이선스 | Kaggle Competition Rules (교육·학습 목적 사용 가능, 재배포 조건은 대회 페이지 확인 필요) |
| 원본 파일명 | `train.csv` |
| 수집 기간 | 명시되지 않음 (생성모델 기반 합성 데이터, 정적 스냅샷) |
| 행·열 수 | 165,034행 × 14열 |
| 분석 단위 | 고객 1명 = 1행 |
| 고객 식별 키 | `CustomerId` — 단, 동일 ID가 최대 121회까지 반복 등장(같은 ID 내 Exited 0/1 혼재 73.4%)해 신뢰할 수 있는 식별자로 보기 어려움. 무작위 분할 vs `CustomerId` 그룹 분할을 비교 실험한 결과 성능 차이가 미미(F1 0.002)해 무작위 stratify 분할을 채택 |
| Target | `Exited` (1=이탈, 0=유지) |
| 클래스 비율 | 유지 78.8% / 이탈 21.2% |
| 개인정보 포함 여부 | `CustomerId`, `Surname` 등 식별 정보가 원본에 포함되나 모델 Feature에서 제외 |
| 예상 위험 | `CustomerId` 반복 등장으로 인한 그룹 누수 가능성(실험으로 미미함 확인), 합성 데이터로 인한 분포 왜곡 가능성 |

### 3.2 Target과 예측 시점

| 항목 | 정의 |
| --- | --- |
| Target 1 | `Exited=1` — 계좌를 폐쇄(이탈)한 고객 |
| Target 0 | `Exited=0` — 계속 거래 중인 고객 |
| 예측 시점 | 날짜·관찰기간이 없는 정적 스냅샷 — "현재 보유한 고객 정보 기준 이탈 위험도 분류"로 해석 (특정 미래 기간의 이탈 예측이 아님) |
| 관찰 기간 | 별도 관찰 기간 없음(스냅샷 데이터) |
| 결과 기간 | 별도 결과 기간 없음(스냅샷 데이터) |
| FN 비용 | 이탈 고객을 놓쳤을 때 발생하는 고객·향후 수익 손실 |
| FP 비용 | 유지 고객을 위험군으로 오판해 발생하는 불필요한 상담 비용 |
| 비용 가정 | FN:FP = 3:1 (FN 비용이 FP보다 크다고 가정) |

### 3.3 주요 Feature

| Feature | 자료형 | 의미·단위 | 예측 시점에 사용 가능 | 처리 방법 |
| --- | --- | --- | --- | --- |
| CreditScore | 수치 | 신용점수 | Y | 결측 없음, passthrough |
| Geography | 범주 | 거주 국가 (France/Germany/Spain) | Y | OneHotEncoder |
| Gender | 범주 | 성별 | Y | OneHotEncoder |
| Age | 수치 | 나이 | Y | 결측 없음, passthrough |
| Tenure | 수치 | 거래기간(년) | Y | 결측 없음, passthrough |
| Balance | 수치 | 계좌잔액 | Y | 결측 없음, passthrough (54.3%가 0) |
| NumOfProducts | 수치 | 이용 상품 수(1~4) | Y | 결측 없음, passthrough — 이탈과 가장 강한 단일 신호 |
| HasCrCard | 범주(0/1) | 신용카드 보유 여부 | Y | passthrough |
| IsActiveMember | 범주(0/1) | 활동 회원 여부 | Y | passthrough |
| EstimatedSalary | 수치 | 추정 연봉 | Y | 결측 없음, passthrough |

### 3.4 제외한 Feature

| Feature | 제외 사유 |
| --- | --- |
| `id` | 행 번호성 식별자, 일반화 가능한 정보가 아님 |
| `CustomerId` | 식별자, 반복 등장 이슈로 그룹 누수 위험 |
| `Surname` | 식별자, 예측에 무관한 개인정보 |

## 4. 분석 및 전처리

### 4.1 데이터 품질 점검

| 점검 항목 | 결과 | 처리 결정 |
| --- | --- | --- |
| 중복 | 완전 중복행 0건 | 처리 불필요 |
| 결측 | 전 컬럼 결측 0건 | 처리 불필요 |
| 자료형 | 수치형/범주형이 명확히 구분됨 | `Geography`, `Gender`만 범주형으로 처리 |
| 이상값 | 뚜렷한 이상값 없음 (t-검정 기준 이탈/유지 그룹 간 평균 차이는 모두 p<0.001로 유의) | 별도 제거 없이 사용 |
| 불가능한 값 | 없음 (나이·잔액·신용점수 모두 상식적 범위) | 처리 불필요 |
| Target 불균형 | 이탈률 21.2% — 불균형이지만 극단적이지 않음 | `class_weight="balanced"`(로지스틱회귀·랜덤포레스트), `scale_pos_weight`(XGBoost·LightGBM) + 비용행렬 기반 threshold 최적화 |

### 4.2 주요 EDA

<!-- 실제 화면 캡처는 Streamlit 앱(streamlit_app/pages/2_현황.py)에서 볼 수 있습니다. 발표 자료용 정적 이미지는 아직 준비되지 않았습니다 — docs/images/eda_*.png로 캡처해 추가해주세요. -->

#### 인사이트 1. 국가별 이탈률 — Germany가 유독 높음

> Germany 고객의 이탈률(37.9%)이 France·Spain(16~17%)의 2배 이상입니다. 국가별 서비스 품질이나 경쟁 상황 차이를 시사하지만, 이 데이터만으로 원인을 단정할 수는 없습니다.

#### 인사이트 2. 이용 상품 수별 이탈률 — U자형 패턴

> 상품 1개→2개로 늘면 이탈률이 급감(34.7%→6.0%, 관계 심화 가설과 부합)하지만, 3개 이상부터는 반대로 급증(88%대)합니다. 3~4개 구간은 표본이 적어(전체의 2.0%) 해석에 주의가 필요합니다.

#### 인사이트 3. 연령대별 이탈률 — 중장년층에서 급증

> 이탈률이 18-29세 8.4%에서 50-59세 61.0%까지 꾸준히 증가하다 60대에서 다소 감소합니다. 은퇴·자산관리 전환 시점과 관련 있을 가능성이 있으나 인과관계는 확인되지 않았습니다.

#### 인사이트 4. 상품수 × 활동회원 상호작용

> 단변량으로는 안 보이던 패턴으로, "활동 회원이라도 상품이 3개 이상이면 위험도가 급증"합니다(3개·비활동 92.2%, 4개·비활동 92.7%). 활동성 하나만으로는 안전하지 않고 상품 수와 결합해서 봐야 합니다.

### 4.3 전처리 Pipeline

- 수치형 결측 처리: 불필요 (결측 0건)
- 범주형 결측 처리: 불필요 (결측 0건)
- 범주형 인코딩: `OneHotEncoder(handle_unknown="ignore")` — `Geography`, `Gender`
- 수치형 스케일링: 미사용 (트리 계열 모델 중심이라 스케일에 영향받지 않음, `passthrough`)
- 불균형 처리: `class_weight="balanced"` / `scale_pos_weight` + threshold 최적화 (SMOTE 등 오버샘플링은 미사용)
- Feature 생성: 원본 Feature 그대로 사용 (연령대 구간화는 세그먼트 성능 분석용으로만 파생, 모델 입력 Feature는 아님)

전처리기는 Train 데이터 또는 교차검증의 학습 fold에만 `fit`하고 Validation과 Test에는 `transform`만 적용합니다. SMOTE를 사용한다면 `imblearn.Pipeline`의 학습 fold 안에서만 수행합니다.

## 5. 모델링과 검증

### 5.1 전체 흐름

```mermaid
flowchart LR
    A["비즈니스 문제 정의"] --> B["데이터 품질·EDA"]
    B --> C["데이터 분리"]
    C --> D["전처리 Pipeline"]
    D --> E["기준 모델·후보 모델 비교"]
    E --> F["Validation 임계값 결정"]
    F --> G["최종 Test 평가"]
    G --> H["Pipeline 저장"]
    H --> I["Streamlit 추론"]
    I --> J["고객 유지 전략"]
```

### 5.2 데이터 분리

| 데이터 | 비율·기간 | 용도 |
| --- | --- | --- |
| Train | 60% (약 99,020행) | 전처리기와 모델 학습 |
| Validation | 20% (약 33,007행) | 모델·파라미터·임계값 결정 |
| Test | 20% (약 33,007행) | 모든 결정 후 최종 1회 평가 |

- 분리 방식: Stratified random split (Target 비율 유지)
- 분리 근거: `CustomerId` 그룹 분할과 무작위 분할을 비교 실험한 결과 성능 차이가 미미(F1 0.002)해, 더 단순한 무작위 stratify 분할을 채택
- Random seed: 42

### 5.3 평가 지표

| 지표 | 사용 목적 |
| --- | --- |
| Recall | 실제 이탈 고객을 얼마나 찾았는지 확인 |
| Precision | 이탈 예측 고객 중 실제 이탈 비율 확인 |
| F1-score | Precision과 Recall의 균형 확인 |
| PR-AUC | 클래스 불균형 상황의 탐지 성능 확인 |
| Confusion Matrix | FN과 FP의 실제 고객 수 확인 |
| Lift / Top-K Capture | 제한된 유지 활동 예산의 효율 확인 |

모델 선정의 최우선 지표는 **Validation F1**이며, 이후 실제 판단 기준(threshold)은 **비용행렬(FN:FP=3:1) 기반 총비용**으로 별도 결정합니다. 이탈 고객을 놓치는 비용(FN)이 불필요한 상담 비용(FP)보다 크다고 가정했기 때문에, 단일 지표(F1)만으로 threshold까지 정하지 않고 비즈니스 비용을 반영한 탐색을 추가로 거칩니다.

> DummyClassifier 기준선은 이번 파이프라인에 포함되어 있지 않습니다. 추가하려면 `src/train_ml.py`의 `get_search_spaces()`에 `sklearn.dummy.DummyClassifier`를 등록하면 됩니다.

> **읽기 전 참고**: 아래 5.4~5.6은 프로젝트 초기 파이프라인(v1)의 1차 비교 기록입니다. 이후 팀원이 데이터 누수 방지 절차로 전체 파이프라인을 독립 재검증했고(v2), 최종 채택 모델이 바뀌었습니다 — v1이 "틀렸다"기보다는 더 엄격한 검증 절차를 거친 v2로 교체된 것입니다. v1 vs v2 최종 비교는 **§5.7**을 참고하세요.

### 5.4 모델 비교 (Validation, `artifacts/model_comparison.csv`)

| 모델 | 주요 설정 | Accuracy | Precision | Recall | F1 | ROC-AUC | 결정 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 로지스틱회귀 | RandomizedSearchCV 튜닝, `class_weight="balanced"` | 0.748 | 0.443 | 0.743 | 0.555 | 0.816 | 후보 |
| XGBoost | RandomizedSearchCV 튜닝, `scale_pos_weight` | 0.817 | 0.548 | 0.783 | 0.644 | 0.886 | 후보 |
| LightGBM | RandomizedSearchCV 튜닝, `scale_pos_weight` | 0.810 | 0.534 | 0.796 | 0.639 | 0.888 | 후보 |
| **랜덤포레스트** | 기본 파라미터(대용량 데이터라 튜닝 생략) | **0.819** | 0.552 | 0.778 | **0.646** | 0.884 | **최종 채택 (Validation F1 최고)** |
| Voting(4개 전체) | Soft voting, 4개 모델 | 0.812 | 0.537 | 0.794 | 0.641 | 0.883 | 앙상블 비교용 |
| Voting(RF+XGB+LGBM) | Soft voting, 상위 3개 | 0.816 | 0.546 | 0.785 | 0.644 | 0.888 | 앙상블 비교용 |
| Stacking(RF+XGB+LGBM→LR) | Stacking, meta=LogisticRegression | 0.807 | 0.530 | **0.802** | 0.638 | 0.887 | 앙상블 비교용, Recall 최고 |

<!-- 모델 수보다 동일한 split과 지표로 공정하게 비교하는 것이 중요합니다. -->

### 5.5 최종 모델과 임계값

| 항목 | 내용 |
| --- | --- |
| 최종 모델 | 랜덤포레스트 (`n_estimators=150, max_depth=10, class_weight="balanced"`) |
| 선정 근거 | Validation F1 최고(0.646) + 튜닝된 XGBoost/LightGBM과 큰 차이 없이 대등한 성능, 대용량 데이터에서 튜닝 없이도 우수 |
| 선택한 threshold | 0.2 (확률 보정 후 기준) |
| threshold 선정 방법 | Validation에서 0.1~0.9까지 탐색하며 비용행렬(FN×3 + FP×1) 총비용이 최소가 되는 지점 채택. 확률 보정(Isotonic Regression) 이후 확률 스케일이 바뀌어 재탐색함 |
| 모델 저장 경로 | `models/churn_pipeline.joblib` (`.gitignore`로 제외 — `python -m src.train_ml`로 로컬 생성) |
| 산출물 경로 | `artifacts/model_comparison.csv`, `threshold_search.csv`, `calibration_before.csv`, `calibration_after.csv`, `segment_*.csv` |

### 5.6 최종 Test 결과

<!-- 최종 모델과 threshold를 모두 결정한 뒤 한 번만 작성합니다. PR-AUC는 별도로 계산하지 않았습니다 — ROC-AUC(Validation 0.884)만 확인함. -->

| Precision | Recall | F1-score | Accuracy | Brier Score(보정 후) |
| ---: | ---: | ---: | ---: | ---: |
| 0.553 | 0.779 | 0.647 | 0.820 | 0.101 |

보정 전 Brier Score는 0.131이었고, `CalibratedClassifierCV(method="isotonic")` 적용 후 0.101로 23% 개선되었습니다 — 판별력(F1·Recall)은 유지한 채 확률 자체의 신뢰도만 끌어올린 결과입니다. 자세한 Confusion Matrix는 Streamlit 앱의 "모델비교"·"임계값보정" 페이지에서 확인할 수 있습니다.

### 5.7 v2 재검증과 최종 채택

팀원이 v1과 독립적으로, **모델 선정·확률보정·threshold 결정을 전부 학습에 쓰지 않은 데이터에서만 내리도록** 파티션을 다시 설계해(Test 20% 봉인 + 나머지에서 threshold 전용 holdout 별도 분리) 파이프라인을 재실행했습니다. 최종 채택은 **CatBoost+LightGBM+XGBoost 동일가중 앙상블**입니다.

두 파이프라인의 Test 33,007명이 완전히 동일한 고객(행 ID SHA256 해시로 확인)임을 검증한 뒤 같은 조건으로 비교했습니다:

| 지표 | v1 (랜덤포레스트+Isotonic) | v2 (앙상블, raw) | Δ |
| --- | ---: | ---: | ---: |
| threshold | 0.2000 | 0.2321 | — |
| ROC-AUC | 0.8848 | 0.8905 | +0.0057 |
| PR-AUC | 0.6958 | 0.7315 | +0.0357 |
| Brier ↓ | 0.1012 | 0.0977 | −0.0035 |
| Accuracy | 0.8200 | 0.8270 | +0.0070 |
| Precision | 0.5530 | 0.5667 | +0.0137 |
| F1 | 0.6467 | 0.6546 | +0.0079 |
| Recall | 0.7786 | 0.7748 | −0.0038 |

Recall만 0.4%p 소폭 트레이드오프이고 나머지 전 지표에서 v2가 우세합니다. threshold는 v2 저자 본인의 최종 선택(`recall_at_least_80`, 0.2078)이 아니라, 기존 모델과 같은 비용행렬(FN:FP=3:1) 방식으로 **v2의 독립 threshold-holdout(13,203행, 학습에 전혀 미사용)** 에서 계산한 값을 채택했습니다.

> ⚠️ **정정 이력**: 처음에는 이 threshold를 우리 쪽 Validation split에서 직접 재탐색해 0.25를 얻었으나, 그 Validation의 89.83%가 v2 최종 재학습 데이터와 겹치는 오염이 발견되어 폐기하고 위 독립 holdout 값(0.2321)으로 교체했습니다. Test 지표 자체는 봉인 Test가 완전히 독립이라 영향 없습니다. 자세한 경위는 Streamlit "임계값보정" 페이지와 `scripts/generate_v2_comparison.py`의 주석을 참고하세요.

산출물: `scripts/generate_v2_comparison.py` · `artifacts/v2_own/*.csv`(v2 자체 검증 여정) · `artifacts/v2_comparison/*.csv`(v1·v2 헤드투헤드·세그먼트) · `notebooks/modeling_v2/`(팀원 검증 노트북 01~08, 재현 가능)

## 6. Streamlit 서비스

### 6.1 화면 구성

템플릿의 3화면 구성 대신, 원본 탭 6개를 각각 별도 페이지로 분리해 `st.navigation`으로 아이콘·섹션 그룹을 구성했습니다(`streamlit_app/pages/`). 홈 화면의 **모델 선택 토글(기존 v1 ↔ v2, 기본값 v2)** 이 실시간 예측이 필요한 페이지들의 동작을 전환합니다.

| 페이지 | 주요 기능 |
| --- | --- |
| 🏠 홈 (`app.py`) | 모델 선택 토글, 선택 모델 요약(threshold·Brier), 핵심 지표 요약 카드, 페이지 바로가기 |
| 🔍 개별진단 | 고객 정보 입력 → 이탈 확률 + SHAP 개인별 설명 + 위험도 게이지 (기존/v2 토글 연동) |
| 📊 현황 | 국가·성별·상품수·연령대별 이탈률, 전역 SHAP 변수 중요도 (기존/v2 토글 연동) |
| ⚖️ 모델비교 | v2 자체 검증 여정 1단계 — 후보 7종(CatBoost/LightGBM/XGBoost/RF/KNN/SVM/로지스틱회귀) CV 비교 |
| 🔧 파라미터비교 | v2 검증 여정 2단계 — Optuna 튜닝 효과, 앙상블 가중치 70개 조합 탐색 |
| 🎯 임계값보정 | v2 검증 여정 3단계 — 확률보정 방식 비교(raw 채택) + 독립 threshold-holdout 기준 비용행렬 threshold 결정(튜닝 곡선 포함) |
| 🧩 세그먼트 | 국가/성별/연령대/상품수 기준 Recall·Precision 분해 (기존/v2 나란히 비교) |

> 모델비교·파라미터비교·임계값보정 3개 페이지는 v1 vs v2 head-to-head 비교가 아니라 **v2가 실제로 거친 검증 과정**을 보여줍니다. v1 vs v2 최종 비교 수치는 §5.7과 `artifacts/v2_comparison/`을 참고하세요.

### 6.2 서비스 화면

<!-- streamlit run streamlit_app/app.py 실행 후 각 페이지를 캡처해 docs/images/에 추가하고 아래 경로를 채워주세요. -->

`[각 페이지 스크린샷을 docs/images/에 추가 후 링크 연결 필요]`

### 6.3 추론 원칙

- Streamlit에서는 모델을 다시 학습하지 않습니다.
- 모델이 두 개입니다 — v1은 `models/churn_pipeline.joblib`(전처리기 포함 Pipeline, `src/predict.py`), v2는 `models/v2/churn_pipeline_v2.joblib`(CatBoost+LightGBM+XGBoost 앙상블 번들, `src/predict_v2.py`). 둘 다 `.gitignore` 대상이라 저장소에 없으며, 팀 디스코드로 공유받아 배치합니다(자세한 안내는 [`SETUP_GUIDE.md`](./SETUP_GUIDE.md)).
- 앱과 학습 코드가 동일한 추론 함수(`src/predict.py`, `src/predict_v2.py`)를 사용합니다.
- v2는 예측 확률에 3개 모델 평균을, SHAP 개인별 설명에는 대표 모델 CatBoost를 사용합니다(세 모델 성능이 사실상 동률이고, CatBoost가 범주형을 원핫인코딩 없이 다뤄 설명이 더 깔끔하기 때문).
- 입력값이 달라지면 모델의 실제 이탈 확률도 달라집니다.
- 모델 파일이나 입력값에 문제가 있으면 이해할 수 있는 오류 메시지를 표시합니다.

## 7. 고객 유지 전략

| 위험 등급 | 기준(보정된 이탈확률) | 권장 활동 | 예상 비용·제약 |
| --- | --- | --- | --- |
| 저위험 | 12% 미만 | 일반 고객 관리, 별도 개입 없음 | 비용 거의 없음 |
| 중위험 | 12% ~ 20% | 알림 발송, 상품 추천, 가벼운 혜택 제공 | 낮은 비용, 자동화 가능 |
| 고위험 | 20% 이상 | 담당자 우선 상담, 맞춤형 혜택·상품 변경 제안 | 상담 인력 투입 필요, FN(놓친 이탈) 방지가 목적이므로 우선 배정 |

<!-- 중위험 경계(12%)는 최종 threshold(20%)의 60% 지점으로 설정한 것으로, streamlit_app/pages/1_개별진단.py의 mid_th 로직과 일치합니다. -->

<!-- Feature Importance 또는 SHAP은 인과관계가 아니라 예측 기여도로 해석합니다. -->

## 8. 프로젝트 구조

<!-- 아래는 v2 채택(PR #2 병합) 이후 기준 실제 구조입니다. docs/reports/tests는 아직 내용이 비어있고 폴더만 있습니다(.gitkeep). -->

```text
2nd_project_team6/
├── README.md
├── SETUP_GUIDE.md            # 두 모델(v1/v2) 준비 방법, 에러 해결표
├── requirements.txt
├── .gitignore                # models/ 는 여기서 제외됨 (대용량, 로컬 재생성)
├── .env.example
├── docs/                     # (비어있음, .gitkeep)
├── data/
│   ├── raw/
│   │   └── train.csv
│   ├── interim/               # (비어있음, .gitkeep)
│   └── processed/             # (비어있음, .gitkeep)
├── notebooks/
│   └── modeling_v2/           # 팀원의 v2 leakage-safe 재검증 노트북 01~08 + 파이프라인 스크립트
│       └── final_refit_outputs_roc_auc_v2/   # 최종 재학습 산출물(sealed test 지표, threshold 후보 등)
├── src/
│   ├── paths.py               # 공통 경로 상수 (v1/v2 모두)
│   ├── data.py                # 데이터 로드 + Train/Val/Test 분할
│   ├── features.py             # 전처리 파이프라인, 한글 라벨 매핑
│   ├── evaluate.py             # 평가지표, threshold 탐색, 세그먼트 분해
│   ├── train_ml.py             # v1 학습 오케스트레이션 (python -m src.train_ml)
│   ├── predict.py              # v1 아티팩트 로드 + 추론 함수 (학습·앱 공용)
│   └── predict_v2.py           # v2 아티팩트 로드 + 추론·SHAP·threshold 메타데이터
├── scripts/
│   └── generate_v2_comparison.py   # v1·v2를 동일 봉인 Test에서 비교, threshold 재검증
├── models/                   # .gitignore로 제외 — 디스코드로 공유받아 배치 (SETUP_GUIDE 참고)
│   ├── churn_pipeline.joblib       # v1
│   └── v2/
│       └── churn_pipeline_v2.joblib
├── artifacts/
│   ├── model_comparison.csv, threshold_search.csv, calibration_before/after.csv,
│   │   segment_{age,gender,geography,products}.csv   # v1 산출물
│   ├── v2_own/                # v2 자체 검증 여정 산출물(후보비교·튜닝·앙상블·보정·threshold)
│   └── v2_comparison/         # v1 vs v2 헤드투헤드·세그먼트 비교
├── streamlit_app/
│   ├── app.py                 # st.navigation 기반 진입점 + 모델 선택 토글 + 랜딩 화면
│   ├── common.py               # 캐시 로더 공유 + 모델 선택 상태 관리
│   └── pages/
│       ├── 1_개별진단.py         # 기존/v2 토글 연동
│       ├── 2_현황.py            # 기존/v2 토글 연동
│       ├── 3_모델비교.py         # v2 검증 여정 1단계
│       ├── 4_파라미터비교.py     # v2 검증 여정 2단계
│       ├── 5_임계값보정.py       # v2 검증 여정 3단계
│       └── 6_세그먼트.py         # 기존/v2 비교
├── reports/                  # (비어있음, .gitkeep)
└── tests/                    # (비어있음, .gitkeep)
```

## 9. 실행 방법

### 9.1 환경 구성

Python 3.11 이상을 권장합니다(`requirements.txt` 버전 기준으로 검증됨). 자세한 트러블슈팅은 [`SETUP_GUIDE.md`](./SETUP_GUIDE.md) 참고.

```bash
git clone https://github.com/naeuneo/2nd_project_team6.git
cd 2nd_project_team6
pip install -r requirements.txt
```

### 9.2 모델 준비

`models/`는 `.gitignore`에 포함되어 있어 저장소에 모델 파일이 없습니다. 모델이 **두 개**입니다 — 홈 화면 토글로 전환하며 씁니다.

- **v2(기본값, 최종 채택)**: 팀원 전용 파이프라인(`notebooks/modeling_v2/`)으로 학습한 모델이라 아래 명령으로 재현되지 않습니다. **디스코드로 공유받은 `churn_pipeline_v2.joblib`을 `models/v2/`에 배치**하세요.
- **v1(비교용)**: 아래 명령으로 직접 학습하거나(수 분 소요), 마찬가지로 공유받아 `models/churn_pipeline.joblib`에 배치할 수 있습니다.

```bash
python -m src.train_ml
```

자세한 준비 방법과 에러 해결표는 [`SETUP_GUIDE.md`](./SETUP_GUIDE.md)를 참고하세요.

### 9.3 Streamlit 실행

```bash
streamlit run streamlit_app/app.py
```

둘 중 하나만 준비해도 그 모델로는 바로 실행되며, 준비 안 된 모델로 토글을 전환하면 파일이 없다는 에러가 표시됩니다.

<!-- 최종적으로 설치부터 실행까지 2~3개 명령으로 재현할 수 있게 정리합니다. -->

## 10. 협업 방식

### 10.1 팀원과 역할

| 팀원 | 주 담당 | 검토 역할 |
| --- | --- | --- |
| `[팀원 1]` | PM·요구사항·문서 통합 | 전체 결과와 발표 흐름 검토 |
| `[팀원 2]` | 데이터 품질·EDA·Feature | 데이터 누수와 전처리 검토 |
| `[팀원 3]` | 모델링·평가·모델 저장 | 지표와 검증 방식 검토 |
| `[팀원 4]` | 추론 함수·Streamlit·통합 | 입력 스키마와 실행 환경 검토 |

역할을 완전히 분리하지 않고, 각 작업에 담당자와 검토자를 지정합니다.

### 10.2 이틀 일정

| 일정 | 완료 목표 |
| --- | --- |
| 1일 차 오전 | 주제·사용자·Target·예측 시점 확정, Data Card, 검증 계획 |
| 1일 차 오후 | 데이터 품질·EDA, 전처리 Pipeline, 기준 모델과 후보 모델 비교 |
| 2일 차 오전 | 최종 후보 결정, Validation threshold, 최종 Test, 모델 저장, Streamlit 연결 |
| 2일 차 오후 | README·보고서·발표자료, 통합 테스트, 다른 PC 실행, 발표 리허설 |

### 10.3 Git 규칙

- `main` 브랜치에 직접 작업하지 않습니다.
- `feature/eda`, `feature/model`, `feature/streamlit` 등 기능 브랜치를 사용합니다.
- Pull Request 또는 상호 검토 후 병합합니다.
- 병합 전 실행 오류와 충돌 여부를 확인합니다.
- `.env`, API Key, 비밀번호, 가상환경, 대용량 원본은 커밋하지 않습니다.
- README, 보고서, 발표자료와 실제 모델의 성능 수치를 일치시킵니다.

## 11. 산출물

- [ ] 데이터 전처리 결과서
- [ ] 모델 학습 결과서
- [ ] 학습된 최종 모델과 메타데이터
- [ ] Streamlit 시연 화면
- [ ] README
- [ ] 발표자료

## 12. 프로젝트 한계

- 실제 관측이 아니라 원본 은행 이탈 데이터(10,000행)를 생성모델로 증폭한 **합성 데이터**입니다. 분포는 원본과 비슷하지만 완전히 동일하지는 않습니다.
- 원본을 16배 증폭한 데이터라 특정 패턴이 과대·과소 대표됐을 가능성이 있습니다.
- 날짜·관찰기간이 없는 **정적 스냅샷**이라, 특정 미래 기간의 이탈을 예측하는 것이 아니라 "현재 시점 위험도 분류"로만 해석해야 합니다.
- SHAP 기여도는 상관관계 기반이며 이탈의 **인과적 원인이 아닙니다**.
- 세그먼트별 성능 편차가 존재합니다 — 예를 들어 국가별로는 Spain(Recall 약 69~70%)이 Germany(87~89%)보다 낮고, 연령대별로는 18-29세(Recall 약 36%)가 다른 연령대보다 낮습니다(v1·v2 공통, `artifacts/v2_comparison/segment_*.csv` 참고). **v2로 교체해도 이 구조적 약점은 해소되지 않습니다** — 기저 이탈률이 낮아 학습 신호가 적은 세그먼트일수록 공통적으로 취약한 패턴이라, 모델 선택이 아니라 피처·데이터 차원의 문제로 보입니다. 실무 적용 전 이런 세그먼트는 모델 예측을 그대로 신뢰하지 말고 별도 보완을 검토해야 합니다.

## 13. 제출 전 체크리스트

### 데이터·검증

- [ ] 데이터 출처, 라이선스, Target 생성 규칙을 기록했습니다.
- [ ] 예측 시점 이후의 미래·사후 Feature를 제거했습니다.
- [ ] 데이터를 분리한 뒤 Train에만 전처리기를 `fit`했습니다.
- [ ] 모든 모델에 동일한 split과 평가 지표를 사용했습니다.
- [ ] Test를 모델·파라미터·threshold 선정에 사용하지 않았습니다.
- [ ] threshold는 Validation에서 결정하고 Test에 고정했습니다.

### 모델·서비스

- [ ] Dummy 기준선을 포함해 모델을 비교했습니다.
- [ ] Accuracy뿐 아니라 Recall, F1, PR-AUC를 확인했습니다.
- [ ] 저장 모델을 새 프로세스에서 다시 불러왔습니다.
- [ ] 신규 고객 한 명의 이탈 여부와 확률을 예측했습니다.
- [ ] 학습과 Streamlit의 Feature 이름·자료형·순서가 같습니다.
- [ ] Streamlit에서 모델을 다시 학습하지 않습니다.

### 재현·발표

- [ ] README 명령으로 다른 환경에서 실행할 수 있습니다.
- [ ] README, 보고서, 발표자료의 성능 수치가 일치합니다.
- [ ] 예측 결과가 구체적인 고객 유지 활동으로 연결됩니다.
- [ ] 데이터와 모델의 한계를 발표자료에 포함했습니다.

## 14. 참고 자료

- 데이터 출처: https://www.kaggle.com/competitions/playground-series-s4e1
- 원본 데이터(증폭 전): [Churn_Modelling (Bank Customer Churn)](https://www.kaggle.com/datasets/shubh0799/churn-modelling)
- 사용한 주요 라이브러리: `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `streamlit`, `plotly`, `pandas`, `joblib` (`requirements.txt` 참고)

## 15. 라이선스

<!-- 코드 라이선스와 데이터 라이선스는 구분해서 작성합니다. -->

- 프로젝트 코드: 교육 목적 (부트캠프 단위 프로젝트) — 별도 오픈소스 라이선스 지정 여부는 팀 논의 필요
- 사용 데이터: Kaggle Competition Rules (Playground Series S4E1) — 재배포·상업적 이용 전 대회 페이지의 정확한 라이선스 조건 확인 필요

