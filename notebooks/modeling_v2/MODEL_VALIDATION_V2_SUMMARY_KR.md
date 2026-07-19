# 고객 이탈 모델 재분석 최종 요약

> 최초 작성일: 2026-07-16 / 최종 갱신일: 2026-07-18  
> 대상 저장소: `2nd_project_team6`  
> 작업 브랜치: `feature/model-validation-v2`  
> 현재 상태: 01~08, 최종 재학습, 봉인 Test 1회 평가 완료  
> 중요: 기존 Streamlit 모델·화면은 변경하지 않았고, 커밋·푸시도 하지 않았습니다.

> 최종 평가 기준: 모델 선택은 **ROC-AUC 1순위**, 이탈 고객 관리 전략은
> **PR-AUC·Top-k 2순위**  
> 최종 Test: ROC-AUC `0.890498`, PR-AUC `0.731492`, Recall `0.796964`

## 1. 왜 데이터분석을 다시 시작했는가

기존 Streamlit 모델은 이미 하이퍼파라미터 튜닝, Isotonic calibration,
threshold 조정까지 완료되어 Recall 중심으로 괜찮은 결과를 보여주고 있었습니다.
하지만 모델을 더 신뢰하고 개선하려면 다음 문제를 먼저 정리할 필요가 있었습니다.

1. 기존 Validation이 모델 선택, calibration 학습, threshold 탐색에 반복 사용됐습니다.
   같은 데이터에 여러 의사결정이 맞춰지면 성능이 실제보다 낙관적으로 보일 수 있습니다.
2. 기존 Test가 중간 결과 확인과 calibration 평가 등에 여러 차례 사용됐습니다.
   최종 성능을 공정하게 판단하려면 Test는 마지막 한 번까지 봉인해야 합니다.
3. 데이터가 원본 약 1만 건을 약 16.5만 건으로 합성 확장했을 가능성을
   초기 가정으로 두었지만, 이는 확정된 생성 이력이 아니었습니다. 최종 절차는
   이 가정에 의존하지 않고 `CustomerId`, `Surname`을 모델 피처에서 제외했습니다.
4. 기존 모델의 높은 Recall은 모델 자체의 순위 판별력뿐 아니라
   `class_weight`와 낮은 threshold의 영향도 컸습니다.
5. 따라서 calibration과 threshold 전에 모델 자체의 ROC-AUC를 우선 높이고,
   모든 전처리와 변수 선택을 fold 내부에서 수행하는 새 검증 절차가 필요했습니다.

## 2. 새 분석의 기본 원칙

- 전체 165,034행 중 Test 20%인 33,007행을 최초 1회 분리하고 봉인
- 나머지 Development 132,027행에서만 모델·피처·파라미터 선택
- 학습이 필요한 전처리는 각 CV train fold에서만 적합
- Kaggle 평가 기준과 이탈 여부 순위화를 반영해 ROC-AUC를 모델 선택의 1순위,
  PR-AUC를 이탈 고객 관리 전략의 2순위로 사용
- Precision, Recall, F1은 threshold 0.5의 참고 지표로만 사용
- 최종 실험은 ordinary Stratified CV를 사용하고 `CustomerId`는 분할 기준과
  모델 피처에서 모두 제외
- `id`, `CustomerId`, `Surname`은 production-safe 모델 피처에서 제외
- calibration과 threshold는 서로 다른 예약 데이터에서 수행
- 최종 모델·보정·threshold를 고정한 뒤 봉인 Test를 한 번만 사용

## 3. 단계별 진행 상황

| 단계 | 수행 내용 | 핵심 결과 | 판단 |
|---|---|---|---|
| 01 | 7개 baseline 모델 Stratified 5-fold | CatBoost ROC-AUC 0.889123로 1위 | 세 부스팅 모델 유지 |
| 02 | 비선형·상호작용·비율·로그 피처 ablation | 최고 0.889139, 개선 +0.000016 | 원본 10개 유지 |
| 03 | Elastic Net·트리 기반 변수 선택 | 원본 10개 CatBoost 0.889123가 최고 | 변수 선택 이득 없음 |
| 04 | 통계·규제·안전 피처 검증 | 최고 개선 +0.000165지만 절대 성능은 baseline보다 낮음 | 원본 10개 확정 |
| 05 | 3개 부스팅 모델 ROC-AUC Optuna | Tuned XGBoost 0.889491, blend 0.889713 | 튜닝 성공 |
| 06 | 2×5 repeated Stratified 앙상블 | 동일 평균 0.889762 | 3모델 각 1/3 채택 |
| 07 | raw·Platt·Isotonic calibration 비교 | raw Brier 0.098762로 최고 | 추가 보정 없음 |
| 08 | Threshold·Top-k·ROI·연령 분석 | ROC 0.890391, Recall 80% 정책 | 최종 재학습 후 재검증 |
| 최종 | 118,824행 재학습·Test 1회 평가 | Test ROC 0.890498, PR 0.731492 | 일반화 성능 확인 |

## 4. 단계별 핵심 해석

### 01. Baseline

| 모델 | ROC-AUC | PR-AUC |
|---|---:|---:|
| CatBoost | **0.889123** | **0.730314** |
| LightGBM | 0.888879 | 0.729988 |
| XGBoost | 0.888469 | 0.729287 |
| Random Forest | 0.874420 | 0.701525 |
| KNN | 0.870148 | 0.696066 |
| Linear SVM | 0.819306 | 0.590577 |
| Logistic Regression | 0.818867 | 0.594473 |

CatBoost가 ROC-AUC 1위였지만 LightGBM과 차이는 `+0.000244`로 작았습니다.
따라서 CatBoost를 제외하지 않고 CatBoost·LightGBM·XGBoost를 이후 단계에서
계속 비교했습니다.

### 02. Feature Engineering

- 연령 구간, 연령 제곱, 활동성·상품수 상호작용
- 잔액·연봉 비율과 로그 변환
- 국가·성별·활동성 결합

등을 실험했습니다.

최고 결과는 CatBoost ratios/logs의 ROC-AUC `0.889139`였습니다.
자기 baseline 대비 상승폭은 `+0.000016`에 불과했습니다.

트리 모델은 연령 구간, 단조 변환, 단순 상호작용을 자체 분할로 상당 부분
표현할 수 있기 때문에, 수작업 피처가 새로운 정보를 거의 추가하지 못한 것으로
해석했습니다. 모든 피처를 한꺼번에 추가하면 오히려 성능이 하락했습니다.

### 03. 변수 선택

| 후보 | 모델 | 피처 수 | ROC-AUC |
|---|---|---:|---:|
| 원본 baseline | CatBoost | 10 | **0.889123** |
| Elastic 선택 | CatBoost | 29 | 0.888884 |
| Engineered/union | CatBoost | 29 | 0.888875 |

Elastic Net은 평균 29개를 모두 유지해 실질적인 변수 제거가 일어나지 않았고,
선택 결과도 원본 10개보다 낮았습니다. 초기 PR-AUC 실험에서 Surname 메타피처가
높은 수치를 보였지만 반복 구조 의존 위험과 설명 가능성 문제로 최종 ROC 트랙에는
사용하지 않았습니다.

### 04. 통계·규제·production-safe 피처 검증

파일명에는 `group`이 남아 있지만 최종 실행은 CustomerId Group CV가 아니라
ordinary Stratified 5-fold입니다. CustomerId 생성 구조가 확인되지 않았기
때문에 grouping 가정을 철회했습니다.

| 후보 | 모델 | ROC-AUC | 자기 baseline 대비 |
|---|---|---:|---:|
| product/finance | CatBoost | **0.889142** | +0.000019 |
| 원본 10개 | CatBoost | 0.889123 | 기준 |
| age nonlinear | XGBoost | 0.888634 | +0.000165 |
| 전체 안전 피처 34개 | CatBoost | 0.888962 | -0.000161 |
| L1 선택 | CatBoost | 0.888973 | +0.000011 vs all-safe |

XGBoost 연령 피처는 자기 baseline보다 좋아졌지만 절대 성능은 CatBoost 원본
baseline보다 낮았습니다. Ridge/Lasso/Elastic Net, Mutual Information,
fold-safe 선택도 원본 10개를 이기지 못했습니다.

따라서 05는 원본 10개 피처로 진행했습니다.

### 05. Optuna 하이퍼파라미터 튜닝

Development를 `Exited` 기준으로 층화 분리했습니다.

| 용도 | 행 수 | 비율 |
|---|---:|---:|
| 모델 선택·튜닝 | 105,621 | 80% |
| Calibration 예약 | 13,203 | 10% |
| Threshold 예약 | 13,203 | 10% |

봉인 Test 33,007행은 그대로 유지했습니다.

#### Tuned 모델 결과

| 모델 | Baseline ROC-AUC | Tuned ROC-AUC | 변화 |
|---|---:|---:|---:|
| XGBoost | 0.888469 | **0.889491** | **+0.001022** |
| CatBoost | 0.889123 | 0.889452 | +0.000329 |
| LightGBM | 0.888879 | 0.889408 | +0.000529 |

XGBoost와 CatBoost는 5/5 fold, LightGBM은 4/5 fold에서 ROC-AUC가
개선됐습니다. CatBoost는 느리지만 baseline 1위였고 앙상블 다양성도 확인해야
하므로 제외하지 않았습니다.

#### OOF 블렌딩

| 후보 | ROC-AUC | 최고 단일 모델 대비 |
|---|---:|---:|
| 탐색 가중치 | **0.889713** | +0.000222 |
| 상위 2모델 동일 평균 | 0.889701 | +0.000210 |
| 3모델 동일 평균 | 0.889700 | +0.000210 |

탐색 가중치는 같은 OOF 데이터에 과적합될 가능성이 있으므로 06의 2×5
repeated Stratified CV에서 다시 검증했습니다.

## 5. 기존 Streamlit 모델과의 관계

기존 Streamlit RandomForest는 별도 실험에서 calibration과 threshold 0.2 적용 후
대략 다음 수치를 기록했습니다.

- Precision 약 0.553
- Recall 약 0.779
- F1 약 0.647
- ROC-AUC 약 0.885

를 기록했습니다.

새 모델은 최종 Test에서 ROC-AUC `0.890498`, PR-AUC `0.731492`, Recall
`0.796964`, F1 `0.644810`을 기록했습니다. 하지만 기존 Streamlit 모델을 이번과
동일한 봉인 Test에서 함께 평가하지 않았으므로 서로 다른 분할에서 나온 과거
수치만으로 엄밀한 우위를 단정하지 않습니다. 기존 Streamlit 코드와 화면은 이번
분석에서 변경하지 않았습니다.

## 6. 최종 확정 사항

- 모델 선택 1순위는 ROC-AUC, 관리 전략 보조 지표는 PR-AUC·Top-k
- 최종 피처는 원본 10개
- `id`, `CustomerId`, `Surname` 제외
- CatBoost·LightGBM·XGBoost 각각 `1/3` 동일 평균
- 고정 반복 수: CatBoost 395, LightGBM 624, XGBoost 349
- Calibration은 별도 변환 없는 `raw`
- model-selection+calibration 118,824행으로 최종 재학습
- 최종 threshold: `0.2078145838`
- 운영 정책: `recall_at_least_80`
- 봉인 Test 33,007행은 이미 한 번 평가함
- Test 결과를 보고 모델·피처·파라미터·threshold를 다시 조정하지 않음
- 커밋·푸시·Streamlit 반영은 팀 합의 후 진행

## 7. 최종 Test 핵심 결과

| 지표 | Test 결과 |
|---|---:|
| ROC-AUC | **0.890498** |
| PR-AUC | **0.731492** |
| Brier score | **0.097719** |
| Log loss | **0.318452** |
| Accuracy | 0.814221 |
| Precision | 0.541440 |
| Recall | 0.796964 |
| F1 | 0.644810 |

Threshold validation ROC-AUC `0.890460`과 Test `0.890498`이 거의 같아 뚜렷한
과적합 징후 없이 일반화 성능이 유지됐습니다.

Test 고객 33,007명 중 10,280명, 즉 31.14%를 관리 대상으로 선정했고 실제
이탈자 6,984명 중 5,566명을 포착했습니다.

## 8. 팀원 공유용 한 문장

> ROC-AUC를 1순위로 데이터 누수 없이 01부터 다시 검증한 결과, 원본 10개 피처의
> 튜닝된 CatBoost·LightGBM·XGBoost 동일 가중치 앙상블을 최종 선택했습니다.
> 별도 threshold-validation에서 Recall 80% 정책을 고정하고 봉인 Test를 한 번만
> 평가했으며, 최종 ROC-AUC 0.89050, PR-AUC 0.73149, Recall 0.79696으로
> Validation과 거의 동일한 일반화 성능을 확인했습니다.

## 9. 최종 파일과 현재 경계

| 파일 | 역할 |
|---|---|
| `final_refit_outputs_roc_auc_v2/final_refit_ensemble.joblib` | 최종 추론 모델 |
| `final_refit_outputs_roc_auc_v2/final_refit_manifest.json` | 입력·설정·artifact 해시 |
| `final_refit_outputs_roc_auc_v2/final_policy.json` | 최종 threshold 정책 |
| `final_refit_outputs_roc_auc_v2/sealed_test_metrics.csv` | 최종 Test 지표 |
| `final_refit_outputs_roc_auc_v2/sealed_test_top_k.csv` | 최종 Test Top-k |

- 기존 `src/`, `models/`, `artifacts/`, `streamlit_app/`는 변경하지 않았습니다.
- 커밋·푸시하지 않았습니다.
- Test는 이미 공개됐으므로 결과를 보고 추가 튜닝하지 않습니다.
- 다음 단계는 팀 리뷰, 발표 자료 정리, Streamlit 연동 여부 결정입니다.
- `modeling_v2` 폴더를 ZIP으로 공유하면 코드·노트북·결과·artifact가 함께
  전달됩니다. Git에서는 결과 폴더가 `.gitignore`되어 별도로 합의해야 합니다.
