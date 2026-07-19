# Modeling v2 — ROC-AUC 중심 재검증

이 디렉터리는 팀 저장소의 기존 `src/train_ml.py`와 산출물을 덮어쓰지 않는 독립 검증 실험 공간입니다.

## 실행

1. PyCharm에서 공식 팀 저장소 `2nd_project_team6`을 프로젝트로 엽니다.
2. 프로젝트 루트에서 `pip install -r notebooks/modeling_v2/requirements.txt`를 실행합니다.
3. `notebooks/modeling_v2/01_data_split_and_baseline_cv.ipynb`를 엽니다.
4. 커널로 프로젝트 가상환경을 선택한 뒤 **Run All**을 누릅니다.

Notebook은 전체 데이터에서 Test 20%를 최초 1회 봉인한 뒤, Development를
model-selection 80% / calibration 10% / threshold 10%로 먼저 고정합니다.
01~06은 model-selection에서만 5-fold 또는 repeated 5-fold CV를 수행합니다.

## 진행 상황과 재시작

- 모델별 셀이 분리되어 있어 하나씩 실행할 수 있습니다.
- fold가 완료될 때마다 모든 평가 지표와 혼동행렬이 화면에 출력됩니다.
- 새 결과는 `outputs_roc_auc_v2/baseline_cv_folds.csv` 등에 즉시 저장됩니다.
- Notebook을 중단했다가 다시 실행하면 완료된 model/fold는 건너뜁니다.
- 분할 파일은 데이터 SHA-256과 설정이 일치할 때만 재사용됩니다.

## 공유본 구성

- 실행 완료 Notebook에는 표와 그래프 결과가 포함되어 있습니다.
- 요약 CSV, 분할 manifest, Optuna study, 최종 calibration artifact는 보존합니다.
- 용량이 큰 행 단위 OOF 예측과 전체 threshold·ROI 곡선은 공유본에서 제외하며,
  해당 Notebook 실행 셀을 다시 실행하면 재생성됩니다.
- 모든 결과 디렉터리는 `.gitignore` 대상입니다. Git으로 공유할 때는 실행된
  Notebook과 코드만 전달되며, `calibrated_ensemble.joblib`이 필요하면 별도로
  전달해야 합니다.

## 현재 검증 결과

아래 수치는 서로 다른 예약 partition의 결과이므로 최종 봉인 Test 성능으로
해석하지 않습니다.

| 단계 | 평가 데이터 | 핵심 결과 |
|---|---|---|
| 01 Baseline | model-selection 5-fold | CatBoost ROC-AUC `0.889123` |
| 06 최종 모델 후보 | model-selection 2×5 repeated CV | 3모델 단순 평균 ROC-AUC `0.889762`, PR-AUC `0.731683` |
| 07 Calibration | calibration 예약 데이터 | `raw` 유지, Brier `0.098762`, ROC-AUC `0.887316` |
| 08 운영 정책 | threshold-validation | ROC-AUC `0.890391`, PR-AUC `0.726945`, Brier `0.098854` |

08의 잠정 `recall_at_least_80` 정책은 threshold `0.205264`, Precision
`0.537113`, Recall `0.800286`, F1 `0.642806`, 대상 비율 `31.53%`입니다.
실제 캠페인 비용과 수용 인원을 확인한 뒤 정책을 고정해야 하며, 봉인 Test는
아직 사용하지 않았습니다.

## 출력 파일

- `split_manifest.json`: 데이터 해시와 분할 설정
- `development_indices.csv`: 개발 데이터 행 인덱스
- `test_indices_SEALED.csv`: 봉인된 Test 행 인덱스
- `baseline_cv_folds.csv`: 모델·fold별 상세 결과
- `stage_partition_manifest.json`: model-selection/calibration/threshold 분할 설정
- `baseline_cv_summary.csv`: fold 평균 리더보드
- `baseline_confusion_matrices.csv`: fold별 TN/FP/FN/TP

모델·피처·하이퍼파라미터·앙상블 선정의 1순위는 ROC-AUC, 2순위는
PR-AUC입니다. Accuracy·Precision·Recall·F1은 threshold 0.5 참고값이며,
운영 threshold는 08에서 별도로 정합니다.

## Feature Engineering 실험

Baseline 완료 후 `02_feature_engineering_cv.ipynb`를 실행합니다.

- 01에서 고정한 model-selection과 동일한 5-fold를 재사용합니다.
- CatBoost·LightGBM·XGBoost를 비교합니다.
- 비선형 구간, 상호작용, 비율·로그 피처를 묶음별로 ablation합니다.
- 기존 baseline 결과는 재학습하지 않고 가져옵니다.
- 같은 fold의 baseline 대비 paired ROC-AUC delta를 저장합니다.
- 결과는 `feature_outputs_roc_auc_v2/`에 저장됩니다.

## Variable Selection 실험

`03_variable_selection_cv.ipynb`는 중첩 CV로 변수 선택을 검증합니다.

- Inner CV: Elastic Net 파라미터 및 변수 선택
- Outer CV: 선택된 피처 집합의 CatBoost·LightGBM·XGBoost 성능 평가
- Surname·CustomerId·id는 production 후보에서 제외
- Elastic Net 선택과 LightGBM gain 상위 피처 합집합 비교
- 요약 결과에는 `_std` 컬럼을 생성하지 않음
- Inner/Outer 선택 기준은 ROC-AUC
- 결과는 `variable_selection_outputs_roc_auc_v2/`에 저장

## 통계·규제 기반 Feature Selection 안정성 점검

`04_group_cv_feature_selection.ipynb`는 기존 파일명을 유지하지만
CustomerId Group CV를 사용하지 않습니다. 01의 model-selection에서 ordinary
Stratified 5-fold CV를 사용합니다.

- Surname, id, CustomerId는 모델 피처에서 제외
- CustomerId와 Surname은 분할과 모델 피처에서 모두 제외
- 효과크기·카이제곱·Mutual Information 통계 탐색
- 안전한 도메인 피처 묶음별 CatBoost·LightGBM·XGBoost ablation
- Ridge·Lasso·Elastic Net 규제 모델 비교
- Outer train fold 안에서 L1·Elastic Net·MI 변수 선택
- 결과는 `robust_feature_outputs_roc_auc_v2/`에 저장
- 요약 결과에는 `_std` 컬럼을 생성하지 않음

## Optuna 하이퍼파라미터 튜닝

`05_hyperparameter_tuning.ipynb`는 04에서 선정한 production-safe baseline
10개 원본 피처를 기준으로 CatBoost·LightGBM·XGBoost를 튜닝합니다.

- 01에서 이미 고정한 model-selection만 사용
- Calibration, threshold, 봉인 Test는 Optuna objective에서 사용하지 않음
- 모델 선택 partition에서 5-fold `StratifiedKFold`
- ROC-AUC를 objective로 사용하고 trial·fold별 ROC-AUC와 PR-AUC를 즉시 출력
- SQLite study로 중단 후 재시작 및 추가 trial 지원
- baseline/tuned 동일 fold OOF 비교와 단순·가중 blend 후보 평가
- LightGBM·XGBoost는 standard 30 / thorough 60 trials
- 계산비용이 큰 CatBoost는 standard 20 / thorough 40 trials
- 결과는 `tuning_outputs_roc_auc_v2/`에 저장
- 요약 결과에는 `_std` 컬럼을 생성하지 않음

## Repeated CV 앙상블 검증

`06_statistical_ensemble.ipynb`는 05의 tuned CatBoost·LightGBM·XGBoost
단일 모델과 고정 가중치를 2×5 repeated Stratified CV에서 비교합니다.

- Calibration, threshold, 봉인 Test는 사용하지 않음
- 0.1 간격 3모델 확률 가중치와 rank average 비교
- fold별 paired ROC-AUC delta와 개선 fold 수 제공
- 최고 단일 모델 대비 개선이 0.0001 미만이면 최고 단일 모델 유지
- 최적 가중치가 단순 3모델 평균보다 0.0001 미만으로 좋으면 단순 평균 유지
- 결과는 `roc_ensemble_outputs_v2/standard/`에 저장

## 확률 보정 검증

`07_probability_calibration.ipynb`는 06에서 선택한
CatBoost·LightGBM·XGBoost 확률 후보를 검증합니다.

- Base model은 model-selection partition만 사용해 학습
- 예약 calibration 내부 5-fold cross-fitting으로 raw·Platt·Isotonic 비교
- Brier score·Log loss를 주 지표로 사용
- ECE·calibration intercept/slope·reliability curve를 함께 확인
- 최소 Brier 개선과 fold 일관성, Log loss·ROC-AUC·PR-AUC guardrail을 모두 통과할
  때만 보정법 채택
- threshold 예약 데이터와 봉인 Test는 사용하지 않음
- 선택된 base ensemble과 calibrator는 `calibration_outputs_roc_auc_v2/`에 저장

## Threshold·Top-k·ROI·연령 효과 분석

`08_threshold_topk_roi_age.ipynb`는 07 artifact를 고정하고 예약
threshold-validation에서 운영 정책을 비교합니다.

- 0.5, F1/F2, Youden J, Recall/Precision 제약, FN 비용 3배·5배 threshold
- 상위 5%~50% Top-k의 Precision·Recall·Lift·Gain
- 보수·기준·낙관 ROI 예시 시나리오와 순이익 최대 threshold
- 연령대별 실제 이탈률·평균 예측확률·포착 성능
- Age ALE로 모델이 학습한 국소적인 연령 위험 효과 설명
- permutation ROC-AUC를 1순위로 Age를 포함한 10개 피처의 예측 기여도 확인
- ROI 숫자는 예시이므로 실제 고객가치·비용으로 교체하기 전에는 최종 정책으로
  사용하지 않음
- threshold 정책을 하나로 확정하기 전까지 봉인 Test는 사용하지 않음

### 최종 재학습과 봉인 Test

08의 7~9절은 모델 선정이 모두 끝난 뒤의 최종화 단계입니다.

- 원본 10개 피처, Optuna 파라미터, 3모델 동일 가중치, `raw` 확률을 고정
- `model-selection + calibration` 118,824행으로 세 base model을 처음부터 재학습
- 독립 threshold-validation 13,203행에서 ROC-AUC·PR-AUC·Brier를 다시 확인
- 확률 분포 변화에 맞춰 `recall_at_least_80` threshold와 Top-k를 다시 계산
- 최종 artifact와 정책은 `final_refit_outputs_roc_auc_v2/`에 저장
- Test 셀은 기본적으로 잠겨 있으며 `UNSEAL_TEST=True`와
  `UNSEAL_TEST_ONCE` 확인 문구가 모두 있어야 Test 행과 정답을 로드
- Test는 ROC-AUC를 주 지표로 단 한 번 평가하고, 그 결과로 재튜닝하지 않음

## 협업 경계

- 입력 데이터는 팀 저장소의 `data/raw/train.csv`를 읽기만 합니다.
- 기존 `src/`, `artifacts/`, `models/`, `streamlit_app/` 파일을 수정하지 않습니다.
- 실험 중간 산출물 디렉터리는 이 폴더의 `.gitignore`로 커밋에서 제외됩니다.
- Test는 모델·피처·파라미터 선정 단계에서 계속 봉인합니다.
