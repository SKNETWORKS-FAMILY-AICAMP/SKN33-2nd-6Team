# 프로젝트 설치·실행 가이드

이 문서는 처음 저장소를 받은 팀원이나 다른 팀이 은행 고객 이탈 조기경보 Streamlit 서비스를 실행하고, 필요하면 v2 모델링 과정을 재현할 수 있도록 작성했습니다.

전체 분석 배경과 결과는 [README.md](./README.md), 모델링 단계별 상세 기록은 [notebooks/modeling_v2/README.md](./notebooks/modeling_v2/README.md)를 참고합니다.

## 1. 가장 빠른 실행 순서

필요한 것은 저장소, Python 환경, 최종 v2 모델 파일 하나입니다.

~~~bash
git clone https://github.com/SKNETWORKS-FAMILY-AICAMP/SKN33-2nd-6Team.git
cd SKN33-2nd-6Team
pip install -r requirements.txt
streamlit run streamlit_app/app.py
~~~

단, 실행 전에 팀에서 공유받은 churn_pipeline_v2.joblib을 다음 위치에 넣어야 합니다.

~~~text
SKN33-2nd-6Team/
└── models/
    └── v2/
        └── churn_pipeline_v2.joblib
~~~

models 폴더 자체는 저장소에 포함되지만, 대용량 모델 파일(`*.joblib`)은 커밋을 막기 위해 Git에서 제외되어 있습니다.

## 2. 권장 환경

| 항목 | 권장 |
| --- | --- |
| 운영체제 | Windows 10/11, macOS, Linux |
| Python | 3.11 권장 |
| IDE | PyCharm |
| 메모리 | 앱 실행 8GB 이상, 전체 Optuna 재학습 16GB 이상 권장 |
| 실행 위치 | 반드시 저장소 루트 |

루트 requirements.txt에는 앱 실행과 모델 로드에 필요한 다음 패키지가 고정되어 있습니다.

- streamlit 1.59.2
- pandas 3.0.2
- numpy 2.4.4
- scikit-learn 1.8.0
- xgboost 3.2.0
- lightgbm 4.6.0
- catboost 1.2.10
- shap 0.51.0
- optuna 4.x
- plotly 6.9.0
- joblib 1.5.3
- matplotlib 3.10.8

모델 pickle은 Python과 라이브러리 버전에 민감합니다. 가능하면 위 버전을 그대로 사용합니다.

## 3. 저장소 받기

### 3.1 처음 받는 경우

~~~bash
git clone https://github.com/SKNETWORKS-FAMILY-AICAMP/SKN33-2nd-6Team.git
cd SKN33-2nd-6Team
~~~

### 3.2 이미 클론한 팀원

작업 중인 변경사항이 없는지 먼저 확인합니다.

~~~bash
git status
git switch main
git pull --ff-only origin main
~~~

새 작업은 최신 main에서 기능 브랜치를 만든 뒤 진행합니다.

~~~bash
git switch -c feature/작업이름
~~~

main에 직접 커밋하거나 push하지 않습니다.

## 4. 가상환경과 패키지 설치

아래 세 방법 중 하나만 선택합니다.

### 4.1 Python venv

Windows PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

macOS/Linux:

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

### 4.2 Conda

~~~bash
conda create -n team-project python=3.11 -y
conda activate team-project
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

### 4.3 PyCharm 인터프리터

1. PyCharm에서 저장소 루트 SKN33-2nd-6Team을 엽니다.
2. Settings → Project → Python Interpreter로 이동합니다.
3. Add Interpreter → Local Interpreter를 선택합니다.
4. 새 Virtualenv를 만들거나 위에서 생성한 .venv의 Python을 선택합니다.
5. PyCharm Terminal에서 pip install -r requirements.txt를 실행합니다.
6. Notebook을 실행할 때도 같은 인터프리터를 커널로 선택합니다.

프로젝트 폴더를 새로 열었다면 기존 프로젝트의 인터프리터 설정이 자동으로 따라오지 않을 수 있습니다. 패키지가 없다는 오류가 나면 현재 터미널과 Notebook 커널이 같은 Python을 가리키는지 먼저 확인합니다.

~~~bash
python --version
python -c "import sys; print(sys.executable)"
~~~

## 5. 최종 v2 모델 준비

현재 Streamlit은 v1/v2 토글이 없는 v2 고정 서비스입니다. 기존 RandomForest 모델은 실행에 필요하지 않습니다.

| 항목 | 값 |
| --- | --- |
| 파일명 | churn_pipeline_v2.joblib |
| 위치 | models/v2/churn_pipeline_v2.joblib |
| 크기 | 약 1.9MB |
| 모델 | CatBoost + LightGBM + XGBoost 동일가중 앙상블 |
| 예상 SHA-256 | 0EF9A30193DE747C995DBCDFD7E02E0D5F3F36985F3687BCE630B3F93F3A32A6 |

### 5.1 팀 공유 파일 사용

1. 팀 공유 채널에서 churn_pipeline_v2.joblib을 받습니다.
2. 저장소 루트에 models/v2 폴더를 만듭니다.
3. 파일명을 바꾸지 않고 models/v2/에 넣습니다.

Windows에서 파일 해시를 확인하려면:

~~~powershell
Get-FileHash .\models\v2\churn_pipeline_v2.joblib -Algorithm SHA256
~~~

### 5.2 모델 로드 확인

저장소 루트에서 실행합니다.

~~~bash
python -c "from src.predict_v2 import load_v2_artifact; m=load_v2_artifact(); print(m.feature_names)"
~~~

정상이라면 다음 10개 피처가 출력됩니다.

~~~text
CreditScore, Geography, Gender, Age, Tenure, Balance,
NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
~~~

## 6. Streamlit 실행

### 6.1 기본 실행

~~~bash
streamlit run streamlit_app/app.py
~~~

기본 주소는 보통 http://localhost:8501 입니다.

### 6.2 8503 포트로 실행

~~~bash
streamlit run streamlit_app/app.py --server.port 8503
~~~

### 6.3 종료

실행 중인 터미널에서 Ctrl+C를 누릅니다.

### 6.4 정상 동작 확인

다음 화면이 모두 열리는지 확인합니다.

1. 서비스 안내
2. 세그먼트 전략
3. 고객 이탈 진단
4. 고위험군 관리 대상
5. 모델 설명
6. 성능과 운영 기준
7. 분석 과정

고객 이탈 진단에서는 다음 세 경로를 각각 확인합니다.

- 집단: 조건 선택 → 고객 목록 → 집단 평균 SHAP → 권장 액션
- 개인: 고객 ID 입력 → 고객 정보 → 개인 SHAP → 권장 액션
- 신규: 10개 Feature 직접 입력 → 예측확률 → 개인 SHAP → 권장 액션

## 7. Notebook으로 전체 분석 재현

단순 앱 실행에는 이 단계가 필요하지 않습니다. 모델을 처음부터 다시 학습하거나 발표 과정 전체를 확인할 때만 수행합니다.

### 7.1 Notebook 의존성 설치

~~~bash
pip install -r notebooks/modeling_v2/requirements.txt
~~~

이 파일은 루트 requirements.txt를 포함하고 JupyterLab, ipykernel, tqdm, scipy를 추가합니다.

### 7.2 실행 순서

PyCharm 또는 JupyterLab에서 다음 파일을 순서대로 Run All 합니다.

| 순서 | Notebook | 목적 |
| ---: | --- | --- |
| 1 | 01_data_split_and_baseline_cv.ipynb | Test 봉인, stage partition, 7개 baseline |
| 2 | 02_feature_engineering_cv.ipynb | 파생피처 ablation |
| 3 | 03_variable_selection_cv.ipynb | Elastic Net·tree 변수 선택 |
| 4 | 04_group_cv_feature_selection.ipynb | 통계·규제·안전 피처 검증 |
| 5 | 05_hyperparameter_tuning.ipynb | Optuna ROC-AUC 튜닝 |
| 6 | 06_statistical_ensemble.ipynb | 2×5 repeated CV 앙상블 |
| 7 | 07_probability_calibration.ipynb | raw·Platt·Isotonic 비교 |
| 8 | 08_threshold_topk_roi_age.ipynb | threshold·Top-K·최종 refit |

Notebook은 fold와 trial 진행률을 출력하고 중간 결과를 저장합니다. 같은 데이터 SHA-256과 설정이 확인되면 완료된 결과를 재사용할 수 있습니다.

### 7.3 Test 재사용 금지

Sealed Test는 이미 2026-07-18에 최종 1회 평가됐습니다.

- Test 결과를 보고 모델, 피처, 파라미터, 앙상블 가중치, 보정법을 바꾸지 않습니다.
- 08의 Test 해제 셀을 반복 실행할 필요가 없습니다.
- 새로운 모델 개발이 필요하면 별도 외부 holdout이나 새 데이터를 확보합니다.

### 7.4 재학습 모델을 앱에 연결

08에서 생성한 최종 artifact를 다음처럼 복사합니다. **joblib 파일만 바꾸면 작업이 끝나는 것이 아닙니다.** 비교 지표와 SHAP 자료는 이전 모델의 예측을 바탕으로 만든 파생 결과이므로 함께 갱신해야 합니다.

Windows PowerShell:

~~~powershell
New-Item -ItemType Directory -Force .\models\v2
Copy-Item .\notebooks\modeling_v2\final_refit_outputs_roc_auc_v2\final_refit_ensemble.joblib .\models\v2\churn_pipeline_v2.joblib
~~~

macOS/Linux:

~~~bash
mkdir -p models/v2
cp notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_refit_ensemble.joblib models/v2/churn_pipeline_v2.joblib
~~~

모델이나 Feature가 바뀌면 다음 순서로 연결합니다.

1. 08의 독립 threshold-validation에서 운영 threshold를 다시 계산합니다.
2. 새 최종 모델을 `models/v2/churn_pipeline_v2.joblib`로 복사합니다.
3. `artifacts/v2_comparison`을 새 모델 기준으로 다시 생성합니다.
4. `artifacts/v2_shap`의 background·전역 중요도·manifest를 새 모델 기준으로 다시 생성합니다.
5. README의 성능 수치와 Streamlit 전체 화면을 확인합니다.

#### v2 비교 산출물 다시 만들기

저장소 루트에서 실행합니다.

~~~bash
python scripts/generate_v2_comparison.py
~~~

이 스크립트는 다음 자료를 한 번에 갱신합니다.

- `artifacts/v2_comparison/metrics_comparison.csv`
- `artifacts/v2_comparison/topk_comparison.csv`
- `artifacts/v2_comparison/segment_{age,gender,geography,products}_comparison.csv`
- `artifacts/v2_own/09_threshold_sweep_holdout.csv`
- `artifacts/v2_own/09_adopted_policy.json`

실행 전에 다음 파일이 필요합니다.

| 필요 파일 | 이유 |
| --- | --- |
| `models/churn_pipeline.joblib` | 동일 Test에서 비교할 v1 RandomForest 모델 |
| `notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_refit_ensemble.joblib` | 새 v2 최종 모델 |
| `notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_threshold_candidates.csv` | 독립 holdout에서 선택한 운영 정책 확인 |
| `notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/threshold_indices_RESERVED.csv` | Test를 사용하지 않고 threshold holdout 재현 |

`models/churn_pipeline.joblib`은 **앱 실행에는 필요 없고 v1/v2 비교표를 다시 만들 때만 필요**합니다. 스크립트는 `models/v2/churn_pipeline_v2.joblib`이 아니라 재학습 직후의 `final_refit_ensemble.joblib`을 읽으므로 두 파일이 같은 모델인지 확인해야 합니다.

활동 여부 세그먼트는 Streamlit이 같은 sealed Test 예측에서 실시간 계산하므로 `segment_activity_comparison.csv`는 생성하지 않습니다.

#### SHAP 산출물 다시 만들기

`artifacts/v2_shap`에는 모델을 설명할 기준 고객(background), 전역 중요도와 생성 조건·모델 해시를 기록한 manifest가 들어 있습니다. 모델이나 Feature가 바뀌었는데 기존 파일을 남겨두면 화면의 예측과 설명이 서로 다른 모델을 가리키게 됩니다.

현재 저장소에는 이 폴더를 일괄 재생성하는 독립 CLI가 포함되어 있지 않습니다. 따라서 모델 변경 PR에서는 팀이 사용한 permutation SHAP 생성 코드로 다음 세 파일을 다시 만들고, 재현 가능한 생성 스크립트 또는 Notebook도 함께 반영해야 합니다.

- `ensemble_shap_background.csv`
- `ensemble_shap_global_importance.csv`
- `ensemble_shap_manifest.json`

manifest의 `model_artifact_sha256`이 새 `churn_pipeline_v2.joblib`의 SHA-256과 일치하는지 반드시 확인합니다. 단순 UI 수정처럼 모델이 바뀌지 않은 경우에는 비교 CSV와 SHAP 산출물을 다시 만들 필요가 없습니다.

## 8. 주요 파일 역할

| 파일·폴더 | 역할 | Git |
| --- | --- | --- |
| data/raw/train.csv | 원본 학습 데이터 | 포함 |
| models/v2/churn_pipeline_v2.joblib | Streamlit 최종 모델 | 제외 |
| artifacts/v2_own | baseline·튜닝·앙상블·보정·threshold 요약 | 포함 |
| artifacts/v2_comparison | v1/v2와 세그먼트 비교 | 포함 |
| artifacts/v2_shap | SHAP background·전역 중요도·manifest | 포함 |
| notebooks/modeling_v2/final_refit_outputs_roc_auc_v2 | 최종 정책과 Test 결과 | CSV/JSON 포함, joblib 제외 |
| scripts/generate_v2_comparison.py | 동일 sealed Test의 지표·Top-K·세그먼트 비교 재생성 | 포함 |
| src/predict_v2.py | 모델 로드·예측·metadata | 포함 |
| src/explain_v2.py | 앙상블 permutation SHAP | 포함 |
| streamlit_app | v2 고정 서비스 | 포함 |

## 9. 자주 발생하는 오류

| 오류·증상 | 원인 | 해결 |
| --- | --- | --- |
| FileNotFoundError: models/v2/churn_pipeline_v2.joblib | 최종 모델 파일 없음 | 5장의 경로에 모델 배치 |
| ModuleNotFoundError: catboost/lightgbm/xgboost | 현재 환경에 패키지 미설치 | pip install -r requirements.txt |
| ModuleNotFoundError: probability_calibration | 저장소 구조가 바뀌었거나 일부 파일만 복사 | notebooks/modeling_v2 폴더를 유지하고 저장소 전체를 최신화 |
| ModuleNotFoundError: src | 저장소 루트가 아닌 위치에서 실행 | cd SKN33-2nd-6Team 후 다시 실행 |
| ImportError: cannot import name ... from src.data | 서로 다른 브랜치의 파일이 부분적으로 섞임 | git status 확인 후 최신 main에서 새 기능 브랜치 사용 |
| pickle 또는 code() 관련 로드 오류 | Python/패키지 버전 불일치 | Python 3.11과 requirements 고정 버전 사용 |
| XGBoostError: input stream corrupted | 모델 파일 손상 또는 xgboost 버전 불일치 | 모델을 다시 받고 requirements 재설치 |
| Notebook 셀에 시계만 오래 표시 | 다른 커널, 패키지 설치 중, 무거운 CatBoost/Optuna 단계 | 커널 경로 확인 후 모델별 셀 실행, 콘솔 진행 로그 확인 |
| 포트가 이미 사용 중 | 이전 Streamlit 프로세스 실행 중 | 기존 프로세스를 Ctrl+C로 종료하거나 다른 포트 사용 |
| 화면이 이전 코드처럼 보임 | Streamlit 캐시 또는 다른 worktree 실행 | 실행 터미널의 현재 경로 확인 후 서버 재시작 |
| PowerShell Activate.ps1 실행 차단 | 실행 정책 제한 | conda를 사용하거나 현재 사용자 범위 실행정책을 확인 |

## 10. 브랜치와 PR 작업 순서

팀의 최신 코드 위에서 안전하게 작업하려면:

~~~bash
git status
git switch main
git pull --ff-only origin main
git switch -c feature/작업이름
~~~

작업 완료 후에는 변경 파일과 실행 결과를 확인하고 기능 브랜치에 push한 뒤 Pull Request를 만듭니다.

~~~bash
git status
git diff
git add README.md SETUP_GUIDE.md
git commit -m "docs: update analysis and setup guides"
git push -u origin feature/작업이름
~~~

커밋하지 않는 항목:

- .venv와 IDE 설정
- models 폴더의 joblib
- API Key, .env, 비밀번호
- 재생성 가능한 대용량 중간 예측
- 현재 코드에서 사용하지 않는 실험 산출물

## 11. 실행 전 최종 체크리스트

- [ ] 저장소 루트에서 실행하고 있다.
- [ ] 현재 Python 인터프리터가 의도한 가상환경이다.
- [ ] requirements.txt 설치가 끝났다.
- [ ] data/raw/train.csv가 있다.
- [ ] models/v2/churn_pipeline_v2.joblib이 있다.
- [ ] 모델 SHA-256이 일치한다.
- [ ] Streamlit 7개 화면이 열린다.
- [ ] 집단·개인·신규 진단이 각각 동작한다.
- [ ] README의 threshold와 성능 수치가 앱·산출물과 일치한다.
- [ ] 모델을 변경했다면 `scripts/generate_v2_comparison.py`를 다시 실행했다.
- [ ] 모델을 변경했다면 `artifacts/v2_shap`을 다시 만들고 manifest의 모델 해시를 확인했다.
