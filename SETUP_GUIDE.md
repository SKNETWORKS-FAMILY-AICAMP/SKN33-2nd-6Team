# 프로젝트 세팅 가이드

`은행 고객 이탈 위험 예측` 프로젝트를 팀원 각자 환경에서 실행하기 위한 안내입니다. 전체 개요는 [`README.md`](./README.md)를 참고하세요.

---

## 1. 환경 구성 (최초 1회)

### 1-1. Python 버전

**Python 3.11 이상을 권장합니다.** `requirements.txt`에 고정된 버전(streamlit 1.59.2, scikit-learn 1.8.0, xgboost 3.2.0, lightgbm 4.6.0, **catboost 1.2.10** 등)이 3.11 기준으로 검증되었습니다. conda를 쓴다면:

```bash
conda create -n team-project python=3.11 -y
conda activate team-project
```

### 1-2. 저장소 클론 및 패키지 설치

```bash
git clone https://github.com/naeuneo/2nd_project_team6.git
cd 2nd_project_team6
pip install -r requirements.txt
```

### 1-3. (한글 Windows 사용자명일 경우 필수) 임시폴더 경로 확인

Windows 사용자명에 **한글이 포함된 경우**(예: `C:\Users\송지섭\...`), 학습 시 병렬처리 과정에서 `UnicodeEncodeError`가 날 수 있습니다. `src/train_ml.py`는 이미 `n_jobs=1`로 병렬처리를 꺼둬서 이 문제를 피해가지만, 혹시 에러가 나면 아래처럼 임시로 우회할 수 있습니다.

```bash
mkdir C:\temp
set TEMP=C:\temp
set TMP=C:\temp
```

---

## 2. 모델 학습 — `models/`는 저장소에 없습니다

`models/`는 `.gitignore`에 포함되어 있어(대용량 방지) **모델 파일이 저장소에 없습니다.** 이 프로젝트는 모델이 두 개입니다 — 앱 홈 화면에서 서로 전환하며 씁니다.

| 모델 | 파일 경로 | 용량 | 상태 |
| --- | --- | --- | --- |
| **v2** (CatBoost+LightGBM+XGBoost 앙상블) | `models/v2/churn_pipeline_v2.joblib` | 약 1.9MB | **최종 채택 모델(기본값)**, 팀 합의 완료 |
| 기존 (랜덤포레스트) | `models/churn_pipeline.joblib` | 약 43MB | 비교용으로 계속 유지 |

### 2-1. v2 모델(기본값) — 디스코드로 공유받기

v2는 팀원이 별도 노트북 파이프라인(`notebooks/modeling_v2/01~08`, Optuna 튜닝 포함)으로 학습한 모델이라, 이 저장소의 `python -m src.train_ml`로는 재현되지 않습니다. **디스코드에 공유된 `churn_pipeline_v2.joblib`을 받아서** 아래 경로에 그대로 넣으세요(폴더가 없으면 새로 생성).

```
2nd_project_team6/
└── models/
    └── v2/
        └── churn_pipeline_v2.joblib   ← 여기에 위치
```

v2를 직접 재현하고 싶다면 `pip install -r notebooks/modeling_v2/requirements.txt`(optuna 등 v2 전용 패키지, 루트 `requirements.txt`에는 없음)로 의존성을 먼저 설치한 뒤 `notebooks/modeling_v2/README.md`와 01~08 노트북을 순서대로 실행하면 되지만, Optuna 튜닝 단계가 포함돼 있어 시간이 꽤 걸립니다. 특별한 이유가 없다면 공유받은 파일을 쓰는 걸 권장합니다.

### 2-2. 기존 모델(랜덤포레스트) — 직접 학습 또는 공유받기

```bash
python -m src.train_ml
```

`data/raw/train.csv`는 이미 저장소에 있으므로 별도 다운로드 없이 바로 실행됩니다. 하이퍼파라미터 튜닝(로지스틱회귀·XGBoost·LightGBM RandomizedSearchCV) + 앙상블 3종 + threshold 탐색 + 확률보정까지 전체 파이프라인이 순차 실행되며, **몇 분 정도** 걸립니다. 완료되면 `models/churn_pipeline.joblib`이 로컬에 생성됩니다. `random_state=42`로 고정되어 있어 대부분 동일한 결과가 나오지만, 패키지 버전이 팀원마다 미세하게 다르면 성능 수치가 약간 달라질 수 있습니다. 직접 학습하기 번거로우면 이것도 팀원에게 공유받아 `models/churn_pipeline.joblib` 경로에 넣으면 됩니다.

---

## 3. Streamlit 실행

```bash
streamlit run streamlit_app/app.py
```

홈 화면 상단의 **"🔀 예측에 사용할 모델"** 토글로 v2/기존을 전환할 수 있고, 이 선택은 개별진단·현황·세그먼트 페이지의 실시간 예측·SHAP·통계에 그대로 반영됩니다(둘 중 하나만 받아도 그 모델로는 바로 실행됨 — 다만 다른 쪽으로 토글하면 해당 파일이 없다는 에러가 남). 사이드바에서 6개 페이지(개별진단/현황/모델비교/파라미터비교/임계값보정/세그먼트)를 확인할 수 있습니다. "모델비교·파라미터비교·임계값보정"(모델 성능 1~3단계)은 v2 자체 검증 과정을 고정으로 보여줍니다.

---

## 4. 자주 발생하는 에러 & 해결법

| 에러 | 원인 | 해결법 |
| --- | --- | --- |
| `FileNotFoundError: models/churn_pipeline.joblib` | 기존 모델을 아직 준비 안 함 | 위 "2-2" 단계(직접 학습 또는 공유받기) 진행 |
| `FileNotFoundError: models/v2/churn_pipeline_v2.joblib` | v2 모델을 아직 준비 안 함 | 위 "2-1" — 디스코드에서 파일 받아 `models/v2/`에 위치 |
| `ModuleNotFoundError: No module named 'probability_calibration'` | v2 모델(`CalibratedEnsembleBundle`)을 언피클할 때 클래스 정의 폴더가 `sys.path`에 없음 | `src/predict_v2.py`가 자동으로 `notebooks/modeling_v2`를 경로에 추가하니, 저장소 구조를 그대로 유지했는지(폴더 이동·삭제 없는지) 확인 |
| `ModuleNotFoundError: No module named 'catboost'` | catboost 미설치 | `pip install -r requirements.txt` 재실행 (앱 실행·`generate_v2_comparison.py`에 필요, 이미 포함되어 있음) |
| `ModuleNotFoundError: No module named 'optuna'` | optuna 미설치 | **루트 `requirements.txt`에는 optuna가 없습니다.** v2 재학습(노트북 05단계)에서만 필요하며, `pip install -r notebooks/modeling_v2/requirements.txt`로 설치하세요(앱 실행에는 불필요) |
| `ModuleNotFoundError: No module named 'src'` | 프로젝트 루트가 아닌 다른 경로에서 실행 | `streamlit run streamlit_app/app.py`는 반드시 저장소 루트에서 실행 |
| `code() takes at most N arguments` (pickle 로드 에러) | 모델을 만든 Python 버전과 지금 실행 중인 Python 버전이 다름(예: 3.11에서 만든 pkl을 3.9에서 로드) | 모델을 학습한 것과 같은 Python 버전(3.11+)으로 실행. 기존 모델이면 2-2로 직접 재학습 |
| `XGBoostError: input stream corrupted` | 모델을 만든 환경과 로컬 xgboost 버전 불일치 | 기존 모델이면 `models/churn_pipeline.joblib` 삭제 후 재학습. v2는 디스코드에서 파일 다시 받기 |
| `UnicodeEncodeError` (resource_tracker 관련) | Windows 사용자명에 한글 포함 | 위 1-3 참고 |
| `ImportError: matplotlib 필요` (`background_gradient`) | matplotlib 미설치 | `pip install matplotlib` (`requirements.txt`에 이미 포함되어 있으면 재설치) |

---

## 5. 재학습이 필요한 경우

**기존 모델**: 코드나 데이터를 수정한 뒤 `python -m src.train_ml`을 다시 실행해 `models/churn_pipeline.joblib`과 `artifacts/*.csv`를 최신 상태로 갱신하세요. `artifacts/*.csv`는 저장소에 커밋되므로 갱신했다면 함께 PR에 포함하세요(`models/`는 `.gitignore` 대상이라 커밋되지 않습니다).

**v2 모델**: 먼저 `pip install -r notebooks/modeling_v2/requirements.txt`로 optuna 등 v2 전용 패키지를 설치한 뒤(루트 `requirements.txt`에는 포함되어 있지 않습니다), `notebooks/modeling_v2/` 안의 01~08 노트북을 순서대로 실행해야 합니다(팀원 개인 파이프라인). 재학습 후 `models/v2/churn_pipeline_v2.joblib`을 다시 팀에 공유하고, `python scripts/generate_v2_comparison.py`도 재실행해 `artifacts/v2_own/`·`artifacts/v2_comparison/`의 비교 수치를 최신화한 뒤 PR에 포함하세요.
