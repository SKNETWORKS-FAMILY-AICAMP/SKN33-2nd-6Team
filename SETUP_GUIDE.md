# 프로젝트 세팅 가이드

`은행 고객 이탈 위험 예측` 프로젝트를 팀원 각자 환경에서 실행하기 위한 안내입니다. 전체 개요는 [`README.md`](./README.md)를 참고하세요.

---

## 1. 환경 구성 (최초 1회)

### 1-1. Python 버전

**Python 3.11 이상을 권장합니다.** `requirements.txt`에 고정된 버전(streamlit 1.59.2, scikit-learn 1.8.0, xgboost 3.2.0, lightgbm 4.6.0 등)이 3.11 기준으로 검증되었습니다. conda를 쓴다면:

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

`models/`는 `.gitignore`에 포함되어 있어(대용량 방지) **`churn_pipeline.joblib`이 저장소에 없습니다.** 아래 둘 중 하나를 선택하세요.

### 방법 A. 직접 학습 (권장 — 재현 가능)

```bash
python -m src.train_ml
```

`data/raw/train.csv`는 이미 저장소에 있으므로 별도 다운로드 없이 바로 실행됩니다. 하이퍼파라미터 튜닝(로지스틱회귀·XGBoost·LightGBM RandomizedSearchCV) + 앙상블 3종 + threshold 탐색 + 확률보정까지 전체 파이프라인이 순차 실행되며, **몇 분 정도** 걸립니다(모델별 학습시간은 `artifacts/model_comparison.csv`의 `학습시간(초)` 열 참고 — 개별 모델은 수 초~1분 이내, 앙상블 포함 전체로는 수 분). 완료되면 `models/churn_pipeline.joblib`이 로컬에 생성됩니다.

`random_state=42`로 고정되어 있어 대부분 동일한 결과가 나오지만, 패키지 버전이 팀원마다 미세하게 다르면 성능 수치가 약간 달라질 수 있습니다.

### 방법 B. 팀원이 생성한 파일 공유받기

팀원 중 한 명이 방법 A로 생성한 `churn_pipeline.joblib`(약 43MB)을 구글드라이브 등으로 공유하면, 나머지 팀원은 학습 없이 다운로드한 파일을 그대로 아래 경로에 넣기만 하면 됩니다.

```
2nd_project_team6/
└── models/
    └── churn_pipeline.joblib   ← 여기에 위치
```

---

## 3. Streamlit 실행

```bash
streamlit run streamlit_app/app.py
```

`streamlit_app/app.py`는 모델을 다시 학습하지 않고 `models/churn_pipeline.joblib`을 불러오기만 합니다. 사이드바에서 6개 페이지(개별진단/현황/모델비교/파라미터비교/임계값보정/세그먼트)를 확인할 수 있습니다.

---

## 4. 자주 발생하는 에러 & 해결법

| 에러 | 원인 | 해결법 |
| --- | --- | --- |
| `FileNotFoundError: models/churn_pipeline.joblib` | 모델을 아직 학습하지 않음 | 위 "2. 모델 학습" 단계(방법 A 또는 B) 먼저 진행 |
| `ModuleNotFoundError: No module named 'src'` | 프로젝트 루트가 아닌 다른 경로에서 실행 | `streamlit run streamlit_app/app.py`는 반드시 저장소 루트에서 실행 |
| `code() takes at most N arguments` (pickle 로드 에러) | 모델을 만든 Python 버전과 지금 실행 중인 Python 버전이 다름(예: 3.11에서 만든 pkl을 3.9에서 로드) | 모델을 학습한 것과 같은 Python 버전(3.11+)으로 실행. 다르면 방법 A로 직접 재학습 |
| `XGBoostError: input stream corrupted` | 모델을 만든 환경과 로컬 xgboost 버전 불일치 | `models/churn_pipeline.joblib` 삭제 후 `python -m src.train_ml` 재실행 |
| `UnicodeEncodeError` (resource_tracker 관련) | Windows 사용자명에 한글 포함 | 위 1-3 참고 |
| `ImportError: matplotlib 필요` (`background_gradient`) | matplotlib 미설치 | `pip install matplotlib` (`requirements.txt`에 이미 포함되어 있으면 재설치) |

---

## 5. 재학습이 필요한 경우

코드나 데이터를 수정한 뒤에는 `python -m src.train_ml`을 다시 실행해 `models/churn_pipeline.joblib`과 `artifacts/*.csv`를 최신 상태로 갱신해야 합니다. `artifacts/*.csv`는 저장소에 커밋되므로, 갱신했다면 함께 커밋·PR에 포함하세요(단, `models/`는 `.gitignore` 대상이라 커밋되지 않습니다).
