# 학습된 최종 모델 결과서

> 대상 과제: 은행 고객 이탈 예측  
> 기준 브랜치: `feature/v2-shap-next`  
> 기준 커밋: `49122b40d4bb571b90b88bcafde2ee064bc3f719`  
> 목적: 저장된 최종 모델을 새로운 Python 프로세스에서 불러와 신규 고객을 예측할 수 있음을 검증

## 1. 최종 모델 요약

| 항목 | 내용 |
| --- | --- |
| 모델 유형 | CatBoost + LightGBM + XGBoost 확률 앙상블 |
| 결합 방법 | 세 모델의 `Exited=1` 확률을 각각 1/3 가중치로 평균 |
| 저장 객체 | `CalibratedEnsembleBundle` |
| 학습 행 수 | 118,824 — Model selection 105,621 + Calibration 13,203 |
| 최종 학습 완료 시각 | 2026-07-18 02:10:42 KST |
| 최종 피처 | 원본 피처 10개 |
| 확률 보정 | `raw` — Platt·Isotonic을 적용하지 않음 |
| 현재 운영 threshold | 0.2320968952 — FN:FP 비용 3:1 |
| 출력 | 고객별 이탈확률과 운영 기준에 따른 관리 대상 여부 |

최종 모델은 확률을 출력한다. Threshold는 모델 자체가 아니라 확률을 실제 상담 대상으로 전환하는 운영 규칙이며 모델 파일과 별도 정책 파일로 관리한다.

저장 객체 안에는 전처리기, 세 개의 학습 모델, 결측 대체 통계, 피처 이름·순서, 앙상블 가중치 및 보정 방법이 함께 들어 있다. 따라서 Streamlit과 신규 추론에서 학습 당시와 동일한 전처리를 적용할 수 있다.

## 2. 모델 파일 계약

| 항목 | 값 |
| --- | --- |
| 프로젝트 기준 경로 | `models/v2/churn_pipeline_v2.joblib` |
| 파일 크기 | 1,944,025 bytes |
| SHA-256 | `0EF9A30193DE747C995DBCDFD7E02E0D5F3F36985F3687BCE630B3F93F3A32A6` |
| 원천 데이터 SHA-256 | `9FD3220AB9384BC1D145943BDB73649C65CFA50C488E03292AF6C5AF39DA9445` |
| 운영 정책 파일 | `artifacts/v2_own/09_adopted_policy.json` |
| 최종 재학습 명세 | `notebooks/modeling_v2/final_refit_outputs_roc_auc_v2/final_refit_manifest.json` |

`models/`는 `.gitignore`에 포함되어 있으므로 모델 파일은 Git 저장소에 자동으로 올라가지 않는다. 제출 또는 실행 환경에 모델을 별도로 전달하고 위 경로에 배치해야 한다.

`joblib`은 Python pickle 형식을 사용하므로 출처를 신뢰할 수 있는 모델 파일만 로드한다. 로드 전에 SHA-256을 검증한다.

### 2.1 모델 해시 확인

프로젝트 루트에서 다음 명령을 실행한다.

```powershell
Get-FileHash .\models\v2\churn_pipeline_v2.joblib -Algorithm SHA256
```

표시되는 해시가 이 문서의 SHA-256과 정확히 같아야 한다.

## 3. 실행 환경

검증에 사용한 로컬 환경은 Python 3.12.13이다. 저장 모델의 호환성을 위해 프로젝트 `requirements.txt`에 기록된 버전을 그대로 사용하는 것을 권장한다.

| 패키지 | 버전 |
| --- | ---: |
| pandas | 3.0.2 |
| numpy | 2.4.4 |
| scikit-learn | 1.8.0 |
| CatBoost | 1.2.10 |
| LightGBM | 4.6.0 |
| XGBoost | 3.2.0 |
| joblib | 1.5.3 |

프로젝트 설치 및 가상환경 준비는 [`../SETUP_GUIDE.md`](../SETUP_GUIDE.md)를 따른다.

## 4. 입력 피처 명세

신규 고객은 다음 열 이름과 순서를 사용한다. 범위는 학습 데이터에서 관측된 범위이며, 은행 업무의 유효성 규칙을 뜻하지 않는다.

| 순서 | 피처 | 권장 자료형 | 학습 데이터 값 또는 범위 | 의미 |
| ---: | --- | --- | --- | --- |
| 1 | `CreditScore` | 정수 | 350~850 | 신용점수 |
| 2 | `Geography` | 문자열 | France, Germany, Spain | 지역 |
| 3 | `Gender` | 문자열 | Female, Male | 성별 |
| 4 | `Age` | 수치 | 18~92 | 연령 |
| 5 | `Tenure` | 정수 | 0~10 | 거래기간 |
| 6 | `Balance` | 실수 | 0~250,898.09 | 계좌잔액 |
| 7 | `NumOfProducts` | 정수 | 1~4 | 이용 상품 수 |
| 8 | `HasCrCard` | 0 또는 1 | 0, 1 | 신용카드 보유 여부 |
| 9 | `IsActiveMember` | 0 또는 1 | 0, 1 | 활성회원 여부 |
| 10 | `EstimatedSalary` | 실수 | 11.58~199,992.48 | 추정연봉 |

`id`, `CustomerId`, `Surname`, `Exited`는 추론 입력에 넣지 않는다. 모든 피처를 전달하고 범주형 값의 철자를 유지한다. 범위 밖 수치나 학습에서 보지 못한 범주도 기술적으로 처리될 수 있지만 예측 신뢰도는 보장하지 않는다.

## 5. 새 프로세스에서 모델 로드와 신규 고객 예측

### 5.1 검증 코드

아래 코드를 새 Python 파일 또는 새 Python 프로세스에서 프로젝트 루트를 작업 디렉터리로 두고 실행한다.

```python
from pathlib import Path
import hashlib

import pandas as pd

from src.predict_v2 import load_v2_artifact, load_v2_metadata


MODEL_PATH = Path("models/v2/churn_pipeline_v2.joblib")
EXPECTED_SHA256 = (
    "0ef9a30193de747c995dbcdfd7e02e0d5f3f36985f3687bce630b3f93f3a32a6"
)

# 1. 신뢰된 최종 모델인지 확인한다.
actual_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
if actual_sha256 != EXPECTED_SHA256:
    raise RuntimeError(f"모델 SHA-256 불일치: {actual_sha256}")

# 2. 전처리기와 세 모델이 들어 있는 최종 번들을 로드한다.
model = load_v2_artifact(MODEL_PATH)
metadata = load_v2_metadata()

# 3. 신규 고객 한 명을 같은 피처 이름으로 구성한다.
new_customer = pd.DataFrame(
    [
        {
            "CreditScore": 650,
            "Geography": "Germany",
            "Gender": "Female",
            "Age": 50,
            "Tenure": 5,
            "Balance": 120000.0,
            "NumOfProducts": 1,
            "HasCrCard": 1,
            "IsActiveMember": 0,
            "EstimatedSalary": 80000.0,
        }
    ]
)

# 4. Exited=1 확률을 계산하고 현재 운영 threshold를 적용한다.
churn_probability = float(model.predict_probability(new_customer)[0])
threshold = float(metadata["best_threshold"])
management_target = churn_probability >= threshold

print(f"이탈확률: {churn_probability:.4%}")
print(f"운영 threshold: {threshold:.4%}")
print(f"관리 대상 여부: {management_target}")
```

임의의 `joblib.load()`를 직접 사용하기보다 `src.predict_v2.load_v2_artifact()`를 사용한다. 저장 객체의 클래스가 `notebooks/modeling_v2/probability_calibration.py`에 있어 이 함수가 필요한 모듈 경로를 준비해준다.

### 5.2 실제 실행 결과

위 고객을 별도 Python 프로세스에서 실행한 결과는 다음과 같다.

```text
이탈확률: 92.3494%
운영 threshold: 23.2097%
관리 대상 여부: True
```

이 결과는 입력 예시가 현재 운영 threshold보다 높은 위험도로 평가되어 우선 관리 대상으로 분류됐다는 뜻이다. 실제 이탈이 확정됐거나 특정 피처가 이탈의 원인이라는 뜻은 아니다.

현 구현에서 LightGBM이 변환된 배열의 피처 이름에 관한 경고를 표시할 수 있다. 이는 추론 실패가 아니며 위 검증에서 확률과 분류 결과가 정상 반환됐다.

## 6. 최종 모델 상세 사양

### 6.1 CatBoost

| 파라미터 | 값 |
| --- | ---: |
| iterations | 395 |
| learning_rate | 0.081823801 |
| depth | 5 |
| l2_leaf_reg | 14.823223 |
| random_strength | 0.007751 |
| bagging_temperature | 3.162789 |
| border_count | 254 |

### 6.2 LightGBM

| 파라미터 | 값 |
| --- | ---: |
| n_estimators | 624 |
| learning_rate | 0.024020727 |
| num_leaves | 15 |
| max_depth | 9 |
| min_child_samples | 98 |
| min_split_gain | 0.477826 |
| subsample | 0.724421 |
| colsample_bytree | 0.650181 |
| reg_alpha | 0.000031544 |
| reg_lambda | 0.001145526 |

### 6.3 XGBoost

| 파라미터 | 값 |
| --- | ---: |
| n_estimators | 349 |
| learning_rate | 0.046114806 |
| max_depth | 4 |
| min_child_weight | 4.116140 |
| gamma | 0.107425 |
| subsample | 0.650409 |
| colsample_bytree | 0.996596 |
| reg_alpha | 0.000348681 |
| reg_lambda | 24.588970 |
| max_bin | 512 |

## 7. 최종 성능

Sealed Test 33,007행에서 측정한 threshold 비종속 성능은 다음과 같다.

| 지표 | 결과 |
| --- | ---: |
| ROC-AUC | **0.890498** |
| PR-AUC | **0.731492** |
| Brier score | **0.097719** |
| Log loss | **0.318452** |

현재 앱 threshold 0.2320968952를 적용한 참고 분류 성능은 Accuracy 0.827006, Precision 0.566716, Recall 0.774771, F1 0.654609이다.

최초 Sealed Test 평가 계약은 Recall 80% 이상 정책의 threshold 0.2078145838이었다. 당시 Test 결과는 Accuracy 0.814221, Precision 0.541440, Recall 0.796964, F1 0.644810이다. 현재 앱 정책과 최초 봉인 정책은 목적이 다르므로 구분해서 기록한다.

## 8. 결과 해석과 유지 활동 연결

- 확률은 `Exited=1` 위험도다. 예를 들어 0.70은 모델이 해당 고객을 높은 이탈 위험으로 평가했다는 뜻이다.
- Threshold 이상은 상담 우선순위에 포함한다는 운영 판단이며 실제 이탈 확정 판정이 아니다.
- 상담 인력이 제한된 경우 threshold 대신 확률 상위 K%를 관리 대상으로 선택할 수 있다.
- 개인별 permutation SHAP은 최종 앙상블 확률에 각 피처가 어느 방향으로 기여했는지 설명하는 참고 정보다.
- SHAP 상위 요인을 확인 질문과 유지 활동의 근거로 사용할 수 있지만, 피처를 임의로 바꾸면 이탈을 막을 수 있다는 인과효과를 의미하지 않는다.

## 9. 운영 및 재현 주의사항

1. 모델 파일, 피처 이름·순서, 전처리, 패키지 버전 및 운영 정책 파일을 함께 관리한다.
2. Streamlit은 모델을 다시 학습하지 않고 저장 모델을 `src.predict_v2`를 통해 호출해야 한다.
3. 입력값을 변경하면 저장 모델이 새로운 확률을 실제 계산해야 하며, 고정 JSON이나 임의 확률로 대체하지 않는다.
4. 모델·피처·가중치·보정법이 바뀌면 확률 분포가 달라지므로 기존 threshold를 그대로 재사용하지 않고 독립 Validation에서 다시 검증한다.
5. 현재 Test는 이미 최종 1회 평가에 사용됐다. 이 Test의 결과나 오류 사례로 모델을 추가 튜닝하지 않는다.
6. 정적 합성 데이터에서 측정한 결과이므로 실제 은행의 시간 변화와 외부 고객 집단에 적용하기 전에 새 데이터로 성능과 보정을 점검한다.
7. 모델 확률과 SHAP은 상담 지원 정보이며 자동 거절, 차별적 처우 또는 인과 판단에 사용하지 않는다.

## 10. 검증 체크리스트

- [x] 모델 파일 경로 확인
- [x] SHA-256 확인
- [x] 새 Python 프로세스에서 모델 재로딩
- [x] 신규 고객 1건의 이탈확률 출력
- [x] 운영 threshold 적용 및 관리 대상 여부 출력
- [x] 입력 피처 10개와 순서 기록
- [x] Test 확률 지표와 현재 운영 정책 기록
- [x] 모델 파일이 Git에 포함되지 않는 점 기록

모델 선정 과정과 전체 학습 결과는 [`training_report.md`](training_report.md)에 기록한다.
