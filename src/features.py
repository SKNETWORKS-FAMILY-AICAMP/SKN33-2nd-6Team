"""전처리 파이프라인 및 Feature 라벨 매핑."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.data import CAT_COLS

FEATURE_LABELS_KOR = {
    "CreditScore": "신용점수", "Geography": "국가", "Gender": "성별", "Age": "나이",
    "Tenure": "거래기간(년)", "Balance": "계좌잔액", "NumOfProducts": "이용 상품 수",
    "HasCrCard": "신용카드 보유", "IsActiveMember": "활동 회원 여부", "EstimatedSalary": "추정 연봉",
}


def get_num_cols(X, cat_cols=CAT_COLS):
    return [c for c in X.columns if c not in cat_cols]


def build_preprocessor(num_cols, cat_cols=CAT_COLS):
    return ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])


def clean_feature_label(f):
    """전처리 후 컬럼명(예: 'cat__Geography_Germany')을 한글 라벨로 변환."""
    for prefix in ["num__", "cat__"]:
        if f.startswith(prefix):
            f = f[len(prefix):]
    for eng, kor in FEATURE_LABELS_KOR.items():
        if f.startswith(eng):
            return f.replace(eng, kor, 1)
    return f
