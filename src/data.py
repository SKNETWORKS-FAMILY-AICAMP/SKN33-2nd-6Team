"""데이터 로드 및 Train/Validation/Test 분할."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.paths import RAW_DATA_PATH

DROP_COLS = ["id", "CustomerId", "Surname"]
TARGET_COL = "Exited"
CAT_COLS = ["Geography", "Gender"]


def load_raw_data(path=RAW_DATA_PATH):
    return pd.read_csv(path)


def get_feature_target(df, drop_cols=DROP_COLS, target_col=TARGET_COL):
    df = df.drop(columns=drop_cols)
    y = df[target_col]
    X = df.drop(columns=[target_col])
    return X, y


def split_data(X, y, test_size=0.2, val_size=0.25, random_state=42):
    """Train(60%) / Validation(20%) / Test(20%) 3-way 분할."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
