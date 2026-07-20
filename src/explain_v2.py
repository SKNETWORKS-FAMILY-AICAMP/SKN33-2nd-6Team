"""Model-agnostic local explanations for the final v2 ensemble.

The service explains the exact positive-class probability returned by the
CatBoost/LightGBM/XGBoost bundle.  Contributions are Monte Carlo permutation
SHAP values on the probability scale, averaged over empirical background rows
and antithetic forward/reverse feature paths.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


ProgressCallback = Callable[[str, dict], None]


@dataclass
class LocalEnsembleExplanation:
    values: np.ndarray
    base_value: float
    prediction: float
    feature_names: tuple[str, ...]
    elapsed_seconds: float

    @property
    def reconstructed_probability(self) -> float:
        return float(self.base_value + self.values.sum())

    @property
    def additivity_error(self) -> float:
        return float(self.prediction - self.reconstructed_probability)

    def as_frame(self, customer: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "feature": self.feature_names,
                "value": [customer.iloc[0][name] for name in self.feature_names],
                "shap_value": self.values,
            }
        )
        frame["abs_shap"] = frame["shap_value"].abs()
        return frame.sort_values("abs_shap", ascending=False).reset_index(drop=True)


class EnsemblePermutationExplainer:
    """Explain the final v2 probability rather than one ensemble member."""

    def __init__(self, bundle, background: pd.DataFrame, batch_size: int = 10_000):
        self.bundle = bundle
        self.feature_names = tuple(bundle.feature_names)
        self.background = self._validate(background, "background")
        self.batch_size = int(batch_size)

    def _validate(self, frame: pd.DataFrame, name: str) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name}은 pandas DataFrame이어야 합니다.")
        missing = sorted(set(self.feature_names).difference(frame.columns))
        if missing:
            raise ValueError(f"{name} 필수 피처 누락: {missing}")
        if frame.empty:
            raise ValueError(f"{name}이 비어 있습니다.")
        return frame.loc[:, self.feature_names].reset_index(drop=True).copy()

    def _predict(self, frame: pd.DataFrame) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    "X does not have valid feature names, but "
                    "LGBMClassifier was fitted with feature names"
                ),
            )
            for start in range(0, len(frame), self.batch_size):
                probability = self.bundle.predict_probability(
                    frame.iloc[start : start + self.batch_size]
                )
                chunks.append(np.asarray(probability, dtype=float).reshape(-1))
        result = np.concatenate(chunks)
        if len(result) != len(frame) or not np.isfinite(result).all():
            raise RuntimeError("v2 확률 출력 검증에 실패했습니다.")
        return result

    def explain(
        self,
        customer: pd.DataFrame,
        n_permutations: int = 5,
        random_state: int = 42,
        callback: ProgressCallback | None = None,
    ) -> LocalEnsembleExplanation:
        if n_permutations < 1:
            raise ValueError("n_permutations는 1 이상이어야 합니다.")
        customer = self._validate(customer, "customer")
        if len(customer) != 1:
            raise ValueError("실시간 개별 설명은 고객 한 명만 입력해야 합니다.")

        started = time.perf_counter()
        n_background = len(self.background)
        n_features = len(self.feature_names)
        background_prediction = self._predict(self.background)
        prediction = float(self._predict(customer)[0])
        base_value = float(background_prediction.mean())
        initial_prediction = background_prediction.copy()
        final_prediction = np.full(n_background, prediction, dtype=float)

        values = np.zeros(n_features, dtype=float)
        rng = np.random.default_rng(random_state)
        total_paths = int(2 * n_permutations)
        completed = 0

        for _ in range(n_permutations):
            forward = rng.permutation(n_features)
            for order in (forward, forward[::-1]):
                current = self.background.copy()
                previous = initial_prediction
                for step, feature_index in enumerate(order):
                    feature = self.feature_names[int(feature_index)]
                    current[feature] = customer.iloc[0][feature]
                    current_prediction = (
                        final_prediction
                        if step == n_features - 1
                        else self._predict(current)
                    )
                    values[int(feature_index)] += float(
                        np.mean(current_prediction - previous)
                    )
                    previous = current_prediction
                completed += 1
                if callback:
                    callback(
                        "path_complete",
                        {"completed": completed, "total": total_paths},
                    )

        values /= total_paths
        result = LocalEnsembleExplanation(
            values=values,
            base_value=base_value,
            prediction=prediction,
            feature_names=self.feature_names,
            elapsed_seconds=float(time.perf_counter() - started),
        )
        if abs(result.additivity_error) > 1e-10:
            raise RuntimeError(
                f"앙상블 SHAP additivity 검증 실패: {result.additivity_error:.3e}"
            )
        return result
