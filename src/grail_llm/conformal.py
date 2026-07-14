from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np

from .utils import finite_sample_quantile, normalized_entropy


@dataclass
class ConformalPrediction:
    stages: List[int]
    abstain: bool
    entropy: float


class SplitConformalOrdinal:
    """Split-conformal stage sets and abstention (Eqs. 21-22)."""

    def __init__(self, alpha: float = 0.1, max_set_size: int = 2, entropy_threshold: float = 0.85) -> None:
        self.alpha = alpha
        self.max_set_size = max_set_size
        self.entropy_threshold = entropy_threshold
        self.quantile_: float | None = None

    def fit(self, probabilities: np.ndarray, labels: Iterable[int]) -> "SplitConformalOrdinal":
        probs = np.asarray(probabilities, dtype=float)
        y = np.asarray(list(labels), dtype=int)
        if probs.ndim != 2 or probs.shape[0] != y.size:
            raise ValueError("probabilities must be [n_samples, n_stages] and match labels")
        scores = 1.0 - probs[np.arange(y.size), y - 1]
        self.quantile_ = finite_sample_quantile(scores, self.alpha)
        return self

    def predict(self, probabilities: np.ndarray) -> List[ConformalPrediction]:
        if self.quantile_ is None:
            raise RuntimeError("Call fit() before predict()")
        probs = np.asarray(probabilities, dtype=float)
        output: List[ConformalPrediction] = []
        for row in probs:
            stages = [index + 1 for index, value in enumerate(row) if 1.0 - value <= self.quantile_]
            if not stages:
                stages = [int(np.argmax(row)) + 1]
            entropy = normalized_entropy(row)
            abstain = len(stages) > self.max_set_size or entropy > self.entropy_threshold
            output.append(ConformalPrediction(stages, abstain, entropy))
        return output

    def empirical_coverage(self, predictions: Sequence[ConformalPrediction], labels: Iterable[int]) -> float:
        y = list(labels)
        if len(predictions) != len(y):
            raise ValueError("predictions and labels must have equal length")
        return float(np.mean([label in pred.stages for pred, label in zip(predictions, y)]))
