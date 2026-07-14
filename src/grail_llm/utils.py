from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

import numpy as np


EPS = 1e-12


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.asarray(x, dtype=float)
    out = np.empty_like(x_arr)
    positive = x_arr >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x_arr[positive]))
    exp_x = np.exp(x_arr[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return float(out) if np.isscalar(x) else out


def softplus(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.asarray(x, dtype=float)
    out = np.log1p(np.exp(-np.abs(x_arr))) + np.maximum(x_arr, 0)
    return float(out) if np.isscalar(x) else out


def normalized_entropy(probabilities: Sequence[float]) -> float:
    p = np.asarray(probabilities, dtype=float)
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum()
    if len(p) <= 1:
        return 0.0
    return float(-(p * np.log(p)).sum() / math.log(len(p)))


def jensen_shannon(p: Sequence[float], q: Sequence[float]) -> float:
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    p_arr = np.clip(p_arr, 0, None)
    q_arr = np.clip(q_arr, 0, None)
    p_arr = p_arr / max(p_arr.sum(), EPS)
    q_arr = q_arr / max(q_arr.sum(), EPS)
    m = 0.5 * (p_arr + q_arr)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / np.clip(b[mask], EPS, None))))

    return 0.5 * kl(p_arr, m) + 0.5 * kl(q_arr, m)


def finite_sample_quantile(scores: Iterable[float], alpha: float) -> float:
    values = np.sort(np.asarray(list(scores), dtype=float))
    if values.size == 0:
        raise ValueError("At least one calibration score is required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    rank = int(math.ceil((values.size + 1) * (1 - alpha)))
    rank = min(max(rank, 1), values.size)
    return float(values[rank - 1])
