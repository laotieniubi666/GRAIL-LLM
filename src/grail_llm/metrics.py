from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score

from .utils import EPS


def ranking_metrics(true_scores: Sequence[float], predicted_scores: Sequence[float]) -> dict:
    tau = kendalltau(true_scores, predicted_scores, variant="b").statistic
    rho = spearmanr(true_scores, predicted_scores).statistic
    return {"kendall_tau_b": float(tau), "spearman_rho": float(rho)}


def pairwise_macro_f1(true_scores: Sequence[float], predicted_scores: Sequence[float]) -> float:
    true_labels = []
    pred_labels = []
    for i in range(len(true_scores)):
        for j in range(i + 1, len(true_scores)):
            true_labels.append(int(np.sign(true_scores[i] - true_scores[j])))
            pred_labels.append(int(np.sign(predicted_scores[i] - predicted_scores[j])))
    return float(f1_score(true_labels, pred_labels, labels=[-1, 0, 1], average="macro", zero_division=0))


def ordinal_metrics(labels: Iterable[int], probabilities: np.ndarray) -> dict:
    y = np.asarray(list(labels), dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    pred = np.argmax(probs, axis=1) + 1
    accuracy = float(np.mean(pred == y))
    macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(y, pred, weights="quadratic"))
    mae = float(np.mean(np.abs(pred - y)))
    one_hot = np.eye(probs.shape[1])[y - 1]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {"accuracy": accuracy, "macro_f1": macro_f1, "qwk": qwk, "mae": mae, "brier": brier}


def expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    n_bins: int = 10,
) -> float:
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correctness, dtype=float)
    boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        mask = (conf > lower) & (conf <= upper)
        if lower == 0:
            mask |= conf == 0
        if not np.any(mask):
            continue
        ece += np.mean(mask) * abs(float(np.mean(conf[mask]) - np.mean(corr[mask])))
    return float(ece)
