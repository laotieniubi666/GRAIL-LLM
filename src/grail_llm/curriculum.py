from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .utils import EPS, normalized_entropy


def curriculum_priority(
    stage_probabilities: np.ndarray,
    learner_instability: Sequence[float],
    coverage: np.ndarray | None = None,
    uncertainty_penalty: float = 0.15,
) -> np.ndarray:
    """Compute Eq. (26) for all candidates and proficiency levels.

    The output has shape [n_candidates, n_stages + 1], corresponding to HSK-like
    levels q=0..K. Coverage defaults to zero when no prior curriculum coverage
    estimate is available.
    """

    probs = np.asarray(stage_probabilities, dtype=float)
    instability = np.asarray(learner_instability, dtype=float)
    if probs.shape[0] != instability.size:
        raise ValueError("stage_probabilities and learner_instability must align")
    n, k = probs.shape
    if coverage is None:
        coverage = np.zeros((n, k + 1), dtype=float)
    coverage = np.asarray(coverage, dtype=float)
    if coverage.shape != (n, k + 1):
        raise ValueError(f"coverage must have shape {(n, k + 1)}")

    cumulative = np.cumsum(probs, axis=1)
    output = np.zeros((n, k + 1), dtype=float)
    for i in range(n):
        entropy = normalized_entropy(probs[i])
        for q in range(k + 1):
            prerequisite_index = min(q, k - 1)
            prerequisite = cumulative[i, prerequisite_index]
            value = prerequisite * instability[i] * (1.0 - coverage[i, q])
            value -= uncertainty_penalty * entropy
            output[i, q] = max(float(value), 0.0)
    return output
