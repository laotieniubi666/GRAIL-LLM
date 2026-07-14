from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

from .schemas import ContextRecord
from .utils import EPS, jensen_shannon

FUNCTIONAL_UPOS = {"ADP", "AUX", "SCONJ", "PART"}


def _normalized_entropy_from_counter(counter: Counter[str]) -> float:
    if not counter:
        return 0.0
    values = np.asarray(list(counter.values()), dtype=float)
    probabilities = values / values.sum()
    if len(probabilities) <= 1:
        return 0.0
    return float(-(probabilities * np.log(np.clip(probabilities, EPS, None))).sum() / math.log(len(probabilities)))


def compute_candidate_features(
    contexts: Sequence[ContextRecord],
    alpha: float = 0.5,
    learner_environment: str = "learner",
    native_environment: str = "native",
    error_rates: Mapping[str, float] | None = None,
    lambda_error: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """Compute corpus diagnostics corresponding to Eqs. (4)-(7).

    Head-selection dispersion is computed over head UPOS categories. Learner
    instability uses the Jensen-Shannon divergence between UPOS/dependency
    function distributions in learner and native environments, plus an optional
    external error rate (for example, estimated from licensed YACLC data).
    """

    by_candidate: Dict[str, List[ContextRecord]] = defaultdict(list)
    by_candidate_env: Dict[tuple[str, str], List[ContextRecord]] = defaultdict(list)
    for row in contexts:
        by_candidate[row.target_norm].append(row)
        by_candidate_env[(row.target_norm, row.environment)].append(row)

    output: Dict[str, Dict[str, float]] = {}
    error_rates = error_rates or {}

    all_function_keys = sorted(
        {f"{row.upos}:{row.deprel}" for row in contexts}
    )
    key_to_index = {key: index for index, key in enumerate(all_function_keys)}

    for candidate, rows in sorted(by_candidate.items()):
        total = len(rows)
        functional = sum(row.upos in FUNCTIONAL_UPOS for row in rows)
        functionalization = (functional + alpha) / (total + 2 * alpha)

        relation_counts = Counter(row.deprel for row in rows)
        syntactic_fixation = 1.0 - _normalized_entropy_from_counter(relation_counts)

        head_counts = Counter(row.head_upos for row in rows)
        head_dispersion = _normalized_entropy_from_counter(head_counts)

        def distribution(environment: str) -> np.ndarray:
            vector = np.zeros(len(all_function_keys), dtype=float)
            for item in by_candidate_env.get((candidate, environment), []):
                vector[key_to_index[f"{item.upos}:{item.deprel}"]] += 1.0
            if vector.sum() == 0:
                vector += 1.0 / max(len(vector), 1)
            return vector

        learner_dist = distribution(learner_environment)
        native_dist = distribution(native_environment)
        instability = jensen_shannon(learner_dist, native_dist)
        instability += lambda_error * float(error_rates.get(candidate, 0.0))
        instability = float(np.clip(instability, 0.0, 1.0))

        output[candidate] = {
            "count": float(total),
            "functionalization": float(functionalization),
            "syntactic_fixation": float(np.clip(syntactic_fixation, 0, 1)),
            "head_selection_dispersion": float(np.clip(head_dispersion, 0, 1)),
            "learner_instability": instability,
            "diachronic_presence": float(any(row.environment == "diachronic" for row in rows)),
        }

    return output


def attach_features_to_evidence(
    evidence_rows: Iterable[dict],
    candidate_features: Mapping[str, Mapping[str, float]],
) -> List[dict]:
    result = []
    for row in evidence_rows:
        item = dict(row)
        item["corpus_features"] = dict(candidate_features.get(item["target_norm"], {}))
        result.append(item)
    return result
