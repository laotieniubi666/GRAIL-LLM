from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .schemas import EvidenceRecord, PairJudgment
from .utils import EPS


@dataclass
class AggregatedEvidence:
    candidates: List[str]
    environments: List[str]
    vectors: Dict[Tuple[str, str], np.ndarray]
    confidence: Dict[Tuple[str, str], float]
    corpus_summary: Dict[str, Dict[str, float]]


@dataclass
class TransportResult:
    candidates: List[str]
    potentials: np.ndarray
    stationary: np.ndarray
    transition: np.ndarray
    shared_margins: np.ndarray
    uncertainty: np.ndarray
    ranking: List[str]
    cycle_violation_rate: float
    spectral_norm: float

    def as_rows(self) -> List[dict]:
        index = {name: rank + 1 for rank, name in enumerate(self.ranking)}
        return [
            {
                "candidate": candidate,
                "potential": float(self.potentials[i]),
                "stationary_probability": float(self.stationary[i]),
                "rank_low_to_high": index[candidate],
            }
            for i, candidate in enumerate(self.candidates)
        ]


def _corpus_vector(features: Mapping[str, float]) -> np.ndarray:
    functionalization = float(features.get("functionalization", 0.5))
    fixation = float(features.get("syntactic_fixation", 0.5))
    head_dispersion = float(features.get("head_selection_dispersion", 0.5))
    learner = float(features.get("learner_instability", 0.0))
    dia = float(features.get("diachronic_presence", 0.0))
    count = float(features.get("count", 0.0))
    count_scaled = np.tanh(np.log1p(max(count, 0.0)) / 6.0)
    return np.asarray(
        [
            functionalization,
            fixation,
            head_dispersion,
            learner,
            dia,
            count_scaled,
        ],
        dtype=float,
    )


def aggregate_evidence(
    rows: Sequence[EvidenceRecord],
    tau_q: float = 0.35,
) -> AggregatedEvidence:
    """Reliability-weighted candidate/environment aggregation (Eq. 8).

    Instead of separately learning W_v and W_x before ranking, the public
    implementation concatenates rho*v and (1-rho)*x. The learned ranking
    projection therefore remains inside the pairwise objective while preserving
    the paper's reliability gate.
    """

    candidates = sorted({row.target_norm for row in rows})
    environments = sorted({row.environment for row in rows})
    grouped: Dict[Tuple[str, str], List[EvidenceRecord]] = {}
    for row in rows:
        grouped.setdefault((row.target_norm, row.environment), []).append(row)

    vectors: Dict[Tuple[str, str], np.ndarray] = {}
    confidence: Dict[Tuple[str, str], float] = {}
    corpus_summary: Dict[str, Dict[str, float]] = {}

    for candidate in candidates:
        candidate_rows = [row for row in rows if row.target_norm == candidate]
        feature_keys = sorted({key for row in candidate_rows for key in row.corpus_features})
        corpus_summary[candidate] = {
            key: float(np.mean([row.corpus_features.get(key, 0.0) for row in candidate_rows]))
            for key in feature_keys
        }
        for environment in environments:
            items = grouped.get((candidate, environment), [])
            if not items:
                continue
            context_vectors = []
            context_weights = []
            for item in items:
                q = float(item.metadata.get("provenance_quality", 1.0))
                kappa = float(np.clip(item.confidence, 0, 1))
                rho = (kappa * q) / max(kappa * q + tau_q, EPS)
                llm = np.asarray(item.signed_vector(), dtype=float)
                corpus = _corpus_vector(item.corpus_features)
                context_vectors.append(np.concatenate([rho * llm, (1.0 - rho) * corpus]))
                context_weights.append(max(kappa * q, 0.05))
            weights = np.asarray(context_weights, dtype=float)
            matrix = np.vstack(context_vectors)
            vectors[(candidate, environment)] = np.average(matrix, axis=0, weights=weights)
            confidence[(candidate, environment)] = float(np.average(
                [item.confidence for item in items], weights=weights
            ))

    # Environment-wise mean imputation is used only when a candidate is absent
    # from a sparse environment. Missingness is reflected in low confidence.
    dimension = next(iter(vectors.values())).shape[0]
    for environment in environments:
        available = [value for (candidate, env), value in vectors.items() if env == environment]
        environment_mean = np.mean(available, axis=0) if available else np.zeros(dimension)
        for candidate in candidates:
            key = (candidate, environment)
            if key not in vectors:
                candidate_available = [
                    value for (cand, _), value in vectors.items() if cand == candidate
                ]
                candidate_mean = np.mean(candidate_available, axis=0) if candidate_available else environment_mean
                vectors[key] = 0.5 * candidate_mean + 0.5 * environment_mean
                confidence[key] = 0.05

    return AggregatedEvidence(candidates, environments, vectors, confidence, corpus_summary)


class GRAILTransport:
    """Antisymmetric, environment-robust ordinal evidence transport.

    The model implements the published inference equations directly. Parameter
    fitting uses a transparent finite-dimensional proxy because the paper does
    not publish its original context sampler, pair weights, or optimization
    source. See docs/METHOD_MAPPING.md for the exact correspondence.
    """

    def __init__(
        self,
        temperature: float = 0.35,
        teleportation: float = 0.05,
        spectral_limit: float = 0.92,
        tau_q: float = 0.35,
        lambda_invariance: float = 0.25,
        lambda_cycle: float = 0.2,
        lambda_l2: float = 1e-3,
        robust_epsilon: float = 0.05,
        max_iter: int = 500,
        random_state: int = 13,
    ) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < teleportation < 1:
            raise ValueError("teleportation must be in (0,1)")
        if not 0 < spectral_limit < 1:
            raise ValueError("spectral_limit must be in (0,1)")
        self.temperature = temperature
        self.teleportation = teleportation
        self.spectral_limit = spectral_limit
        self.tau_q = tau_q
        self.lambda_invariance = lambda_invariance
        self.lambda_cycle = lambda_cycle
        self.lambda_l2 = lambda_l2
        self.robust_epsilon = robust_epsilon
        self.max_iter = max_iter
        self.random_state = random_state
        self.params_: np.ndarray | None = None
        self.aggregated_: AggregatedEvidence | None = None
        self.direct_margins_: Dict[Tuple[str, str, str], float] = {}

    @staticmethod
    def _candidate_phi(summary: Mapping[str, float]) -> np.ndarray:
        count = np.tanh(np.log1p(max(float(summary.get("count", 0.0)), 0.0)) / 6.0)
        dia = float(summary.get("diachronic_presence", 0.0))
        return np.asarray([count, dia], dtype=float)

    def _unpack(self, params: np.ndarray, dimension: int) -> Tuple[np.ndarray, np.ndarray, float]:
        w = params[:dimension]
        b = params[dimension : dimension + 2]
        direct_scale = float(params[-1])
        return w, b, direct_scale

    def _environment_margins(
        self,
        params: np.ndarray,
        aggregated: AggregatedEvidence,
    ) -> np.ndarray:
        n = len(aggregated.candidates)
        e_count = len(aggregated.environments)
        dimension = next(iter(aggregated.vectors.values())).shape[0]
        w, b, direct_scale = self._unpack(params, dimension)
        margins = np.zeros((e_count, n, n), dtype=float)
        for e_idx, environment in enumerate(aggregated.environments):
            for i, left in enumerate(aggregated.candidates):
                left_phi = self._candidate_phi(aggregated.corpus_summary.get(left, {}))
                for j in range(i + 1, n):
                    right = aggregated.candidates[j]
                    right_phi = self._candidate_phi(aggregated.corpus_summary.get(right, {}))
                    feature_diff = aggregated.vectors[(left, environment)] - aggregated.vectors[(right, environment)]
                    direct = self.direct_margins_.get((left, right, environment), 0.0)
                    if direct == 0.0:
                        direct = -self.direct_margins_.get((right, left, environment), 0.0)
                    value = float(np.dot(w, feature_diff) + np.dot(b, left_phi - right_phi) + direct_scale * direct)
                    margins[e_idx, i, j] = value
                    margins[e_idx, j, i] = -value
        return margins

    @staticmethod
    def _cycle_loss(shared: np.ndarray) -> float:
        n = shared.shape[0]
        if n < 3:
            return 0.0
        values = []
        for i, j, k in itertools.combinations(range(n), 3):
            values.append((shared[i, j] + shared[j, k] + shared[k, i]) ** 2)
        return float(np.mean(values)) if values else 0.0

    def _simple_shared(self, margins: np.ndarray, aggregated: AggregatedEvidence) -> np.ndarray:
        e_count, n, _ = margins.shape
        shared = np.zeros((n, n), dtype=float)
        for i, left in enumerate(aggregated.candidates):
            for j in range(i + 1, n):
                right = aggregated.candidates[j]
                weights = np.asarray([
                    np.sqrt(
                        aggregated.confidence[(left, env)]
                        * aggregated.confidence[(right, env)]
                    )
                    for env in aggregated.environments
                ])
                weights = weights / max(weights.sum(), EPS)
                value = float(np.dot(weights, margins[:, i, j]))
                shared[i, j] = value
                shared[j, i] = -value
        return shared

    def _objective(
        self,
        params: np.ndarray,
        aggregated: AggregatedEvidence,
        labels: Sequence[PairJudgment],
    ) -> float:
        margins = self._environment_margins(params, aggregated)
        shared = self._simple_shared(margins, aggregated)
        index = {candidate: i for i, candidate in enumerate(aggregated.candidates)}
        losses = []
        for item in labels:
            if item.label == 0 or item.left not in index or item.right not in index:
                continue
            i, j = index[item.left], index[item.right]
            signed = float(item.label) * shared[i, j]
            losses.append(float(item.confidence) * np.logaddexp(0.0, -signed))
        pair_loss = float(np.mean(losses)) if losses else 0.0

        upper = np.triu_indices(shared.shape[0], k=1)
        env_variance = float(np.mean(np.var(margins[:, upper[0], upper[1]], axis=0)))
        cycle = self._cycle_loss(shared)
        regularization = float(np.dot(params, params))
        return (
            pair_loss
            + self.lambda_invariance * env_variance
            + self.lambda_cycle * cycle
            + self.lambda_l2 * regularization
        )

    def fit(
        self,
        evidence: Sequence[EvidenceRecord],
        pair_labels: Sequence[PairJudgment],
        pairwise_evidence: Sequence[PairJudgment] | None = None,
    ) -> "GRAILTransport":
        aggregated = aggregate_evidence(evidence, tau_q=self.tau_q)
        self.aggregated_ = aggregated
        self.direct_margins_ = {}
        for item in pairwise_evidence or []:
            self.direct_margins_[(item.left, item.right, item.environment)] = float(item.direct_margin)

        dimension = next(iter(aggregated.vectors.values())).shape[0]
        rng = np.random.default_rng(self.random_state)
        initial = np.concatenate([
            rng.normal(0.0, 0.05, size=dimension),
            np.zeros(2, dtype=float),
            np.asarray([0.5]),
        ])
        result = minimize(
            self._objective,
            initial,
            args=(aggregated, pair_labels),
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        if not result.success:
            # L-BFGS-B can report line-search warnings near a flat optimum. The
            # returned finite parameters remain usable; fail only on non-finite output.
            if not np.all(np.isfinite(result.x)):
                raise RuntimeError(f"Optimization failed: {result.message}")
        self.params_ = np.asarray(result.x, dtype=float)
        return self

    def _robust_shared(self, margins: np.ndarray, aggregated: AggregatedEvidence) -> np.ndarray:
        _, n, _ = margins.shape
        shared = np.zeros((n, n), dtype=float)
        for i, left in enumerate(aggregated.candidates):
            for j in range(i + 1, n):
                right = aggregated.candidates[j]
                values = margins[:, i, j]
                weights = np.asarray([
                    np.sqrt(
                        aggregated.confidence[(left, env)]
                        * aggregated.confidence[(right, env)]
                    )
                    for env in aggregated.environments
                ], dtype=float)
                weights = weights / max(weights.sum(), EPS)

                def objective(d: float) -> float:
                    residual = d - values
                    return float(np.dot(weights, residual ** 2) + self.robust_epsilon * np.max(np.abs(residual)))

                lo = float(np.min(values) - 2.0)
                hi = float(np.max(values) + 2.0)
                result = minimize_scalar(objective, bounds=(lo, hi), method="bounded")
                value = float(result.x)
                shared[i, j] = value
                shared[j, i] = -value
        return shared

    @staticmethod
    def _uncertainty_matrix(margins: np.ndarray, aggregated: AggregatedEvidence) -> np.ndarray:
        _, n, _ = margins.shape
        uncertainty = np.zeros((n, n), dtype=float)
        variance_scale = float(np.percentile(np.var(margins, axis=0), 90)) + EPS
        for i, left in enumerate(aggregated.candidates):
            for j in range(i + 1, n):
                right = aggregated.candidates[j]
                pair_conf = np.mean([
                    np.sqrt(
                        aggregated.confidence[(left, env)]
                        * aggregated.confidence[(right, env)]
                    )
                    for env in aggregated.environments
                ])
                disagreement = min(float(np.var(margins[:, i, j]) / variance_scale), 1.0)
                value = float(np.clip(0.65 * (1.0 - pair_conf) + 0.35 * disagreement, 0.0, 1.0))
                uncertainty[i, j] = value
                uncertainty[j, i] = value
        return uncertainty

    def _transition(self, shared: np.ndarray, uncertainty: np.ndarray) -> Tuple[np.ndarray, float]:
        n = shared.shape[0]
        kernel = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                # row j -> column i when candidate i is preferred over j
                exponent = np.clip(shared[i, j] / self.temperature, -40.0, 40.0)
                confidence_weight = np.sqrt(np.exp(-uncertainty[i, j]))
                kernel[j, i] = np.exp(exponent) * confidence_weight
        row_sums = kernel.sum(axis=1, keepdims=True)
        row_sums[row_sums <= EPS] = 1.0
        base = kernel / row_sums
        uniform = np.ones((n, n), dtype=float) / n
        transition = (1.0 - self.teleportation) * base + self.teleportation * uniform

        centered = transition - uniform
        spectral_norm = float(np.linalg.svd(centered, compute_uv=False)[0])
        if spectral_norm > self.spectral_limit:
            factor = self.spectral_limit / spectral_norm
            transition = factor * transition + (1.0 - factor) * uniform
            spectral_norm = float(np.linalg.svd(transition - uniform, compute_uv=False)[0])
        return transition, spectral_norm

    @staticmethod
    def _stationary(transition: np.ndarray, max_iter: int = 10000, tol: float = 1e-13) -> np.ndarray:
        n = transition.shape[0]
        r = np.ones(n, dtype=float) / n
        for _ in range(max_iter):
            updated = r @ transition
            if np.linalg.norm(updated - r, ord=1) < tol:
                r = updated
                break
            r = updated
        r = np.clip(r, EPS, None)
        return r / r.sum()

    @staticmethod
    def _cycle_violation_rate(shared: np.ndarray) -> float:
        total = 0
        cycles = 0
        for i, j, k in itertools.combinations(range(shared.shape[0]), 3):
            total += 1
            forward = shared[i, j] > 0 and shared[j, k] > 0 and shared[k, i] > 0
            reverse = shared[i, j] < 0 and shared[j, k] < 0 and shared[k, i] < 0
            cycles += int(forward or reverse)
        return cycles / total if total else 0.0

    def transform(self, evidence: Sequence[EvidenceRecord] | None = None) -> TransportResult:
        if self.params_ is None:
            raise RuntimeError("Call fit() before transform()")
        aggregated = self.aggregated_ if evidence is None else aggregate_evidence(evidence, tau_q=self.tau_q)
        if aggregated is None:
            raise RuntimeError("No aggregated evidence is available")
        margins = self._environment_margins(self.params_, aggregated)
        shared = self._robust_shared(margins, aggregated)
        uncertainty = self._uncertainty_matrix(margins, aggregated)
        transition, spectral_norm = self._transition(shared, uncertainty)
        stationary = self._stationary(transition)
        raw_potential = np.log(stationary + EPS)
        std = float(np.std(raw_potential))
        potentials = (raw_potential - np.mean(raw_potential)) / (std if std > EPS else 1.0)
        order = np.argsort(potentials)
        ranking = [aggregated.candidates[index] for index in order]
        return TransportResult(
            candidates=aggregated.candidates,
            potentials=potentials,
            stationary=stationary,
            transition=transition,
            shared_margins=shared,
            uncertainty=uncertainty,
            ranking=ranking,
            cycle_violation_rate=self._cycle_violation_rate(shared),
            spectral_norm=spectral_norm,
        )

    def fit_transform(
        self,
        evidence: Sequence[EvidenceRecord],
        pair_labels: Sequence[PairJudgment],
        pairwise_evidence: Sequence[PairJudgment] | None = None,
    ) -> TransportResult:
        return self.fit(evidence, pair_labels, pairwise_evidence).transform()
