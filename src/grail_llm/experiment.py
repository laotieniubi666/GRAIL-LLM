from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

from .conformal import SplitConformalOrdinal
from .curriculum import curriculum_priority
from .io import dump_json
from .metrics import ordinal_metrics, pairwise_macro_f1, ranking_metrics
from .ordinal import OrdinalDecoder
from .schemas import EvidenceRecord, PairJudgment
from .transport import GRAILTransport, TransportResult


def stage_scores(candidates: Sequence[str], stages: Mapping[str, int]) -> np.ndarray:
    return np.asarray([float(stages[candidate]) for candidate in candidates], dtype=float)


def filter_pairs_for_leave_out(
    pairs: Sequence[PairJudgment], held_out: str | None
) -> List[PairJudgment]:
    if held_out is None:
        return list(pairs)
    return [item for item in pairs if item.left != held_out and item.right != held_out]


def run_reference_experiment(
    evidence: Sequence[EvidenceRecord],
    labels: Sequence[PairJudgment],
    stages: Mapping[str, int],
    config: Mapping[str, float],
    pairwise_evidence: Sequence[PairJudgment] | None = None,
    held_out: str | None = None,
    calibration_fraction: float = 0.25,
    seed: int = 13,
) -> Dict[str, object]:
    model = GRAILTransport(
        temperature=float(config.get("temperature", 0.35)),
        teleportation=float(config.get("teleportation", 0.05)),
        spectral_limit=float(config.get("spectral_limit", 0.92)),
        tau_q=float(config.get("tau_q", 0.35)),
        lambda_invariance=float(config.get("lambda_invariance", 0.25)),
        lambda_cycle=float(config.get("lambda_cycle", 0.2)),
        lambda_l2=float(config.get("lambda_l2", 1e-3)),
        robust_epsilon=float(config.get("robust_epsilon", 0.05)),
        max_iter=int(config.get("max_iter", 500)),
        random_state=seed,
    )
    training_pairs = filter_pairs_for_leave_out(labels, held_out)
    result = model.fit_transform(evidence, training_pairs, pairwise_evidence)

    known = [candidate for candidate in result.candidates if candidate in stages]
    known_indices = [result.candidates.index(candidate) for candidate in known]
    true_stage = stage_scores(known, stages)
    predicted_potential = result.potentials[known_indices]
    ranking = ranking_metrics(true_stage, predicted_potential)
    ranking["pairwise_macro_f1"] = pairwise_macro_f1(true_stage, predicted_potential)

    rng = np.random.default_rng(seed)
    order = np.arange(len(known))
    rng.shuffle(order)
    n_cal = max(1, int(round(calibration_fraction * len(known))))
    calibration_idx = order[:n_cal]
    fit_idx = order[n_cal:]
    if fit_idx.size < 5:
        fit_idx = order

    decoder = OrdinalDecoder(n_stages=max(stages.values()))
    decoder.fit(predicted_potential[fit_idx], true_stage[fit_idx].astype(int))
    probabilities = decoder.predict_proba(predicted_potential)
    ordinal = ordinal_metrics(true_stage.astype(int), probabilities)

    conformal = SplitConformalOrdinal(alpha=float(config.get("conformal_alpha", 0.1)))
    conformal.fit(probabilities[calibration_idx], true_stage[calibration_idx].astype(int))
    stage_sets = conformal.predict(probabilities)
    coverage = conformal.empirical_coverage(stage_sets, true_stage.astype(int))
    mean_set_size = float(np.mean([len(item.stages) for item in stage_sets]))

    candidate_feature_map: Dict[str, float] = {}
    for row in evidence:
        candidate_feature_map.setdefault(row.target_norm, []).append(row.learner_instability)
    instability = np.asarray([
        float(np.mean(candidate_feature_map.get(candidate, [0.0]))) for candidate in known
    ])
    priorities = curriculum_priority(probabilities, instability)

    predictions = []
    for local_index, candidate in enumerate(known):
        stage_prediction = stage_sets[local_index]
        predictions.append(
            {
                "candidate": candidate,
                "true_stage": int(true_stage[local_index]),
                "potential": float(predicted_potential[local_index]),
                "stage_probabilities": probabilities[local_index].tolist(),
                "conformal_set": stage_prediction.stages,
                "abstain": stage_prediction.abstain,
                "entropy": stage_prediction.entropy,
                "learner_instability": float(instability[local_index]),
                "curriculum_priority": priorities[local_index].tolist(),
            }
        )

    return {
        "transport": result,
        "metrics": {
            **ranking,
            **{f"ordinal_{key}": value for key, value in ordinal.items()},
            "conformal_coverage": coverage,
            "conformal_mean_set_size": mean_set_size,
            "cycle_violation_rate": result.cycle_violation_rate,
            "spectral_norm": result.spectral_norm,
        },
        "predictions": predictions,
        "model_parameters": model.params_.tolist() if model.params_ is not None else [],
        "held_out": held_out,
    }


def save_experiment(output_dir: str | Path, payload: Mapping[str, object]) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = payload["transport"]
    if not isinstance(result, TransportResult):
        raise TypeError("payload['transport'] must be a TransportResult")

    dump_json(output / "metrics.json", payload["metrics"])
    dump_json(output / "predictions.json", payload["predictions"])
    dump_json(
        output / "run_metadata.json",
        {
            "held_out": payload.get("held_out"),
            "model_parameters": payload.get("model_parameters", []),
            "candidates": result.candidates,
            "ranking_low_to_high": result.ranking,
        },
    )
    np.save(output / "shared_margins.npy", result.shared_margins)
    np.save(output / "transition.npy", result.transition)
    np.save(output / "uncertainty.npy", result.uncertainty)

    rows = result.as_rows()
    with (output / "ranking.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
