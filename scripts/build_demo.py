#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from grail_llm.io import write_jsonl
from grail_llm.schemas import EvidenceRecord, PairJudgment


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic synthetic demo inputs.")
    parser.add_argument("--candidates", default="configs/candidates.yaml")
    parser.add_argument("--output", default="data/demo")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.candidates).read_text(encoding="utf-8"))
    candidates = config["candidates"]
    rng = np.random.default_rng(args.seed)
    environments = ["learner", "native", "diachronic"]
    evidence = []

    for candidate in candidates:
        stage = int(candidate["stage"])
        base = (stage - 1) / 4.0
        for env_index, environment in enumerate(environments):
            env_shift = {"learner": -0.03, "native": 0.00, "diachronic": 0.04}[environment]
            for occurrence in range(4):
                noise = rng.normal(0, 0.045, size=6)
                bleaching = np.clip(0.12 + 0.78 * base + env_shift + noise[0], 0, 1)
                retention = np.clip(0.88 - 0.72 * base - env_shift + noise[1], 0, 1)
                decat = np.clip(0.10 + 0.80 * base + noise[2], 0, 1)
                fixation = np.clip(0.18 + 0.70 * base + noise[3], 0, 1)
                productivity = np.clip(0.20 + 0.65 * base + noise[4], 0, 1)
                learner = np.clip(0.25 + 0.40 * (1 - abs(base - 0.55)) + noise[5], 0, 1)
                count = 15 + (6 - stage) * 15 + rng.integers(0, 20)
                evidence.append(
                    EvidenceRecord(
                        record_id=f"demo-{candidate['pinyin']}-{environment}-{occurrence}",
                        target_norm=candidate["form"],
                        environment=environment,
                        semantic_bleaching=float(bleaching),
                        lexical_retention=float(retention),
                        decategorialization=float(decat),
                        syntactic_fixation=float(fixation),
                        constructional_productivity=float(productivity),
                        learner_instability=float(learner),
                        confidence=float(np.clip(0.72 + rng.normal(0, 0.06), 0.45, 0.95)),
                        rationale="Synthetic smoke-test evidence generated from the published seed stage.",
                        evidence_span=candidate["form"],
                        corpus_features={
                            "count": float(count),
                            "functionalization": float(np.clip(0.15 + 0.75 * base + noise[0], 0, 1)),
                            "syntactic_fixation": float(fixation),
                            "head_selection_dispersion": float(np.clip(0.75 - 0.4 * base + noise[1], 0, 1)),
                            "learner_instability": float(learner),
                            "diachronic_presence": float(environment == "diachronic"),
                        },
                        metadata={"demo": True, "provenance_quality": 1.0},
                    )
                )

    labels = []
    pair_evidence = []
    for i, left in enumerate(candidates):
        for right in candidates[i + 1 :]:
            difference = int(np.sign(left["stage"] - right["stage"]))
            labels.append(PairJudgment(left["form"], right["form"], difference))
            for environment in environments:
                direct = np.clip(
                    0.45 * (left["stage"] - right["stage"]) + rng.normal(0, 0.35),
                    -2.0,
                    2.0,
                )
                pair_evidence.append(
                    PairJudgment(
                        left=left["form"],
                        right=right["form"],
                        label=int(np.sign(direct)),
                        environment=environment,
                        confidence=float(np.clip(0.65 + rng.normal(0, 0.08), 0.3, 0.95)),
                        direct_margin=float(direct),
                        source="synthetic_pair_evidence",
                    )
                )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "evidence.jsonl", evidence)
    write_jsonl(output / "pair_labels.jsonl", labels)
    write_jsonl(output / "pairwise_evidence.jsonl", pair_evidence)
    (output / "README.md").write_text(
        "# Demo data\n\nThese records are deterministic synthetic smoke-test inputs. "
        "They are not observations and must not be used as experimental evidence.\n",
        encoding="utf-8",
    )
    print(f"Wrote demo data to {output}")


if __name__ == "__main__":
    main()
