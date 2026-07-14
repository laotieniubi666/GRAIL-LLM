#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from grail_llm.experiment import run_reference_experiment, save_experiment
from grail_llm.io import load_dataclasses
from grail_llm.plotting import save_ranking_plot
from grail_llm.schemas import EvidenceRecord, PairJudgment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GRAIL-LLM reference experiment.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--candidates", default="configs/candidates.yaml")
    parser.add_argument("--evidence", default="data/demo/evidence.jsonl")
    parser.add_argument("--pair-labels", default="data/demo/pair_labels.jsonl")
    parser.add_argument("--pairwise-evidence", default="data/demo/pairwise_evidence.jsonl")
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--leave-out")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    candidate_config = yaml.safe_load(Path(args.candidates).read_text(encoding="utf-8"))
    stages = {item["form"]: int(item["stage"]) for item in candidate_config["candidates"]}
    evidence = load_dataclasses(args.evidence, EvidenceRecord)
    labels = load_dataclasses(args.pair_labels, PairJudgment)
    pairwise = load_dataclasses(args.pairwise_evidence, PairJudgment) if Path(args.pairwise_evidence).exists() else []

    payload = run_reference_experiment(
        evidence=evidence,
        labels=labels,
        stages=stages,
        config=config["model"],
        pairwise_evidence=pairwise,
        held_out=args.leave_out,
        seed=int(config.get("seed", 13)),
    )
    save_experiment(args.output, payload)
    result = payload["transport"]
    save_ranking_plot(result.candidates, result.potentials, Path(args.output) / "ranking.png")
    print(payload["metrics"])
    print(f"Wrote outputs to {args.output}")


if __name__ == "__main__":
    main()
