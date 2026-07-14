#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from grail_llm.io import load_dataclasses, write_jsonl
from grail_llm.llm import HeuristicBackend, TransformersBackend, annotate_many
from grail_llm.schemas import ContextRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate six-dimensional context evidence.")
    parser.add_argument("--contexts", default="data/processed/contexts.jsonl")
    parser.add_argument("--features", default="data/processed/candidate_features.json")
    parser.add_argument("--output", default="data/processed/evidence.jsonl")
    parser.add_argument("--backend", choices=["heuristic", "transformers"], default="heuristic")
    parser.add_argument("--model", help="Local Hugging Face model name/path for --backend transformers")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    records = load_dataclasses(args.contexts, ContextRecord)
    if args.limit is not None:
        records = records[: args.limit]
    features = json.loads(Path(args.features).read_text(encoding="utf-8"))
    if args.backend == "heuristic":
        backend = HeuristicBackend()
    else:
        if not args.model:
            parser.error("--model is required for --backend transformers")
        backend = TransformersBackend(args.model)

    evidence = annotate_many(records, features, backend)
    write_jsonl(args.output, evidence)
    print(f"Wrote {len(evidence)} records to {args.output}")


if __name__ == "__main__":
    main()
