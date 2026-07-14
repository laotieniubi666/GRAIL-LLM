#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from grail_llm.corpus_features import compute_candidate_features
from grail_llm.io import dump_json, write_jsonl
from grail_llm.ud import extract_contexts


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract candidate contexts and corpus diagnostics from UD CoNLL-U files.")
    parser.add_argument("--raw-root", default="data/raw/ud")
    parser.add_argument("--candidates", default="configs/candidates.yaml")
    parser.add_argument("--output", default="data/processed")
    args = parser.parse_args()

    candidate_config = yaml.safe_load(Path(args.candidates).read_text(encoding="utf-8"))
    candidates = [item["form"] for item in candidate_config["candidates"]]
    aliases = candidate_config.get("aliases", {})
    raw_root = Path(args.raw_root)
    specifications = [
        ("UD Chinese-CFL", "learner", raw_root / "chinese_cfl"),
        ("UD Chinese-GSD", "native", raw_root / "chinese_gsd"),
        ("UD Classical Chinese-TueCL", "diachronic", raw_root / "classical_tuecl"),
    ]

    contexts = []
    corpus_stats = {}
    for corpus, environment, directory in specifications:
        paths = sorted(directory.glob("*.conllu"))
        if not paths:
            raise FileNotFoundError(f"No .conllu files found in {directory}. Run scripts/download_ud.py first.")
        rows = extract_contexts(paths, corpus, environment, candidates, aliases=aliases)
        contexts.extend(rows)
        corpus_stats[corpus] = {
            "files": [str(path) for path in paths],
            "sentences_with_hits": len({(row.split, row.sentence_id) for row in rows}),
            "candidate_hits": len(rows),
        }
        print(f"{corpus}: {len(rows)} candidate hits")

    features = compute_candidate_features(contexts)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "contexts.jsonl", contexts)
    dump_json(output / "candidate_features.json", features)
    dump_json(output / "corpus_hit_statistics.json", corpus_stats)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
