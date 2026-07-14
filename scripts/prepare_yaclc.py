#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from grail_llm.yaclc import estimate_candidate_error_rates, iter_yaclc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute aggregate candidate correction-touch rates from a lawfully obtained YACLC JSONL file."
    )
    parser.add_argument("input", help="Local YACLC JSONL path; the file is never copied")
    parser.add_argument("--candidates", default="configs/candidates.yaml")
    parser.add_argument("--output", default="data/processed/yaclc_error_rates.json")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.candidates).read_text(encoding="utf-8"))
    candidates = [item["form"] for item in config["candidates"]]
    rates = estimate_candidate_error_rates(iter_yaclc(args.input), candidates)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rates, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote aggregate rates to {output}; no source records were copied.")


if __name__ == "__main__":
    main()
