#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml


def run(command: list[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=True)
    return completed.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone the public UD treebanks and record exact revisions.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="data/raw/ud")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    repositories = config["data"]["ud_repositories"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}

    for name, item in repositories.items():
        target = output / name
        if target.exists() and args.force:
            shutil.rmtree(target)
        if not target.exists():
            run(["git", "clone", "--depth", "1", item["url"], str(target)])
        revision = str(item.get("revision", "master"))
        if revision not in {"master", "main", "HEAD"}:
            run(["git", "fetch", "--depth", "1", "origin", revision], cwd=target)
            run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=target)
        commit = run(["git", "rev-parse", "HEAD"], cwd=target)
        manifest[name] = {
            "url": item["url"],
            "requested_revision": revision,
            "resolved_commit": commit,
            "environment": item["environment"],
        }
        print(f"{name}: {commit}")

    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
