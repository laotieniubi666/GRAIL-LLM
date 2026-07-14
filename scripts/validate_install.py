#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys


def main() -> None:
    commands = [
        [sys.executable, "scripts/build_demo.py"],
        [sys.executable, "scripts/run_experiment.py"],
        [sys.executable, "-m", "pytest", "-q"],
    ]
    for command in commands:
        print("+", " ".join(command))
        subprocess.run(command, check=True)
    print("Validation completed successfully.")


if __name__ == "__main__":
    main()
