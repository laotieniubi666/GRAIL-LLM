# Validation report

Validation date: 2026-07-14

Commands executed from the repository root:

```bash
python -m pip install -e .
python scripts/build_demo.py
python scripts/run_experiment.py
python scripts/validate_install.py
python -m pytest -q
python -m compileall -q src scripts tests
```

Result:

```text
4 passed
```

The deterministic demo completed end to end and produced a row-stochastic
transition matrix, a normalized stationary distribution, an antisymmetric
shared-margin matrix, ordered ordinal thresholds, and conformal prediction
sets. Generated output files were removed from the release archive; users can
recreate them with the commands in `README.md`.
