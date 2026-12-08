# Reproducing the Study

All commands run from the repository root. The synthetic benchmark and verification suite require no API keys or GPU.

## Installation

Python 3.12+ is required. For development and verification:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

To install exact pinned dependency versions:

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

## Fast Verification Suite

```bash
ruff check src tests verification report
python -m pytest -q tests/
python verification/verify_pipeline.py --out outputs/reproduction/pipeline
```

`verify_pipeline.py` launches two fresh subprocesses with separate temporary control caches and asserts exact equality across all 672 smoke episode records, accounting reconciliation, action admissibility, terminal liquidation, policy/stress coverage, and posterior resets.

A single smoke run can be executed directly via:

```bash
python -m trade_learning.run --profile smoke --out outputs/reproduction/smoke
```

## Standalone Component Verifiers

```bash
python verification/verify_environment.py
python verification/verify_theory.py --output outputs/reproduction/theory
python verification/verify_control.py --quick --output outputs/reproduction/reduced_control.json
python verification/verify_numerical_contract.py --out outputs/reproduction/numerical_contract
```

## Full Synthetic Simulation Campaign

```bash
python -m trade_learning.run --profile full \
  --out outputs/reproduction/full \
  --cache outputs/control_cache/reproduction_full
```

Always write to a fresh `--out` and `--cache` path under gitignored `outputs/reproduction/` and `outputs/control_cache/`. The full nine-environment campaign evaluates 90 independent pilots, seven policies, and three variants (189,000 policy episodes). For uniform 641/1,281 belief-grid solves, budget 16 GiB RAM and 30 GiB temporary disk for cached control tables.

## Building LaTeX PDFs

With [Tectonic](https://tectonic-typesetting.github.io/) installed, compile from `report/` into a gitignored reproduction directory:

```bash
cd report
tectonic --untrusted --outdir ../outputs/reproduction/pdf Market_Making_Study.tex
tectonic --untrusted --outdir ../outputs/reproduction/pdf Market_Making_Appendix.tex
```
