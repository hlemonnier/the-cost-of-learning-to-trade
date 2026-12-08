# Reproducing the Study

All commands run from the repository root. Core synthetic benchmarks, Bayes-adaptive sweeps, and the entire `pytest` suite run offline with no API keys or GPU. The real-market LOB backtests download free, unauthenticated public data from `data.binance.vision` (with official `.CHECKSUM` SHA-256 verification) and Tardis public 1st-of-month L2 archives.

## Installation

Python 3.12+ is required. Both editable and standard non-editable wheel installations automatically compile the optional zero-dependency ISO C++20 replay extension (`trade_learning.market._fast_replay`, falling back cleanly to the pure-Python reference when no C++20 compiler is present):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
TCLT_REQUIRE_CPP=1 python -m pip install -e ".[dev]"
```

For non-editable wheel installation (matching CI):

```bash
TCLT_REQUIRE_CPP=1 python -m pip install .
```

To force the pure-Python fallback backend explicitly:

```bash
TCLT_DISABLE_CPP=1 python -m pip install --no-build-isolation .
```

For exact pinned dependency versions:

```bash
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation .
```

## 1. Static Analysis, Unit Tests & Cold Smoke Pipeline (Offline)

```bash
ruff check src tests verification report setup.py
python -m pytest -v -W error tests/
python verification/verify_pipeline.py --out outputs/reproduction/pipeline
```

`pytest` executes all seven test modules (`test_doc_hygiene.py`, `test_invariants.py`, `test_core_upgrades.py`, `test_bayes_adaptive.py`, `test_market_microstructure.py`, `test_cpp_parity.py`, `test_market_alpha.py`) with warnings promoted to errors. `verify_pipeline.py` launches two independent cold-cache subprocesses and checks exact equality across all 672 smoke episode records.

## 2. Bayes-Adaptive Phase Boundary (Offline)

```bash
python -m trade_learning.bayes_adaptive.phase_boundary \
  --workers 4 \
  --out outputs/reproduction/bayes_adaptive
```

Reproduces both `baseline_reconciliation.json` (`17x33x33 GH25`, 30,000 paired Rao-Blackwellized trajectories) and the 20-regime `phase_boundary.csv` (`13x25x25 GH19`) using compact `int8` policy storage.

## 3. Real-Market LOB Microstructure Backtest (Public Binance Vision + Tardis L2)

Fast 2-day `SOLUSDT` smoke check (<30s, downloads ~15 MB to gitignored `data/cache`):

```bash
python -m trade_learning.market.backtest \
  --mode smoke \
  --out outputs/reproduction/market_smoke \
  --cache-dir data/cache
```

Full 40-day / 120-asset-day multi-regime walk-forward study (`2023-08-08..2023-09-16` × `BTCUSDT`/`ETHUSDT`/`SOLUSDT`, 32 strict OOS days = 96 OOS asset-days, standalone causal 5s IC, `B0..M4`, 192-cell breakeven frontier, and `fig5`/`fig6`; ~2 min with C++20 on Apple Silicon):

```bash
python -m trade_learning.market.frontier \
  --mode full \
  --out-dir outputs/reproduction/market_frontier \
  --cache-dir data/cache
```

Fast multi-regime smoke check (<30s):

```bash
python -m trade_learning.market.frontier \
  --mode smoke \
  --out-dir outputs/reproduction/frontier_smoke \
  --cache-dir data/cache
```

Baseline 33-day Binance + 6-day Tardis 5-level L2 study (`fig1..fig4`):

```bash
python -m trade_learning.market.backtest \
  --mode full \
  --out outputs/reproduction/market_full \
  --cache-dir data/cache
```

All downloaded raw tick/L2 archives stay inside gitignored `data/cache` and are never committed to Git.

## 4. Standalone Core Synthetic Verifiers & Full Campaign

```bash
python verification/verify_environment.py
python verification/verify_theory.py --output outputs/reproduction/theory
python verification/verify_control.py --quick --output outputs/reproduction/reduced_control.json
python verification/verify_numerical_contract.py --out outputs/reproduction/numerical_contract
```

To run a full nine-environment synthetic campaign:

```bash
python -m trade_learning.run --profile full \
  --out outputs/reproduction/full \
  --cache outputs/control_cache/reproduction_full
```

## 5. Rebuilding the Research Paper PDF (Deterministic, Zero-TeX)

`report/build_pdf.py` compiles [report/paper.typ](report/paper.typ) directly from the verified JSON/CSV metrics and figures in `results/` using Typst's self-contained Python wheel and embedded fonts (under 1 second, byte-for-byte deterministic, no TeX distribution required):

```bash
# Zero-install invocation via uvx
uvx --from typst python report/build_pdf.py --check-determinism

# Or with typst installed in the active environment (pip install typst)
python report/build_pdf.py --check-determinism
```
