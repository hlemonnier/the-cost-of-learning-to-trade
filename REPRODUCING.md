# Reproducing the Study

All commands run from the repository root. Core synthetic benchmarks, Bayes-adaptive sweeps, and the default `pytest` suite run offline with no API keys or GPU. The real-market LOB backtests download free, unauthenticated public data from `data.binance.vision` (with official `.CHECKSUM` SHA-256 verification) and Tardis public 1st-of-month L2 archives.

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

### Real-market replay parity

Run this once to download the three public BTCUSDT days and compare Python and C++20 on both feeds. The first run downloads about 330 MiB and uses about 395 MiB in the ignored `data/cache/` directory.

```bash
TCLT_FETCH_PARITY=1 python -m pytest -v -W error tests/test_cpp_parity.py::test_real_cached_days_parity_if_available
```

The test calibrates on Binance L1 for 2023-08-12 and replays Binance L1 for 2023-08-17 and Tardis five-level L2 for 2024-01-01. It checks the source hashes and event counts against [the published study](results/market/summary.json). The same check is available in GitHub Actions by selecting `market_parity` when running **End-to-end reproduction** manually. Enabling it requires both feeds and fails on download or verification errors.

Subsequent offline runs reuse complete `.npz` and `.json` pairs from `data/cache/` or the legacy `/tmp/tclt_market_cache/`. Without both Binance days, the offline test skips. With only the Binance days, it checks L1 alone.

## 2. Bayes-Adaptive Phase Boundary (Offline)

```bash
python -m trade_learning.bayes_adaptive.phase_boundary \
  --workers 4 \
  --out outputs/reproduction/bayes_adaptive
```

Reproduces both `baseline_reconciliation.json` (`17x33x33 GH25`, 30,000 paired Rao-Blackwellized trajectories) and the 20-regime `phase_boundary.csv` (`13x25x25 GH19`) using compact `int8` policy storage.

## 3. Real-Market LOB Microstructure Backtest (Public Binance Vision + Tardis L2)

Without an output option, market and Bayes-adaptive runs write under `outputs/reproduction/`. To replace the curated evidence deliberately, pass `--out-dir results/market` or `--out results/bayes_adaptive`.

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

`verify_theory.py` also recomputes the published switching bounds against reset-model regret, on the standard and refined grids, and writes `reset_model_bounds.json`.

To run a full nine-environment synthetic campaign:

```bash
python -m trade_learning.run --profile full \
  --out outputs/reproduction/full \
  --cache outputs/control_cache/reproduction_full
```

### Uniform-grid reference

The standard full profile uses 321 Chebyshev–Lobatto belief points and 81 requested quadrature points. To check the earlier numerical resolution with the current model, add `--uniform-reference`. It uses a uniform grid and disables early stopping in backward induction. It leaves the seed streams, policies, environments and episode budgets unchanged.

```bash
python -m trade_learning.run --profile smoke --uniform-reference
python -m trade_learning.run --profile full --uniform-reference
```

Smoke uses 21 belief points and 15 quadrature points to check the workflow. The full reference requests 641 belief points and 161 quadrature points, with 1,281 belief points at `(0.65, 0.002)` for the active and no-information tables. This run can require substantially more memory and disk space. The current solver still reduces quadrature for modes without observation updates. Historical results can differ.

Reference runs default to `outputs/reproduction/uniform_reference/<profile>/`. Use separate `--out` directories when overriding the destination. The preset fixes the resolution, so omit `--belief-points` and `--quadrature-points`. Verify `protocol.grid_preset` and each `control_artifacts` specification in `manifest.json`. The grid and stopping rule are part of the cache key.

## 5. Rebuilding the Research Paper PDF (Deterministic, Zero-TeX)

`report/build_pdf.py` compiles [report/paper.typ](report/paper.typ) directly from the verified JSON/CSV metrics and figures in `results/` using Typst's self-contained Python wheel and embedded fonts (under 1 second, byte-for-byte deterministic, no TeX distribution required):

```bash
# Zero-install invocation via uvx
uvx --from typst python report/build_pdf.py --check-determinism

# Or with typst installed in the active environment (pip install typst)
python report/build_pdf.py --check-determinism
```
