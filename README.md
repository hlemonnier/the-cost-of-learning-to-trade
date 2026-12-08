<p align="center">
  <img src="docs/assets/research-banner.svg" alt="The Cost of Learning to Trade — Regime Filtering, Bayes-Adaptive Control, and Real-Market Adverse Selection" width="100%">
</p>

<h1 align="center">The Cost of Learning to Trade</h1>

<p align="center">
  <strong>When is execution feedback worth paying for?</strong><br>
  Information-theoretic bounds, Chebyshev/Bayes-adaptive market-making control, and walk-forward LOB backtesting on Binance Futures &amp; Tardis L2.
</p>

<p align="center">
  <a href="https://github.com/hlemonnier/the-cost-of-learning-to-trade/actions/workflows/reproduce.yml"><img src="https://github.com/hlemonnier/the-cost-of-learning-to-trade/actions/workflows/reproduce.yml/badge.svg" alt="End-to-end reproduction"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2f8c87" alt="MIT license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-355c7d" alt="Python 3.12+"></a>
</p>

<p align="center">
  <a href="report/Cost_of_Learning_to_Trade.pdf">Research Paper (PDF)</a> ·
  <a href="report/RESEARCH_REPORT.md">Unified Research Report</a> ·
  <a href="docs/model_spec.md">Model Specification</a> ·
  <a href="docs/mathematical_appendix.md">Mathematical Appendix</a> ·
  <a href="REPRODUCING.md">Reproduce Everything</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## Thesis

Every passive quote alters inventory and reveals information about adverse selection in the order flow. This project quantifies the exact economic value of execution feedback across three layers:

1. **Theory & Fast Switching-Regime DP (`src/trade_learning/`).** Non-asymptotic switching-regime regret lower bounds via Mrs. Gerber's Lemma (**13.0%–68.3%** tight against exact DP across all nine $(\theta,\kappa)$ cells), a **7.5× faster / 4.0× smaller** Chebyshev-Lobatto + turnpike Bellman solver, Rao-Blackwellized evaluation (**9.4×** variance reduction), and stress-resilient adaptive filtering.
2. **Bayes-Adaptive Phase Boundary (`src/trade_learning/bayes_adaptive/`).** A compact `int8` joint-belief DP solver (**91×–130×** smaller than dense float64 Q-tables) mapping 20 regimes across symmetric and benign-vs-toxic flows—pinpointing exactly when Bayes-adaptive control beats Q-MDP by **30%–40%** of uncertainty cost versus when Q-MDP is within **0.01%–0.4%** of optimal.
3. **Real-Market LOB Microstructure Backtest (`src/trade_learning/market/`).** A strictly causal, SHA-256-verified event-driven replay on **33 Binance Vision USDT-M days** (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, Aug 2023 flash crash) and **6 Tardis 5-level L2 days** (Q1 2024) with explicit quote/cancel latency (`0–250 ms`), back-of-queue vs. touch-priority fill bounds, and exact `1.58e-10 bps/day` waterfall reconciliation.

---

## Headline Verified Results

### 1. Real-Market Walk-Forward OOS Study (Binance Vision L1 + Tardis 5-Level L2)

Equal-weight 3-asset portfolio (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`) across 7 strict chronological OOS days (`2023-08-16..22`, encompassing the Aug 17–18 liquidation crash; Train `Aug 12–14`, Val `Aug 15` selecting shared $\gamma=0.03$ on neutral `B3`), conservative back-of-queue, `50 ms` latency, `0 bps` maker fee:

| Strategy | Binance OOS (bps/day) | HAC SE | Max DD (bps) | Win Rate vs `B3` | Tardis L2 OOS (bps/day) | Maker Fills (Binance) | Pick-offs |
|:--|---:|---:|---:|---:|---:|---:|---:|
| `B0_StaticTouch` | -2,252.20 | 401.01 | 15,765.4 | — | -3,344.53 | 437,532 | 19,489 |
| `B1_AvellanedaStoikov` | -1,033.92 | 281.80 | 7,237.4 | — | -1,379.46 | 199,396 | 11,033 |
| `B2_StaticCarteaJaimungal` | -857.47 | 243.03 | 6,002.3 | — | -1,105.56 | 170,653 | 9,970 |
| `B3_AdaptiveEWMA_CJ` | -363.94 | 96.07 | 2,547.6 | — | -294.10 | 68,449 | 4,822 |
| **`M1_PublicHMM_CJ`** | **-147.83** | **10.24** | **1,034.8** | **7/7 (100%)** | **-35.61** | 25,687 | 1,710 |
| **`M2_ExecFeedbackHMM_CJ`** | **-148.58** | **10.12** | **1,040.1** | **7/7 (100%)** | **-38.68** | 26,031 | 1,751 |

- **Regime-adaptive toxic pull-back (`M1`):** Wins **7/7 OOS days** against `B3` (`+216.11 bps/day`, cutting daily PnL SE **9.4×** and Max DD **59%**), beats `B1` by **`+886.09 bps/day`** ($p=0.023$), and cuts frozen Q1-2024 Tardis L2 bleed **8.3×** vs `B3` and **39×** vs `B1`.
- **Empirical toxicity is asymmetric `[0, theta_toxic]`:** Train HMM adverse selection jumps **14.6×** on BTC (`0.007 -> 0.102 bps`), **9.6×** on ETH (`0.012 -> 0.115 bps`), and **2.8×** on SOL (`0.178 -> 0.501 bps`).
- **Private vs. public feedback (`M2 - M1`):** Transparent CLOB feeds already reveal >95% of toxic regimes (`-0.75 [-3.98, +2.49] bps/day` overall, `p=0.59`), with `+0.010 bps/not` better per-fill edge across all 3 assets and `+3.28 bps/day` on thinner `SOLUSDT`.

<p align="center">
  <img src="results/market/figures/fig2_oos_pnl_waterfall.png" alt="Walk-forward OOS cumulative PnL and waterfall attribution" width="92%">
</p>

<p align="center">
  <img src="results/market/figures/fig4_hmm_regime_dynamics.png" alt="HMM toxic-regime posterior and Aug 17 BTCUSDT flash-crash replay" width="92%">
</p>

### 2. Core Switching-Regime & Stress-Adaptation Benchmarks

| Benchmark (`results/core_benchmarks.json`) | Baseline | Upgraded | Impact |
|:--|:--|:--|:--|
| Bellman solver `(0.65, 0.002, T=300)` | Uniform `B=1281, Q=161` (`30.43s`, `1.22 GB`) | Chebyshev `B=321, Q=81` (`4.08s`, `306 MB`) | **7.5× faster, 4.0× smaller**, error `+0.000905` (< U641) |
| Flow symmetry ablation `(0.65, 0.002)` | Symmetric $\rho\in\{\pm\theta\}$: `+5.864` | Benign–toxic $\rho\in\{0,+\theta\}$: `+0.988` | **5.9× contraction** (`+3.407 -> 0.000` at $\kappa=0.02$) |
| Lightweight exploration vs active DP | Zero-exploration `noinfo` | `belief_ucb` (`c=0.5`) on 0.39s `noinfo` table | Captures **79.3%–92.6%** of active DP's gain |
| Switching-regime lower bound ($\kappa>0$) | Stationary reset bound only | Mrs. Gerber + MI fixed-point bound | **13.0%–68.3%** tight vs exact DP across 9/9 cells |
| `fixed_duration` stress adaptation | Frozen pilot `active`: `7.42` / `14.23` | `uniform_kappa`: `10.37` / `18.18` | **`+2.95` / `+3.95`** (beats `independent` `8.26` / `8.14`) |

### 3. Bayes-Adaptive Phase Boundary (`results/bayes_adaptive/`)

| Regime (`13×25×25 GH19`) | Mode | $(\theta_0,\kappa_0)$ vs $(\theta_1,\kappa_1)$ | $T$ | $V^{\mathrm{BA}} - V^{\mathrm{WQ}}$ | % Uncertainty Cost Recovered | Compact `int8` Ratio |
|:--|:--|:--|---:|---:|---:|---:|
| `baseline_T30` (`17×33×33` recon.) | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 30 | +0.00384 | 8.6% (77% hedge / 23% active) | 90.9× (`8.3 MB` vs `758 MB`) |
| `kappa_theta15_T30` | sym | `(0.15, 0.002)` vs `(0.15, 0.10)` | 30 | +0.00009 | 2.5% (Q-MDP near-exact) | 90.9× |
| **`kappa_theta75_k10_T30`** | sym | `(0.75, 0.002)` vs `(0.75, 0.10)` | 30 | **+0.05857** | **40.1%** | 90.9× |
| **`kappa_theta75_k25_T60`** | sym | `(0.75, 0.002)` vs `(0.75, 0.25)` | 60 | **+0.06379** | **32.7%** | 89.5× |
| **`bt_uncertain_theta_T30`** | b/t | `(0.05, 0.002)` vs `(0.75, 0.002)` | 30 | **+0.03208** | **31.6%** | 90.9× |

Read the complete unified analysis in [report/RESEARCH_REPORT.md](report/RESEARCH_REPORT.md) or the compiled [Research Paper PDF](report/Cost_of_Learning_to_Trade.pdf).

---

## Quickstart & Reproduction

```bash
git clone https://github.com/hlemonnier/the-cost-of-learning-to-trade.git
cd the-cost-of-learning-to-trade
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

# 1. Strict static analysis (0 per-file ignores) and full offline test suite
ruff check src tests verification report
python -m pytest -v -W error tests/

# 2. Cold-cache end-to-end synthetic pipeline check (<5s)
python verification/verify_pipeline.py --out outputs/reproduction/pipeline

# 3. Bayes-adaptive phase boundary (compact int8 DP + Rao-Blackwellized verification)
python -m trade_learning.bayes_adaptive.phase_boundary --out outputs/reproduction/bayes_adaptive

# 4. Real-market LOB smoke backtest (<30s, auto-downloads SHA-256-verified SOLUSDT from Binance Vision)
python -m trade_learning.market.backtest --mode smoke --out outputs/reproduction/market_smoke --cache-dir data/cache
```

See [REPRODUCING.md](REPRODUCING.md) for non-editable wheel installation, pinned lockfile setup, full 33-day Binance + 6-day Tardis L2 runs, and standalone component verifiers.

---

## Repository Structure

| Path | Contents |
|---|---|
| [src/trade_learning/](src/trade_learning/) | Core model, batched simulator, exact/adaptive HMM filter, Chebyshev Bellman DP, exploration policies, switching-regime theory, statistics |
| [src/trade_learning/bayes_adaptive/](src/trade_learning/bayes_adaptive/) | Generalized two-model compact `int8` joint-belief DP solver, Rao-Blackwell evaluator, phase-boundary runner |
| [src/trade_learning/market/](src/trade_learning/market/) | SHA-256 Binance Vision & Tardis L2 loader, causal latency/queue LOB replay, asymmetric toxicity HMM calibration, AS/CJ/EWMA-CJ/HMM strategies, Newey-West HAC metrics & plots |
| [tests/](tests/) | Automated invariants, core upgrades, Bayes-adaptive math, zero-leakage market replay, and strict repo hygiene tests |
| [results/](results/) | Verified benchmark JSON/CSV summaries and publication market microstructure figures |
| [report/](report/) | [Research Paper PDF](report/Cost_of_Learning_to_Trade.pdf), [Unified Quant Research Report](report/RESEARCH_REPORT.md), and deterministic Typst PDF builder ([build_pdf.py](report/build_pdf.py)) |
| [docs/](docs/) | [Model specification](docs/model_spec.md) and [mathematical proofs appendix](docs/mathematical_appendix.md) |
| [verification/](verification/) | Standalone cold-cache pipeline, environment, theory, control, and mechanism verifiers |

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
