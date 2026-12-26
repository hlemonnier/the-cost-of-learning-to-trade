<p align="center">
  <img src="docs/assets/research-banner.svg" alt="The Cost of Learning to Trade — Regime Filtering, Bayes-Adaptive Control, and Real-Market Adverse Selection" width="100%">
</p>

<h1 align="center">The Cost of Learning to Trade</h1>

<p align="center">
  <strong>When is execution feedback worth paying for?</strong><br>
  Theory, controlled simulations and historical order-book replay.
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
  <a href="REPRODUCING.md">Reproduction guide</a> ·
  <a href="post_mortem/paper.md">Four failed backtests</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## What changes when a quote gets filled?

A fill changes a trader’s inventory and can reveal how other traders are behaving. The models below estimate the value of that information. The market replay then asks whether a strategy can use it after costs.

**Queue position changed the sign of the result.** On 32 held-out days, the fill-conditioned strategy averaged +101.95 basis points per day at the front of the simulated queue and −9.63 at the back. The front is an optimistic scenario. A small additional fee would erase its edge.

An earlier simulator let a small trade fill an entire order. Read the [correction and its consequences](post_mortem/paper.md) alongside the [revised results](report/RESEARCH_REPORT.md).

## Quickstart & Reproduction

Use Python 3.12 and a C++20 compiler. The commands below use generated observations and the bundled research outputs. They do not download market data. The optional market parity test needs [three cached days](REPRODUCING.md#real-market-replay-parity).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
TCLT_REQUIRE_CPP=1 python -m pip install -e ".[dev,report]"
ruff check src tests verification report post_mortem setup.py
python -m pytest -q -W error tests/
python verification/verify_pipeline.py --out outputs/reproduction/pipeline
```

The final check compares two independent runs with empty caches. Agreement checks reproducibility. The [mathematical appendix](docs/mathematical_appendix.md) and [market study](results/market/) address separate questions.

## Thesis

Three complementary studies connect theoretical limits, controlled simulations and historical replay.

1. **Theory & Fast Switching-Regime DP (`src/trade_learning/`).** Non-asymptotic switching-regime regret lower bounds via Mrs. Gerber's Lemma (**11.5%–59.7%** of the reset model's DP regret at $\theta \in \{0.35, 0.50, 0.65\}$), a **7.5× faster / 4.0× smaller** Chebyshev-Lobatto + turnpike Bellman solver, Rao-Blackwellized evaluation (**9.4×** variance reduction), and stress-resilient adaptive filtering.
2. **Bayes-Adaptive Phase Boundary (`src/trade_learning/bayes_adaptive/`).** A compact `int8` joint-belief DP solver (**91×–130×** smaller than dense float64 Q-tables) mapping 20 regimes across symmetric and benign-vs-toxic flows—pinpointing exactly when Bayes-adaptive control beats Q-MDP by **30%–40%** of uncertainty cost versus when Q-MDP is within **0.07%** of optimal.
3. **Real-Market LOB Microstructure, C++20 Replay Engine & Breakeven Frontier (`src/trade_learning/market/`).** A zero-dependency ISO **C++20** LOB replay & HMM engine (**`0.0` bit-exact parity** vs. pure Python, **23.9×–69.5×** faster on a real day, Python fallback) driving a causal, SHA-256-verified **40-day / 120-asset-day** Binance USDT-M study (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, Aug–Sep 2023), an untouched **32-day holdout** (Sep 2023–Mar 2024) and a **240-cell breakeven frontier**.

---

## Headline Verified Results

<a name="1-real-market-study-queue-position-decides-and-fill-conditioned-quoting-survives-a-holdout"></a>

### 1. Historical replay and queue position

Train `Aug 8–13` $\to$ validation `Aug 14–15` $\to$ 32 chronological OOS days (`Aug 16–Sep 16`, 96 asset-days) $\to$ **32 holdout days** (every sixth day from `2023-09-17` to `2024-03-21`, run once with everything frozen). All at `50 ms` latency, `$10,000` clips and `0 bps` maker fee, with orders joining the **back** or the **front** of the queue (`results/market/multi_regime_summary.json`):

| Strategy (bps/day) | OOS Back | OOS Front | OOS Front Edge (bps/not) | Holdout Back | Holdout Front | HAC SE | Holdout Front Edge (bps/not) |
|:--|---:|---:|---:|---:|---:|---:|---:|
| `B3_AdaptiveEWMA_CJ` | -367.93 | -323.95 | -0.821 | -467.95 | -452.91 | 47.81 | -0.786 |
| `M1_PublicHMM_CJ` | -211.55 | -188.65 | -0.881 | -91.07 | -84.22 | 14.16 | -0.857 |
| `M2_ExecFeedbackHMM_CJ` | -190.96 | -158.59 | -0.844 | -78.55 | -74.05 | 12.25 | -0.850 |
| `M3_LeadLagHMM_CJ` | -192.69 | -92.71 | -0.281 | -82.02 | -40.15 | 7.66 | -0.254 |
| `M4_AsymSkewLeadLagHMM_CJ` | -141.38 | -23.28 | -0.070 | -59.86 | -6.24 | 3.92 | -0.038 |
| **`M5_FillEdge`** | -3.93 | +166.73 | +0.224 | -9.63 | **+101.95** | 20.49 | **+0.129** |

- **Every strategy lost money from the back of the simulated queue.** Most of the improvement from `B3` to `M4` (`+226.55 bps/day`) comes from trading less (`+235.47`), not from a better edge (`-8.93`).
- **From the front, `M5` earned `+101.95 bps/day` on the holdout** (95% CI `[+60.16, +143.73]`, 28 of 32 days positive). `M3` and `M4` forecast the price move. `M5` predicts whether the *fill* will pay and quotes only then.
- **Limits of that result.** Front-of-queue priority is an upper bound for a live order. The edge is `0.13 bps` per traded dollar, so a larger maker fee removes it. `BTCUSDT` provides almost all of it (`+285.54`, against `+5.91` on `ETHUSDT` and `+14.38` on `SOLUSDT`).
- **Private feedback helps slightly.** `M2 - M1` is `+20.60 bps/day` on the OOS days and `+12.52` on the holdout, mostly because `M2` quotes less.
- **Causal alpha (`multi_regime_alpha_ic.csv`):** the 5s forward-return IC is `+0.2009` on `BTCUSDT`, `+0.1939` on `ETHUSDT` and `+0.1541` on `SOLUSDT`, with `btc_ts <= target_ts` enforced.
- **Frontier (`breakeven_frontier.json`):** `88/240` cells are positive. Without a rebate, only `M5` from the front of the queue is.

These numbers replace earlier ones that were wrong. The previous engine let a tiny trade fill a whole order, which had put `M4` at `+314.61 bps/day` from the front of the queue. See the [revision note](report/RESEARCH_REPORT.md#revision-note-24-december-2026). The 32 holdout days confirm the wrong figure when the old engine replays them. [Unused data do not test the simulator](post_mortem/paper.md) explains why, with three other backtests that did not last.

<p align="center">
  <img src="results/market/figures/fig5_multi_regime_alpha.png" alt="32-day multi-regime OOS cumulative PnL, regime breakdown, and causal 5s IC" width="92%">
</p>

<p align="center">
  <img src="results/market/figures/fig6_breakeven_frontier.png" alt="240-cell breakeven frontier across latency, maker fee, queue priority, and component attribution bridge" width="92%">
</p>

### 2. Core Switching-Regime & Stress-Adaptation Benchmarks

| Benchmark (`results/core_benchmarks.json`) | Baseline | Upgraded | Impact |
|:--|:--|:--|:--|
| Bellman solver `(0.65, 0.002, T=300)` | Uniform `B=1281, Q=161` (30.43s, 1.22 GB) | Chebyshev `B=321, Q=81` (4.08s, 306 MB) | **7.5× faster, 4.0× smaller**, error `+0.000905` (< U641) |
| Flow symmetry ablation `(0.65, 0.002)` | Symmetric $\rho\in\{\pm\theta\}$: `+5.864` | Benign–toxic $\rho\in\{0,+\theta\}$: `+0.988` | **5.9× contraction**, 5.2× in exact values (`+3.407 -> 0.000` at $\kappa=0.02$) |
| Lightweight exploration vs active DP | Zero-exploration `noinfo` | `belief_ucb` (`c=0.5`) on 0.39s `noinfo` table | Captures **79.3%–92.6%** of active DP's gain under symmetric flow at $\kappa=0.002$, but does worse than `noinfo` in 12 of 18 settings (`results/exploration_map.json`) |
| Switching-regime lower bound ($\kappa>0$) | Stationary reset bound only | Mrs. Gerber + MI fixed-point bound | **11.5%–59.7%** of reset-model DP regret at $\theta \in \{0.35, 0.50, 0.65\}$ |
| `fixed_duration` stress adaptation | Frozen pilot `active`: `7.42` / `14.23` | `uniform_kappa`: `10.37` / `18.18` | **`+2.95` / `+3.95`** (beats `independent` `8.26` / `8.14`), at a cost of about `0.3` when the model is right |

### 3. Bayes-Adaptive Phase Boundary (`results/bayes_adaptive/`)

| Regime (`13×25×25 GH19`) | Mode | $(\theta_0,\kappa_0)$ vs $(\theta_1,\kappa_1)$ | $T$ | $V^{\mathrm{BA}} - V^{\mathrm{WQ}}$ | % Uncertainty Cost Recovered | Compact `int8` Ratio |
|:--|:--|:--|---:|---:|---:|---:|
| `baseline_T30` (`17×33×33` recon.) | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 30 | +0.00384 | 8.6% (77% hedge / 23% active) | 90.9× (`8.3 MB` vs `758 MB`) |
| `kappa_theta15_T30` | sym | `(0.15, 0.002)` vs `(0.15, 0.10)` | 30 | +0.00009 | 2.5% (Q-MDP near-exact) | 90.9× |
| **`kappa_theta75_k10_T30`** | sym | `(0.75, 0.002)` vs `(0.75, 0.10)` | 30 | **+0.05857** | **40.1%** | 90.9× |
| **`kappa_theta75_k25_T60`** | sym | `(0.75, 0.002)` vs `(0.75, 0.25)` | 60 | **+0.06379** | **32.7%** | 89.5× |
| **`bt_uncertain_theta_T30`** | b/t | `(0.05, 0.002)` vs `(0.75, 0.002)` | 30 | **+0.03208** | **31.6%** | 90.9× |

An independent simulation confirms the last row (`+0.0321`). It puts the two `kappa_theta75` gains at `+0.0736` and `+0.0464`, so the grid misses their size by about a quarter (`phase_boundary_monte_carlo.json`).

Read the complete unified analysis in [report/RESEARCH_REPORT.md](report/RESEARCH_REPORT.md) or the compiled [Research Paper PDF](report/Cost_of_Learning_to_Trade.pdf).

---

## Rebuild the paper

The PDF builder uses Typst and the curated results. Write to a separate file to keep the original paper available for comparison.

```bash
python report/build_pdf.py --check-determinism --out outputs/reproduction/paper.pdf
```

## Other reproductions

The first command computes the Bayes-adaptive phase boundary offline. The second downloads public market archives to exercise the replay pipeline. A short replay checks the workflow and cannot reproduce the full market results.

```bash
python -m trade_learning.bayes_adaptive.phase_boundary --out outputs/reproduction/bayes_adaptive
python -m trade_learning.market.frontier --mode smoke --out-dir outputs/reproduction/frontier_smoke --cache-dir data/cache
```

See the [reproduction guide](REPRODUCING.md) for the pinned environment, Python fallback, 216 asset-days, 240-cell frontier and Tardis level-two replay. If a parsed file belongs to a different source, symbol, date or time grid, the loader stops. Use a fresh cache directory to preserve the original data for comparison.

## Repository Structure

- [src/trade_learning/](src/trade_learning/) — Core model, batched simulator, exact/adaptive HMM filter, Chebyshev Bellman DP, exploration policies, switching-regime theory, statistics
- [src/trade_learning/bayes_adaptive/](src/trade_learning/bayes_adaptive/) — Generalized two-model compact `int8` joint-belief DP solver, Rao-Blackwell evaluator, phase-boundary runner
- [src/trade_learning/market/](src/trade_learning/market/) — Zero-dep C++20 replay & HMM kernels (`_fast_replay.cpp`, `native.py`), SHA-256 Binance/Tardis loader, causal cross-asset lead-lag & Hawkes alphas (`alpha.py`), fill-conditioned quoting (`fill_edge.py`), `B0..M5` strategies, 40-day, holdout & 240-cell frontier runner (`frontier.py`), Newey-West HAC metrics & plots
- [setup.py](setup.py) — Optional ISO C++20 extension build (`-std=c++20 -O3`, zero external C++ deps, automatic Python fallback)
- [tests/](tests/) — Automated invariants, core upgrades, Bayes-adaptive math, zero-leakage market replay, C++20 bit-exact parity (`test_cpp_parity.py`), hand-computed fills (`test_execution_model.py`), fill-edge model (`test_fill_edge.py`), causal alpha/frontier (`test_market_alpha.py`), and strict repo hygiene tests
- [results/](results/) — Verified benchmark JSON/CSV summaries (including `cpp_benchmark.json`, `multi_regime_summary.json`, `breakeven_frontier.json`) and publication figures `fig1..fig6`
- [report/](report/) — [Research Paper PDF](report/Cost_of_Learning_to_Trade.pdf), [Unified Quant Research Report](report/RESEARCH_REPORT.md), and deterministic Typst PDF builder ([build_pdf.py](report/build_pdf.py))
- [post_mortem/](post_mortem/) — Paper on four published gains that did not last, this repository's `M4` among them: [text](post_mortem/paper.md), [PDF](post_mortem/paper.pdf), eight frozen checks and the scripts behind every result
- [docs/](docs/) — [Model specification](docs/model_spec.md) and [mathematical proofs appendix](docs/mathematical_appendix.md)
- [verification/](verification/) — Standalone cold-cache pipeline, environment, theory, control, and mechanism verifiers

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
