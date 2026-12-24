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

1. **Theory & Fast Switching-Regime DP (`src/trade_learning/`).** Non-asymptotic switching-regime regret lower bounds via Mrs. Gerber's Lemma (**11.5%–59.7%** of the reset model's DP regret at $\theta \in \{0.35, 0.50, 0.65\}$), a **7.5× faster / 4.0× smaller** Chebyshev-Lobatto + turnpike Bellman solver, Rao-Blackwellized evaluation (**9.4×** variance reduction), and stress-resilient adaptive filtering.
2. **Bayes-Adaptive Phase Boundary (`src/trade_learning/bayes_adaptive/`).** A compact `int8` joint-belief DP solver (**91×–130×** smaller than dense float64 Q-tables) mapping 20 regimes across symmetric and benign-vs-toxic flows—pinpointing exactly when Bayes-adaptive control beats Q-MDP by **30%–40%** of uncertainty cost versus when Q-MDP is within **0.01%–0.4%** of optimal.
3. **Real-Market LOB Microstructure, C++20 Replay Engine & Breakeven Frontier (`src/trade_learning/market/`).** A zero-dependency ISO **C++20** LOB replay & HMM engine (**`0.0` bit-exact parity** vs. pure Python, **48.6×–100.6×** L1 and **60.7×–123.2×** L2 speedup, **206M+ events/s**, graceful Python fallback) driving a strictly causal, SHA-256-verified **40-day / 120-asset-day** Binance USDT-M study (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, Aug–Sep 2023) + **6 Tardis 5-level L2 days** (Q1 2024) and a **192-cell breakeven frontier** (`max_recon_err <= 1.70e-10 bps/day`).

---

## Headline Verified Results

### 1. Real-Market 32-Day Multi-Regime Study, Causal Alpha & 192-Cell Breakeven Frontier

Contiguous 40-day / 120-asset-day Binance Vision USDT-M dataset (`2023-08-08..2023-09-16`, 120/120 SHA-256 verified): Train `Aug 8–13` (6d) $\to$ Val `Aug 14–15` (2d, freezing $\gamma=0.03$, `dir_pull_alpha_z=0.75`) $\to$ **32 strict chronological OOS days (`Aug 16–Sep 16`, 96 OOS asset-days / 8.29M 1s steps)** across Crash (4d), Trend/Squeeze (9d), and Calm (19d) regimes, at `50 ms` latency and `0 bps` maker fee (`results/market/multi_regime_summary.json`):

| Strategy (32 OOS Days, 50 ms, 0 bps) | Cons. Mean (bps/d) | HAC SE | Cons. Max DD | Cons. Edge (bp/not) | Opt. Bound (bps/d) | Opt. Edge (bp/not) | Opt. 5s Mk |
|:--|---:|---:|---:|---:|---:|---:|---:|
| `B3_AdaptiveEWMA_CJ` | -342.39 | 33.06 | 10,956.4 | -1.006 | -214.42 | -0.348 | -0.943 |
| `M1_PublicHMM_CJ` | -194.78 | 7.49 | 6,232.8 | -1.065 | -128.02 | -0.364 | -0.840 |
| `M2_ExecFeedbackHMM_CJ` | -196.75 | 7.46 | 6,296.1 | -1.061 | -123.62 | -0.354 | -0.825 |
| `M3_LeadLagHMM_CJ` | -174.35 | 7.39 | 5,579.4 | -1.029 | **+192.06** | **+0.245** | -0.133 |
| **`M4_AsymSkewLeadLagHMM_CJ`** | **-127.96** | **5.08** | **4,094.7** | -1.072 | **+314.61** | **+0.350** | **+0.015** |

- **Strictly causal pre-execution alpha (`multi_regime_alpha_ic.csv`):** 32-day OOS 5s forward-return IC reaches **`+0.2009`** on `BTCUSDT` ($t=+20.25$), **`+0.1939`** on `ETHUSDT` (pure `BTC -> ETH` lead-lag `+0.1368`, $t=+24.57$), and **`+0.1541`** on `SOLUSDT` ($t=+16.60$), strictly enforcing `btc_ts <= target_ts`.
- **Statistically decisive conservative progression:** `M1 - B3 = +147.61 bps/d` ($t=+4.73, p=4.6\times 10^{-5}$), `M3 - M1 = +20.42` ($t=+8.50$), `M4 - M3 = +46.39` ($t=+13.73$), and **`M4 - B3 = +214.43 bps/d`** ($t=+6.40, p=3.9\times 10^{-7}$, **32/32 = 100% daily win rate**, cutting Max DD **63%** and HAC SE **6.5×**). On the 7-day Aug 2023 crash study + frozen Q1 2024 **Tardis 5-level L2** validation (`summary.json`), `M1` cuts Tardis L2 bleed **8.3×** vs `B3` (`-35.61` vs `-294.10 bps/d`) and **39×** vs `B1` (`-1,379.46 bps/d`), while empirical Train HMM toxicity jumps **14.9×** (BTC), **9.5×** (ETH), and **2.8×** (SOL).
- **192-cell breakeven frontier & honest fill-bound bracketing (`breakeven_frontier.json`, 60/192 positive cells):** Live exchange queue priority sits between our two brackets. Worst-case back-of-queue (`conservative`) imposes an exact **`~1.41 bps/not`** queue adverse-selection tax (`M4` narrows to `-0.037 bps/not` / `-4.32 bps/d`, `43.8%` positive days at `0 ms, -1.0 bps`). Under the idealized front-of-queue (`optimistic`) upper bound, `M3` and `M4` cross cleanly positive across all latencies `0–100 ms` even at `0.0 bps` zero rebate (`M4 @ 5ms 0bp`: **`+0.364 bps/not` / `+328.95 bps/d`**; at `-0.5 bps` VIP rebate: **`+0.864 bps/not` / `+781.01 bps/d`**; positive across all three regimes: Crash `+233.7`, Trend/Squeeze `+291.3`, Calm `+342.7 bps/d`), while `B3` and `M1` stay negative.
- **Native C++20 replay throughput (`cpp_benchmark.json`):** Zero-external-dependency ISO C++20 extension (`_fast_replay.cpp`) achieves **`0.0` bit-exact parity** vs. pure Python at **48.6× / 100.6×** (Binance L1, 3.50M events) and **60.7× / 123.2×** (Tardis 5-level L2, 1.74M events), up to **210.3M events/s** on `M1` (`124.5s` for the entire 120-asset-day walk-forward + 192-cell frontier).

<p align="center">
  <img src="results/market/figures/fig5_multi_regime_alpha.png" alt="32-day multi-regime OOS cumulative PnL, regime breakdown, and causal 5s IC" width="92%">
</p>

<p align="center">
  <img src="results/market/figures/fig6_breakeven_frontier.png" alt="192-cell breakeven frontier across latency, maker fee, queue priority, and component attribution bridge" width="92%">
</p>

### 2. Core Switching-Regime & Stress-Adaptation Benchmarks

| Benchmark (`results/core_benchmarks.json`) | Baseline | Upgraded | Impact |
|:--|:--|:--|:--|
| Bellman solver `(0.65, 0.002, T=300)` | Uniform `B=1281, Q=161` (`30.43s`, `1.22 GB`) | Chebyshev `B=321, Q=81` (`4.08s`, `306 MB`) | **7.5× faster, 4.0× smaller**, error `+0.000905` (< U641) |
| Flow symmetry ablation `(0.65, 0.002)` | Symmetric $\rho\in\{\pm\theta\}$: `+5.864` | Benign–toxic $\rho\in\{0,+\theta\}$: `+0.988` | **5.9× contraction** (`+3.407 -> 0.000` at $\kappa=0.02$) |
| Lightweight exploration vs active DP | Zero-exploration `noinfo` | `belief_ucb` (`c=0.5`) on 0.39s `noinfo` table | Captures **79.3%–92.6%** of active DP's gain |
| Switching-regime lower bound ($\kappa>0$) | Stationary reset bound only | Mrs. Gerber + MI fixed-point bound | **11.5%–59.7%** of reset-model DP regret at $\theta \in \{0.35, 0.50, 0.65\}$ |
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

# 1. Strict static analysis (0 per-file ignores) and full offline test suite (incl. C++20 parity & alpha causality)
ruff check src tests verification report setup.py
python -m pytest -v -W error tests/

# 2. Cold-cache end-to-end synthetic pipeline check (<5s)
python verification/verify_pipeline.py --out outputs/reproduction/pipeline

# 3. Bayes-adaptive phase boundary (compact int8 DP + Rao-Blackwellized verification)
python -m trade_learning.bayes_adaptive.phase_boundary --out outputs/reproduction/bayes_adaptive

# 4. Multi-regime LOB & breakeven frontier smoke check (<30s, auto-downloads SHA-256-verified Binance data)
python -m trade_learning.market.frontier --mode smoke --out-dir outputs/reproduction/frontier_smoke --cache-dir data/cache

# 5. Rebuild the publication-grade research PDF deterministically (zero TeX install)
uvx --from typst python report/build_pdf.py --check-determinism
```

See [REPRODUCING.md](REPRODUCING.md) for C++20 extension build flags (`TCLT_REQUIRE_CPP=1` / fallback), pinned lockfile setup, full 120-asset-day multi-regime + 192-cell frontier runs, Tardis L2 validation, and standalone component verifiers.

---

## Repository Structure

| Path | Contents |
|---|---|
| [src/trade_learning/](src/trade_learning/) | Core model, batched simulator, exact/adaptive HMM filter, Chebyshev Bellman DP, exploration policies, switching-regime theory, statistics |
| [src/trade_learning/bayes_adaptive/](src/trade_learning/bayes_adaptive/) | Generalized two-model compact `int8` joint-belief DP solver, Rao-Blackwell evaluator, phase-boundary runner |
| [src/trade_learning/market/](src/trade_learning/market/) | Zero-dep C++20 replay & HMM kernels (`_fast_replay.cpp`, `native.py`), SHA-256 Binance/Tardis loader, causal cross-asset lead-lag & Hawkes alphas (`alpha.py`), `B0..M4` quoting strategies, 40-day & 192-cell frontier runner (`frontier.py`), Newey-West HAC metrics & plots |
| [setup.py](setup.py) | Optional ISO C++20 extension build (`-std=c++20 -O3`, zero external C++ deps, automatic Python fallback) |
| [tests/](tests/) | Automated invariants, core upgrades, Bayes-adaptive math, zero-leakage market replay, C++20 bit-exact parity (`test_cpp_parity.py`), causal alpha/frontier (`test_market_alpha.py`), and strict repo hygiene tests |
| [results/](results/) | Verified benchmark JSON/CSV summaries (including `cpp_benchmark.json`, `multi_regime_summary.json`, `breakeven_frontier.json`) and publication figures `fig1..fig6` |
| [report/](report/) | [Research Paper PDF](report/Cost_of_Learning_to_Trade.pdf), [Unified Quant Research Report](report/RESEARCH_REPORT.md), and deterministic Typst PDF builder ([build_pdf.py](report/build_pdf.py)) |
| [docs/](docs/) | [Model specification](docs/model_spec.md) and [mathematical proofs appendix](docs/mathematical_appendix.md) |
| [verification/](verification/) | Standalone cold-cache pipeline, environment, theory, control, and mechanism verifiers |

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
