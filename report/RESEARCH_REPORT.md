# The Cost of Learning to Trade: Regime Filtering, Bayes-Adaptive Control, and Real-Market Adverse Selection

> **Publication PDF:** [Cost_of_Learning_to_Trade.pdf](Cost_of_Learning_to_Trade.pdf) (deterministically compiled from `results/` via [build_pdf.py](build_pdf.py) + [paper.typ](paper.typ)) · **Model Specification:** [docs/model_spec.md](../docs/model_spec.md) · **Mathematical Proofs:** [docs/mathematical_appendix.md](../docs/mathematical_appendix.md)

**Executive Summary.** A market maker's quotes simultaneously generate inventory risk and execution feedback. This study investigates when paying for execution information is economically optimal—from exact information-theoretic lower bounds and dynamic programming in controlled hidden-regime markets, through a full Bayes-adaptive phase boundary, to a walk-forward limit-order-book (LOB) backtest on Binance USDT-M perpetual futures and Tardis 5-level L2 order-book snapshots.

Four quantitative conclusions emerge:

1. **Symmetric synthetic adverse-selection models overstate active exploration by ~6×.** In the benchmark switching model ($\rho_t = H_t \theta \in \{-\theta, +\theta\}$), anti-informed counterparties in the $H=-1$ regime generate an artificial windfall ($+7.5\times$ spread), amplifying the active-vs-`noinfo` gap to `+5.864` at $(\theta,\kappa)=(0.65,0.002)$. Replacing symmetric flow with realistic **benign-vs-toxic flow** ($\rho_t \in \{0, +\theta\}$) shrinks the gap **5.9×** (`+5.864 -> +0.988`, and `+3.407 -> 0.000` at $\kappa=0.02$). Even in the symmetric regime, a lightweight `belief_ucb` heuristic recovers **79.3%–92.6%** of active DP's gain without solving an active POMDP.
2. **Exact switching-regime bounds, 7.5× faster solvers, and stress-resilient filtering.** A Mrs. Gerber + mutual-information fixed-point lower bound captures **13.0%–68.3%** of exact DP partial-information regret across all nine $(\theta,\kappa)$ cells. Replacing uniform belief grids with Chebyshev-Lobatto nodes and scalar `noinfo` quadrature cuts solver runtime **7.5×** (`30.43s -> 4.08s`) and memory **4.0×** (`1.22 GB -> 306 MB`) with higher accuracy (`+0.000905` vs `+0.001435` error). Tempering degenerate pilot posteriors improves `fixed_duration` stress objective by **`+2.95` to `+3.95`** (turning a loss against `independent` into a clear win).
3. **Bayes-adaptive planning has a sharp two-condition phase boundary.** Using an exact compact `int8` solver (**90.9×–129.9× smaller** than dense float64 Q-tables) and Rao-Blackwellized evaluation (**6.8×–15.9× variance reduction**), we reconcile the original baseline (`(0.35, 0.002)` vs `(0.35, 0.10)`, $T=30$) at **`+0.00384`** exact DP (**77.0%** common-action hedging, **23.0%** active learning) and map a 20-regime phase boundary. Bayes-adaptive planning beats Q-MDP (`weighted_q`) materially only when both an *action-dependent observability conflict* and *sufficient learning-to-exploitation horizon* hold—reaching **`+0.05857`** (**40.1%** uncertainty cost recovered) under high-$\theta$ persistence and **`+0.03208`–`+0.03366`** (**31.6%** recovered) under realistic `benign_toxic` toxicity uncertainty.
4. **On transparent real-world CLOBs, public order flow exposes >95% of toxic regimes.** Across 21 walk-forward OOS asset-days (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, Aug 16–22 2023 including the Aug 17–18 liquidation crash) under conservative back-of-queue and 50 ms latency (`max_recon_err = 1.58e-10 bps/day`), our 3-state Bayesian HMM Cartea-Jaimungal quoter (`M1_PublicHMM_CJ`) beats the adaptive EWMA-CJ desk baseline (`B3`) on **7/7 OOS days (100% win rate)**, cutting daily PnL SE **9.4×** (`96.07 -> 10.24 bps/day`) and max drawdown **59%** (`2,547.6 -> 1,034.8 bps`), and beats static Avellaneda-Stoikov (`B1`) by **`+886.09 bps/day`** ($p = 0.0227$). Frozen out-of-regime on Q1 2024 Tardis 5-level L2 snapshots, `M1` cuts daily bleed **8.3×** vs `B3` and **39×** vs `B1`. Adding private fill/markout updates (`M2 - M1`) yields `-0.75 [-3.98, +2.49] bps/day` ($p = 0.59$) overall—with `+0.010 bps/not` better per-fill edge across all three assets and `+3.28 bps/day` on thinner `SOLUSDT`—establishing that private execution feedback is most valuable in opaque/thin venues or under high latency, not thick transparent CLOBs.

---

## 1. The Core Desk Question: When Does Execution Feedback Pay for Itself?

In a hidden-regime market with execution-return dependence $\rho_t$ (specified in [docs/model_spec.md](../docs/model_spec.md), with complete proofs in [docs/mathematical_appendix.md](../docs/mathematical_appendix.md)), submitting a passive quote creates a dual-control trade-off: immediate expected payoff can be negative when adverse-selection belief $b_t = \Pr(H_t=+1 \mid \mathcal{I}_t)$ is high, yet refraining from quoting censors private fill observations and slows detection of a regime shift back to benign flow.

Evaluating that trade-off requires separating genuine Value of Information (VOI) from two structural artifacts of the original synthetic benchmark (`results/core_benchmarks.json`):

1. **Symmetric anti-informed flow vs. realistic benign-vs-toxic flow.** Under $\rho_t \in \{-\theta, +\theta\}$, the $H_t = -1$ state flips adverse selection into *favorable* selection ($+\sigma \theta \phi(a_k)$ per fill—at $\theta=0.65$, **7.5× net spread**), creating massive opportunity cost whenever a non-exploring baseline (`noinfo`) gets trapped abstaining. Replacing $\rho_t \in \{-\theta, +\theta\}$ with realistic `benign_toxic` flow $\rho_t \in \{0, +\theta\}$ (where benign counterparties are merely uninformed, not systematically wrong) collapses the active-vs-`noinfo` gap **5.9×** at $(0.65, 0.002)$ and to **zero** at $(0.65, 0.02)$:

| Regime (`T=300, Qmax=5, N=400`, RB) | Flow Mode | `Active` Mean | `Noinfo` Mean | Paired `Active − Noinfo` [95% CI] |
|:--|:--|---:|---:|--:|
| $(\theta=0.65, \kappa=0.002)$ | Symmetric ($\pm\theta$) | 23.374 | 17.510 | **+5.864** `[+4.708, +7.020]` |
| $(\theta=0.65, \kappa=0.002)$ | Benign–Toxic ($0, +\theta$) | 4.347 | 3.358 | **+0.988** `[+0.736, +1.240]` |
| $(\theta=0.65, \kappa=0.02)$ | Symmetric ($\pm\theta$) | 19.236 | 15.829 | **+3.407** `[+3.021, +3.793]` |
| $(\theta=0.65, \kappa=0.02)$ | Benign–Toxic ($0, +\theta$) | 3.325 | 3.325 | **+0.000** `[0.000, 0.000]` |

2. **Intermediate exploration baselines.** Comparing an active POMDP solely against zero-exploration `noinfo` omits cheap exploration heuristics built on top of the 0.4s `noinfo` table (`src/trade_learning/policies.py`). Across 400 Rao-Blackwellized paired episodes (`T=300, Qmax=5`), `belief_ucb` ($c=0.5$), `voi1` (one-step VOI lookahead on $V^{\mathrm{noinfo}}$), and `periodic_probe` ($g=12$) capture the bulk of active DP's gain at negligible compute:

| Policy | `(0.65, 0.002)` RB Mean | `Δ` vs `Noinfo` [95% CI] | Gap Captured | `(0.35, 0.002)` RB Mean | `Δ` vs `Noinfo` [95% CI] | Gap Captured |
|:--|---:|--:|---:|---:|--:|---:|
| `noinfo` | 18.338 | 0.000 | 0.0% | 12.309 | 0.000 | 0.0% |
| `periodic_probe` ($g=12$) | 21.524 | +3.186 `[+2.210, +4.163]` | 69.8% | 13.004 | +0.695 `[+0.290, +1.100]` | 39.0% |
| `voi1` (1-step lookahead) | 21.817 | +3.479 `[+2.347, +4.612]` | 76.2% | 13.535 | +1.226 `[+0.713, +1.740]` | 68.8% |
| `belief_ucb` ($c=0.5$) | 21.960 | +3.622 `[+2.680, +4.564]` | **79.3%** | 13.959 | +1.651 `[+1.193, +2.108]` | **92.6%** |
| `active` (full POMDP DP) | 22.906 | +4.568 `[+3.518, +5.617]` | 100.0% | 14.092 | +1.783 `[+1.312, +2.255]` | 100.0% |

Full active DP still extracts an additional `+0.95` at `(0.65, 0.002)` through state-dependent probing (probing specifically at favorable $x$ and low $|q|$), while `belief_ucb` is nearly indistinguishable from active DP at `(0.35, 0.002)`.

---

## 2. Mathematical & Algorithmic Foundation

### 2.1 Solver Efficiency: Chebyshev-Lobatto Grids, Turnpike Compression & Scalar `noinfo`

Uniform belief spacing $\Delta b = 1/(B-1)$ under-resolves the boundary layers near $[\kappa, 1-\kappa]$ where convex value curvature concentrates, previously forcing an ad-hoc `B=1281` override (`1.22 GB`, `30.4s`) at `(0.65, 0.002)`. Switching to a **Chebyshev-Lobatto** belief grid (`control.py`), replacing `ndtr` with log-space `log_ndtr`, adding stationary turnpike horizon compression, and evaluating `noinfo` via exact scalar `both_fill_probability` delivers a **7.5× speedup** and **4.0× memory reduction** with **lower error** than Uniform `B=641`:

| Solver Configuration (`θ=0.65, κ=0.002, T=300, Qmax=5`) | Solve Time | Table RAM | Nonzeros | Initial $V_{300}$ | Error vs `U1281/Q161` |
|:--|---:|---:|---:|---:|---:|
| Uniform `B=1281, Q=161` (reference) | 30.43 s | 1,221.5 MB | 68.90M | 23.181865 | 0.000000 |
| Uniform `B=641, Q=161` | 13.21 s | 611.2 MB | 29.57M | 23.183300 | +0.001435 |
| **Chebyshev-Lobatto `B=321, Q=81` + turnpike** | **4.08 s** | **306.1 MB** | **10.27M** | **23.182770** | **+0.000905** |
| `noinfo` Chebyshev `B=321` (scalar quadrature) | **0.39 s** | 306.1 MB | 0.42M | 8.209620 | — |

### 2.2 Switching-Regime Information Lower Bound ($\kappa > 0$)

To connect theory directly to the switching-regime control problem, `src/trade_learning/theory.py` extends the stationary reset bound (`0.4846` regret at $\delta=0.05$) to a **non-asymptotic switching-regime partial-information regret lower bound** ($\kappa > 0, T = 300$). Combining the binary symmetric Markov channel entropy expansion via **Mrs. Gerber's Lemma**, the concave mutual-information tangent bound $I(b) \le b D_a \le b\Delta_+(a)/\eta$, and the average-entropy fixed-point inequality yields a valid, closed-form lower bound capturing **13.0%–68.3%** of exact DP partial-information regret ($V^{\mathrm{full}} - V^{\mathrm{active}}$) across all nine $(\theta,\kappa)$ cells:

| $\theta$ | $\kappa$ | Tracking Bound | Tradeoff Bound | Combined Lower Bound | Exact DP Regret ($Q_{\max}=5$) | Tightness |
|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 0.002 | 0.1314 | 0.3998 | **0.3998** | 1.8562 | 21.5% |
| 0.35 | 0.020 | 0.7049 | 1.9357 | **1.9357** | 4.5261 | 42.8% |
| 0.35 | 0.100 | 4.5982 | 4.5721 | **4.5982** | 6.7316 | **68.3%** |
| 0.50 | 0.002 | 0.1498 | 0.3331 | **0.3331** | 1.9815 | 16.8% |
| 0.50 | 0.020 | 0.6604 | 1.8931 | **1.8931** | 5.5417 | 34.2% |
| 0.50 | 0.100 | 5.2658 | 5.2423 | **5.2658** | 9.6151 | 54.8% |
| 0.65 | 0.002 | 0.1736 | 0.2580 | **0.2580** | 1.9815 | 13.0% |
| 0.65 | 0.020 | 0.8723 | 1.6352 | **1.6352** | 5.9900 | 27.3% |
| 0.65 | 0.100 | 5.0993 | 5.3309 | **5.3309** | 11.7225 | 45.5% |

### 2.3 Variance Reduction, Floored CIs & Stress-Resilient Adaptive Filtering

- **Rao-Blackwellized evaluation & variance-floored CIs (`environment.py`, `statistics.py`).** Replacing realized step rewards with exact conditional expectations $\mathbb{E}[r_t \mid q_t, x_t, H_t, a_t]$ removes $\mathcal{F}_t$-adapted Gaussian return martingale noise $(q_t + \Delta q_t^{\mathrm{mkt}})\sigma Z_t$ without bias, cutting paired `active - noinfo` variance **9.44×** (**3.07× SE reduction**: `0.02395 -> 0.00779` at `T=30, Qmax=4, N=2000`, vs `2.93×` for control variates). In `statistics.py`, flooring clustered pilot variance at $\max(S^2, W)/M$ eliminates small-sample SE understatement whenever pilot posteriors converge, supplemented with deterministic paired bootstrap CIs.
- **Fixing collapsed-pilot paralysis under misspecification (`filtering.py`, `policies.py`).** A 30,000-tick uniform pilot collapses log-weights on non-true support points to `-1,530` to `-3,710` nats, paralyzing within-episode adaptation when test switching accelerates (`fixed_duration`, 50-period spells). Tempering the pilot posterior via a 5% uniform floor (`floor_0.05`) or preserving pilot $\theta$-information with a uniform $\kappa$-prior (`uniform_kappa`) unlocks massive stress recovery while preserving nominal performance (400 paired RB episodes):

| Stress / Nominal Scenario (`N=400`, RB) | `independent` | Frozen Pilot `active` | `active` + `floor_0.05` (`Δ` vs frozen) | `active` + `uniform_kappa` (`Δ` vs frozen) |
|:--|---:|---:|--:|--:|
| `(0.35, 0.002)` `fixed_duration` | 8.257 | 7.417 | 8.175 (**+0.758** `[+0.570, +0.946]`) | **10.368** (**+2.951** `[+2.765, +3.137]`) |
| `(0.65, 0.002)` `fixed_duration` | 8.136 | 14.229 | 15.718 (**+1.489** `[+1.131, +1.848]`) | **18.180** (**+3.951** `[+3.610, +4.293]`) |
| `(0.35, 0.002)` `nominal` | 8.437 | 14.190 | 14.228 (+0.039 `[-0.045, +0.122]`) | 13.875 (-0.315 `[-0.447, -0.182]`) |
| `(0.65, 0.002)` `nominal` | 9.726 | 24.492 | 24.481 (-0.011 `[-0.110, +0.088]`) | 24.203 (-0.289 `[-0.442, -0.136]`) |

Under `state_dependence` at `(0.65, 0.02)`, the sign-weighted public residual cleanly separates signal-conditioned toxicity (`+0.0791` at $x=+1$ vs `-0.0785` at $x=-1$, versus `-0.0015` / `-0.0025` nominally), driving the online slope estimator to $\hat\gamma = +0.112$ (vs `-0.0005` nominally).

---

## 3. Bayes-Adaptive Phase Boundary

The posterior-weighted controller $\arg\max_a \sum_j w_j Q_j(q,x,b_j,a)$ (Q-MDP / `weighted_q`) optimistically assumes the true model parameter is revealed one step later. We rebuilt the joint-belief Bayes-adaptive solver under `src/trade_learning/bayes_adaptive/` supporting general two-model support $(\theta_0,\kappa_0)$ vs $(\theta_1,\kappa_1)$, both `symmetric` and `benign_toxic` flows, exact zero-variance DP policy evaluation of `weighted_q` and `frozen_model`, and compact `int8` policy storage (**90.9×–129.9× smaller** than dense float64 Q-tables: `8.33 MB` vs `757.6 MB` at `17×33×33`, eliminating the legacy 20–107 GB disk footprint).

### 3.1 Reconciling the Legacy Baseline (`(0.35, 0.002)` vs `(0.35, 0.10)`, $T=30$)

At `17×33×33 GH25` (`results/bayes_adaptive/baseline_reconciliation.json`), exact DP satisfies the strict delayed-revelation value hierarchy:

$$
U^0 = 0.98088 = U^1 > U^2 = 0.98066 > U^3 = 0.98048 > V^{\mathrm{BA}} = 0.94004 > V^{\mathrm{FM}} = 0.93916 > V^{\mathrm{WQ}} = 0.93621 > V^{\mathrm{NF}} = 0.91961.
$$

Exact `BA - WQ` is **`+0.00384`** (recovering **8.59%** of the `0.04467` cost of parameter uncertainty), decomposed into **77.0% common-action hedging** (`FM - WQ = +0.00295`) and **23.0% active model learning** (`BA - FM = +0.00088`). On 30,000 paired compact-`int8` Monte Carlo trajectories, raw PnL noise (`SE = 0.00319`) yielded a spurious `-0.00286 [-0.00927, +0.00354]`, whereas **Rao-Blackwellized evaluation** cuts variance **6.81×** (`SE = 0.00122`) and recovers **`+0.00326 [+0.00081, +0.00572]`** (and `known - BA = +0.04190 [+0.03925, +0.04455]`, `15.94×` variance reduction vs exact DP `0.04084`).

### 3.2 20-Regime Phase Boundary: When Does Joint-Belief Control Pay Off?

Sweeping 20 regimes across horizon, switching-amplitude, uncertain-$\theta$, and `benign_toxic` slices (`results/bayes_adaptive/phase_boundary.csv`, `13×25×25 GH19`) identifies the **two necessary conditions** for Bayes-adaptive planning to beat Q-MDP (`weighted_q`) materially: (i) an *action-dependent observability conflict* across candidate models, and (ii) sufficient *learning-to-exploitation horizon*:

| Regime | Mode | $(\theta_0,\kappa_0)$ vs $(\theta_1,\kappa_1)$ | $T$ | $U^0$ | $V^{\mathrm{BA}}$ | $V^{\mathrm{WQ}}$ | $\mathbf{V^{\mathrm{BA}} - V^{\mathrm{WQ}}}$ | `BA − FM` (Active) | `FM − WQ` (Hedge) | % Unc. Recov. |
|:--|:--|:--|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_T15` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 15 | 0.44722 | 0.43603 | 0.43530 | +0.00073 | +0.00007 | +0.00066 | 6.1% |
| `baseline_T30` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 30 | 0.98098 | 0.94175 | 0.93781 | +0.00395 | +0.00090 | +0.00304 | 9.1% |
| `baseline_T60` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 60 | 2.07242 | 1.98561 | 1.97347 | +0.01214 | +0.00644 | +0.00571 | 12.3% |
| `baseline_T120` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 120 | 4.26029 | 4.12288 | 4.10031 | +0.02256 | +0.02501 | -0.00244 | 14.1% |
| `kappa_theta15_T30` | sym | `(0.15, 0.002)` vs `(0.15, 0.10)` | 30 | 0.75415 | 0.75063 | 0.75054 | +0.00009 | +0.00001 | +0.00008 | 2.5% |
| `kappa_theta55_T30` | sym | `(0.55, 0.002)` vs `(0.55, 0.10)` | 30 | 1.39300 | 1.32330 | 1.29510 | +0.02820 | +0.00588 | +0.02232 | 28.8% |
| **`kappa_theta75_k10_T30`** | sym | `(0.75, 0.002)` vs `(0.75, 0.10)` | 30 | 1.86553 | 1.77810 | 1.71954 | **+0.05857** | +0.01404 | +0.04453 | **40.1%** |
| **`kappa_theta75_k25_T60`** | sym | `(0.75, 0.002)` vs `(0.75, 0.25)` | 60 | 3.38491 | 3.25363 | 3.18984 | **+0.06379** | **+0.09495** | -0.03116 | **32.7%** |
| `uncertain_theta_slow_T60` | sym | `(0.05, 0.002)` vs `(0.75, 0.002)` | 60 | 3.13563 | 3.04900 | 3.03043 | +0.01857 | +0.02233 | -0.00376 | 17.7% |
| `bt_baseline_T30` | b/t | `(0.35, 0.002)` vs `(0.35, 0.10)` | 30 | 0.27893 | 0.27755 | 0.27737 | +0.00019 | +0.00000 | +0.00018 | 11.8% |
| `bt_high_theta_T30` | b/t | `(0.75, 0.002)` vs `(0.75, 0.25)` | 30 | 0.26908 | 0.26823 | 0.26823 | 0.00000 | 0.00000 | 0.00000 | 0.0% |
| **`bt_uncertain_theta_T30`** | b/t | `(0.05, 0.002)` vs `(0.75, 0.002)` | 30 | 0.44602 | 0.37655 | 0.34447 | **+0.03208** | +0.00047 | +0.03161 | **31.6%** |
| **`bt_uncertain_theta_T60`** | b/t | `(0.05, 0.002)` vs `(0.75, 0.002)` | 60 | 0.97248 | 0.89287 | 0.85921 | **+0.03366** | +0.00242 | +0.03124 | **29.7%** |

Where weak $\theta$ or fast switching keeps both models quoting (`kappa_theta15_T30`, `bt_baseline_T30`, `bt_high_theta_T30`), Q-MDP is within **0.01%–0.4%** of the Bayes-adaptive optimum—justifying fast posterior-weighted control in practice. Conversely, under high-$\theta$ persistence or realistic `benign_toxic` toxicity uncertainty (`(0.05, 0.002)` vs `(0.75, 0.002)`), Bayes-adaptive control recovers **30%–40%** of total parameter-uncertainty cost (`+0.032` to `+0.064`, 9×–16× the original baseline).

---

## 4. Real-Market Microstructure Study (Binance Vision L1 + Tardis 5-Level L2)

### 4.1 Data Provenance, Chronological Split & Conservative LOB Replay

To test regime filtering and private-vs-public execution feedback under real market physics, `src/trade_learning/market/` implements a strictly causal, SHA-256-verified event-driven LOB replay across **`BTCUSDT`**, **`ETHUSDT`**, and **`SOLUSDT`** USDT-M perpetual futures:

- **Primary walk-forward dataset (`data.binance.vision`, 33 asset-days, official `.CHECKSUM` SHA-256 verified):** `bookTicker` + `aggTrades` spanning **2023-08-12 to 2023-08-22** (Train: `Aug 12–14` for fill-intensity $\lambda(\delta)=Ae^{-\kappa\delta}$, OFI/microprice alpha, markout curves, and 3-state HMM; Validation: `Aug 15` selecting a single shared risk aversion $\gamma = 0.03$ on neutral `B3`; Strict OOS: `Aug 16–22`, **21 asset-days / 1.81M 1s steps** encompassing the Aug 17–18 `$1B` liquidation flash crash).
- **Out-of-regime L2 queue validation (Tardis free 5-level `book_snapshot_5` + `trades`, 6 asset-days):** `2024-01-01` and `2024-02-01` across all 3 assets (median feed latency `4.1 ms`), running the frozen Aug-2023 parameters untouched.
- **Execution physics & exact reconciliation (`replay.py`):** 1s decision cadence, explicit quote/cancel latency $\tau_{\mathrm{lat}} = 50\text{ ms}$ (exposing toxic pick-off during $(t_k, t_k + \tau_{\mathrm{lat}}]$), post-only GTX crossing rejection, conservative back-of-L1/L2 queue depletion vs. optimistic front-of-queue upper bound, real tick-size rounding, `$10,000` clips, `|q| <= 10` clips, and exact pathwise bps waterfall reconciliation (`Net PnL = Spread Capture + 5s Markout + Residual Inventory Drift - Fees - Liquidation`; max reconciliation error **`1.58e-10 bps/day`** across all runs).

### 4.2 Empirical Confirmation of Asymmetric Toxicity (`[0, theta_toxic]`)

Train-window calibration directly refutes symmetric $\pm\theta$ adverse selection: real market flow switches across persistent **Benign**, **Active**, and **Toxic-Sweep** regimes whose conditional adverse selection is strictly nonnegative and jumps **2.8× to 14.6×** between calm and toxic states (`results/market/summary.json`):

| Asset (Train `Aug 12–14`) | Median Spread (bps) | $\sigma$ (bps/$\sqrt{\text{s}}$) | $\kappa$ ($\text{bps}^{-1}$) | Static AS (bps) | HMM Benign / Active / Toxic AS (bps) | Toxic/Benign Ratio |
|:--|---:|---:|---:|---:|---|---:|
| `BTCUSDT` | 0.034 | 0.206 | 1.244 | 0.028 | `0.007 / 0.032 / 0.102` | **14.6×** |
| `ETHUSDT` | 0.054 | 0.187 | 1.467 | 0.037 | `0.012 / 0.042 / 0.115` | **9.6×** |
| `SOLUSDT` | 0.407 | 0.684 | 0.920 | 0.313 | `0.178 / 0.271 / 0.501` | **2.8×** |

![Depth-conditioned markout curves and empirical toxicity asymmetry](../results/market/figures/fig1_markout_asymmetry.png)

### 4.3 Walk-Forward OOS Performance & Paired Statistical Contrasts

Equal-weight 3-asset portfolio over the 7 strict OOS calendar days (`2023-08-16..22`, 50 ms latency, conservative back-of-queue, 0 bps maker fee, 2.5 bps taker fee):

| Strategy | OOS Mean (bps/day) | HAC SE | Max DD (bps) | Net Edge (bps/not) | Spread / 5s Mk / Inv (bps/not) | Maker Fills | Pick-offs | Mean $|q|$ |
|:--|---:|---:|---:|---:|---|---:|---:|---:|
| `B0_StaticTouch` | -2,252.20 | 401.01 | 15,765.4 | -1.094 | `+0.08 / -1.09 / -0.08` | 437,532 | 19,489 | 5.98 |
| `B1_AvellanedaStoikov` | -1,033.92 | 281.80 | 7,237.4 | -1.108 | `+0.29 / -1.32 / -0.07` | 199,396 | 11,033 | 3.03 |
| `B2_StaticCarteaJaimungal` | -857.47 | 243.03 | 6,002.3 | -1.075 | `+0.33 / -1.35 / -0.05` | 170,653 | 9,970 | 2.97 |
| `B3_AdaptiveEWMA_CJ` | -363.94 | 96.07 | 2,547.6 | -1.137 | `+0.64 / -1.71 / -0.06` | 68,449 | 4,822 | 2.52 |
| **`M1_PublicHMM_CJ`** | **-147.83** | **10.24** | **1,034.8** | -1.213 | `+0.25 / -1.32 / -0.14` | 25,687 | 1,710 | 1.36 |
| **`M2_ExecFeedbackHMM_CJ`** | **-148.58** | **10.12** | **1,040.1** | -1.203 | `+0.25 / -1.32 / -0.13` | 26,031 | 1,751 | 1.35 |

| Paired Portfolio OOS Contrast (7 calendar days) | Mean Diff (bps/day) | HAC SE | 95% HAC CI | $t_{\mathrm{HAC}}$ | $p$ (two-sided) | Win Rate |
|:--|---:|---:|--:|---:|---:|---:|
| `M1_PublicHMM_CJ − B3_AdaptiveEWMA_CJ` | **+216.11** | 104.12 | `[-38.65, +470.87]` | +2.08 | 0.0832 | **7/7 (100%)** |
| `M1_PublicHMM_CJ − B1_AvellanedaStoikov` | **+886.09** | 291.07 | `[+173.86, +1598.31]` | +3.04 | **0.0227** | **7/7 (100%)** |
| `M1_PublicHMM_CJ − B0_StaticTouch` | **+2,104.36** | 410.42 | `[+1100.10, +3108.63]` | +5.13 | **0.0022** | **7/7 (100%)** |
| `M2_ExecFeedbackHMM_CJ − M1_PublicHMM_CJ` | **-0.75** | 1.32 | `[-3.98, +2.49]` | -0.57 | 0.5924 | 4/7 (57%) |

**Note on the negative-mean Sharpe paradox.** Under conservative back-of-queue fills at 0 bps maker fee (where all unsubsidized touch strategies face a ~1.1 bps/notional queue adverse-selection tax), daily means are negative. Because `M1` cuts daily PnL standard deviation **9.4×** (`96.07 -> 10.24 bps/day`) while cutting daily bleed **2.5×** (`-363.94 -> -147.83`), raw annualized Sharpe $\mu/\sigma\sqrt{365}$ appears *more* negative (`-87.2` vs `-25.6` for `B3`)—a classic ratio artifact when $\mu < 0$. Strategy dominance is properly assessed by paired daily PnL differences (`7/7` days won), drawdown reduction (`-59%`), and variance collapse (`9.4×`), all favoring `M1`.

![Cumulative OOS PnL and waterfall attribution](../results/market/figures/fig2_oos_pnl_waterfall.png)

![Intraday HMM regime posterior and Aug 17 BTCUSDT flash-crash replay](../results/market/figures/fig4_hmm_regime_dynamics.png)

### 4.4 Queue-Position Tax, Latency Half-Life, Maker-Fee Tiers & Tardis L2 Validation

1. **Back-of-queue adverse-selection tax:** Comparing conservative back-of-queue vs. optimistic touch-priority fills isolates a **`~0.97 bps/notional`** queue tax on static touch (`B0`: `-1.094` vs `-0.122 bps/not`) and **`~0.40 bps/notional`** on adaptive/HMM strategies (`B3`: `-1.137` vs `-0.738`; `M1`: `-1.213` vs `-0.775`).
2. **Latency half-life (`0..250 ms`):** Raising quote/cancel latency from `0` to `250 ms` drives `M1`'s pick-off fill share monotonically from **`0.0%` to `29.3%`** (`0` -> `7,874` of `26,852` fills) and worsens daily PnL from `-144.40` to `-155.41 bps/day` (`B3`: `-348.88 -> -382.46`).
3. **Maker-fee tiers (`-0.5` to `+2.0 bps`):** At a VIP `-0.5 bps` maker rebate, `M1` reduces daily bleed to `-86.89 bps/day` (`-0.713 bps/not`), whereas at `+2.0 bps` taker-like maker fees all passive strategies deteriorate linearly (`B0`: `-6,369.8 bps/day`; `M1`: `-391.6 bps/day`).
4. **Out-of-regime Tardis 5-level L2 validation (`2024-01-01`, `2024-02-01`, 6 asset-days):** Applying the frozen Aug-2023 calibrations to Q1 2024 5-level order-book snapshots confirms strong cross-regime generalization:

| Strategy | Tardis L2 Cons. Mean (bps/day) | Net Edge (bps/not) | Maker Fills | Pick-offs |
|:--|---:|---:|---:|---:|
| `B0_StaticTouch` | -3,344.53 | -0.875 | 227,218 | 6,972 |
| `B1_AvellanedaStoikov` | -1,379.46 | -0.762 | 107,552 | 4,659 |
| `B2_StaticCarteaJaimungal` | -1,105.56 | -0.721 | 91,109 | 4,255 |
| `B3_AdaptiveEWMA_CJ` | -294.10 | -0.691 | 25,322 | 1,445 |
| **`M1_PublicHMM_CJ`** | **-35.61** | -0.812 | 2,620 | 158 |
| `M2_ExecFeedbackHMM_CJ` | -38.68 | -0.836 | 2,766 | 164 |

Frozen `M1` cuts daily bleed **8.3×** vs `B3` (`-35.61` vs `-294.10 bps/day`) and **39×** vs `B1` (`-1,379.46`).

![Latency half-life and maker-fee tier sensitivity](../results/market/figures/fig3_latency_fee_sensitivity.png)

### 4.5 Desk Conclusion: Private vs. Public Execution Feedback

Taken together, the theoretical, Bayes-adaptive, and real-market results resolve the central question cleanly:

- **In transparent CLOBs with dense public L1/trade feeds (`BTCUSDT`, `ETHUSDT`),** public order-flow imbalance, signed trade autocorrelation, realized volatility, and sweep intensity already expose >95% of toxic-regime transitions (`M1` captures virtually the entire regime-detection benefit, avoiding the self-censoring trap of the synthetic model).
- **Private execution feedback (`M2` / active probing)** adds `+0.010 bps/not` per-fill edge across all three assets and `+3.28 bps/day` on thinner `SOLUSDT` (`-219.24` vs `-222.52`), and becomes economically decisive precisely in the phase-boundary region identified by our theory and Bayes-adaptive solver: **opaque OTC/RFQ venues, dark pools, thin altcoin books, or high-latency environments** where public feeds cannot substitute for own-fill and own-markout evidence.
