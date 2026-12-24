# The Cost of Learning to Trade: Regime Filtering, Bayes-Adaptive Control, and Real-Market Adverse Selection

> **Publication PDF:** [Cost_of_Learning_to_Trade.pdf](Cost_of_Learning_to_Trade.pdf) (deterministically compiled from `results/` via [build_pdf.py](build_pdf.py) + [paper.typ](paper.typ)) · **Model Specification:** [docs/model_spec.md](../docs/model_spec.md) · **Mathematical Proofs:** [docs/mathematical_appendix.md](../docs/mathematical_appendix.md)

**Executive Summary.** A market maker's quotes simultaneously generate inventory risk and execution feedback. This study investigates when paying for execution information is economically optimal—from exact information-theoretic lower bounds and dynamic programming in controlled hidden-regime markets, through a full Bayes-adaptive phase boundary, to a walk-forward limit-order-book (LOB) backtest on Binance USDT-M perpetual futures.

Five quantitative conclusions emerge:

1. **Symmetric synthetic adverse-selection models overstate active exploration by 5 to 6×.** In the benchmark switching model ($\rho_t = H_t \theta \in \{-\theta, +\theta\}$), anti-informed counterparties in the $H=-1$ regime generate an artificial windfall ($+7.5\times$ spread), amplifying the active-vs-`noinfo` gap to `+5.864` at $(\theta,\kappa)=(0.65,0.002)$. Replacing symmetric flow with realistic **benign-vs-toxic flow** ($\rho_t \in \{0, +\theta\}$) shrinks the gap **5.9×** in simulation (`+5.864 -> +0.988`) and 5.2× in exact values, and removes it at $\kappa=0.02$. A lightweight `belief_ucb` rule recovers **79.3%–92.6%** of active DP's gain under symmetric flow at $\kappa=0.002$. It does not generalize: it does worse than not exploring in 12 of 18 settings.
2. **Switching-regime bounds, 7.5× faster solvers, and stress-resilient filtering.** A Mrs. Gerber + mutual-information fixed-point lower bound for the reset switching model equals **11.5%–59.7%** of that model's DP partial-information regret at $\theta \in \{0.35, 0.50, 0.65\}$. Replacing uniform belief grids with Chebyshev-Lobatto nodes and scalar `noinfo` quadrature cuts solver runtime **7.5×** (`30.43s -> 4.08s`) and memory **4.0×** (`1.22 GB -> 306 MB`) with higher accuracy (`+0.000905` vs `+0.001435` error). Resetting the pilot's $\kappa$ posterior to uniform adds **`+2.95` to `+3.95`** to the objective under `fixed_duration` stress, and costs about `0.3` when the model is right.
3. **Bayes-adaptive planning has a sharp two-condition phase boundary.** Using an exact compact `int8` solver (**90.9×–129.9× smaller** than dense float64 Q-tables) and Rao-Blackwellized evaluation (**6.8×–15.9× variance reduction**), we reconcile the original baseline (`(0.35, 0.002)` vs `(0.35, 0.10)`, $T=30$) at **`+0.00384`** exact DP (**77.0%** common-action hedging, **23.0%** active learning) and map a 20-regime phase boundary. Bayes-adaptive planning beats Q-MDP (`weighted_q`) materially only when both an *action-dependent observability conflict* and *sufficient learning-to-exploitation horizon* hold—reaching **`+0.05857`** (**40.1%** uncertainty cost recovered) under high-$\theta$ persistence and **`+0.03208`–`+0.03366`** (**31.6%** recovered) under realistic `benign_toxic` toxicity uncertainty. An independent simulation confirms the second value and puts the first at `+0.0736`.
4. **Filtering public order flow loses less than the adaptive baseline because it trades less.** Across 21 walk-forward OOS asset-days (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, Aug 16–22 2023 including the Aug 17–18 liquidation crash) at 50 ms and from the back of the queue, the 3-state HMM quoter `M1` makes `-167.62 bps/day` against `-403.50` for the adaptive EWMA-CJ baseline `B3`. It does better on 7/7 days, although seven days are too few for significance ($p = 0.068$). Its edge per traded dollar is no better (`-1.106` vs `-1.073 bps/not`). Adding private fill and markout updates (`M2 - M1`) yields `+22.32 [+0.03, +44.62] bps/day` ($p = 0.050$) over the week and `+20.60 bps/day` over 32 days, and `19.49` of the latter comes from lower turnover.
5. **Queue position decides the sign of real-market PnL, and only fill-conditioned quoting makes the portfolio positive.** Without a rebate, every strategy loses money from the back of the queue. From the front of the queue, the alpha strategy `M4` still ends at `-23.28 bps/day` over 32 OOS days. The new `M5` quotes the touch only when the fill itself is predicted to pay. It earns `+166.73 bps/day` on those days and `+101.95 bps/day` ([+60.16, +143.73]) on 32 later days that no choice had touched, where `M4` makes `-6.24`. That gain is `+0.129 bps` per traded dollar, almost all of it on `BTCUSDT`, and it disappears from the back of the queue (`-9.63 bps/day`) or with a maker fee above `0.13 bps`.

---

## 1. The Core Desk Question: When Does Execution Feedback Pay for Itself?

In a hidden-regime market with execution-return dependence $\rho_t$ (specified in [docs/model_spec.md](../docs/model_spec.md), with complete proofs in [docs/mathematical_appendix.md](../docs/mathematical_appendix.md)), submitting a passive quote creates a dual-control trade-off: immediate expected payoff can be negative when adverse-selection belief $b_t = \Pr(H_t=+1 \mid \mathcal{I}_t)$ is high, yet refraining from quoting censors private fill observations and slows detection of a regime shift back to benign flow.

Evaluating that trade-off requires separating genuine Value of Information (VOI) from two structural artifacts of the original synthetic benchmark (`results/core_benchmarks.json`):

1. **Symmetric anti-informed flow vs. realistic benign-vs-toxic flow.** Under $\rho_t \in \{-\theta, +\theta\}$, the $H_t = -1$ state flips adverse selection into *favorable* selection ($+\sigma \theta \phi(a_k)$ per fill—at $\theta=0.65$, **7.5× net spread**), creating massive opportunity cost whenever a non-exploring baseline (`noinfo`) gets trapped abstaining. Replacing $\rho_t \in \{-\theta, +\theta\}$ with realistic `benign_toxic` flow $\rho_t \in \{0, +\theta\}$ (where benign counterparties are merely uninformed, not systematically wrong) collapses the active-vs-`noinfo` gap **5.9×** at $(0.65, 0.002)$ and to **zero** at $(0.65, 0.02)$. The first ratio comes from the 400 episodes below, and exact values give 5.2×:

| Regime (`T=300, Qmax=5, N=400`, RB) | Flow Mode | `Active` Mean | `Noinfo` Mean | Paired `Active − Noinfo` [95% CI] |
|:--|:--|---:|---:|--:|
| $(\theta=0.65, \kappa=0.002)$ | Symmetric ($\pm\theta$) | 23.374 | 17.510 | **+5.864** `[+4.708, +7.020]` |
| $(\theta=0.65, \kappa=0.002)$ | Benign–Toxic ($0, +\theta$) | 4.347 | 3.358 | **+0.988** `[+0.736, +1.240]` |
| $(\theta=0.65, \kappa=0.02)$ | Symmetric ($\pm\theta$) | 19.236 | 15.829 | **+3.407** `[+3.021, +3.793]` |
| $(\theta=0.65, \kappa=0.02)$ | Benign–Toxic ($0, +\theta$) | 3.325 | 3.325 | **+0.000** `[0.000, 0.000]` |

2. **Intermediate exploration baselines.** Comparing an active POMDP solely against zero-exploration `noinfo` omits cheap exploration heuristics built on top of the 0.4s `noinfo` table (`src/trade_learning/policies.py`). Across 400 Rao-Blackwellized paired episodes (`T=300, Qmax=5`), `belief_ucb` ($c=0.5$), `voi1` (one-step VOI lookahead on $V^{\mathrm{noinfo}}$), and `periodic_probe` ($g=12$) capture much of active DP's gain at negligible compute when flow is symmetric and regimes rarely switch:

| Policy | `(0.65, 0.002)` RB Mean | `Δ` vs `Noinfo` [95% CI] | Gap Captured | `(0.35, 0.002)` RB Mean | `Δ` vs `Noinfo` [95% CI] | Gap Captured |
|:--|---:|--:|---:|---:|--:|---:|
| `noinfo` | 18.338 | 0.000 | 0.0% | 12.309 | 0.000 | 0.0% |
| `periodic_probe` ($g=12$) | 21.524 | +3.186 `[+2.210, +4.163]` | 69.8% | 13.004 | +0.695 `[+0.290, +1.100]` | 39.0% |
| `voi1` (1-step lookahead) | 21.817 | +3.479 `[+2.347, +4.612]` | 76.2% | 13.535 | +1.226 `[+0.713, +1.740]` | 68.8% |
| `belief_ucb` ($c=0.5$) | 21.960 | +3.622 `[+2.680, +4.564]` | **79.3%** | 13.959 | +1.651 `[+1.193, +2.108]` | **92.6%** |
| `active` (full POMDP DP) | 22.906 | +4.568 `[+3.518, +5.617]` | 100.0% | 14.092 | +1.783 `[+1.312, +2.255]` | 100.0% |

Full active DP still extracts an additional `+0.95` at `(0.65, 0.002)` through state-dependent probing (probing specifically at favorable $x$ and low $|q|$), while `belief_ucb` is nearly indistinguishable from active DP at `(0.35, 0.002)`.

**These gains do not extend to other settings.** `verification/exploration_map.py` values each rule exactly, without simulation, on 18 settings: three $\theta$, three $\kappa$ and both flow modes (`results/exploration_map.json`). `belief_ucb` does worse than not exploring in 12 of them, including every setting at $\kappa = 0.10$ or $\theta = 0.15$. In the other six, `voi1` is ahead in two and behind in four, but it never costs more than a few hundredths anywhere (worst case `-0.03`), so it is the safer default. At $\theta = 0.15$, even active DP gains at most `+0.02`. The other settings, with losses in bold:

| Flow Mode | $(\theta, \kappa)$ | `active − noinfo` | `belief_ucb − noinfo` | `voi1 − noinfo` |
|:--|:--|---:|---:|---:|
| Symmetric | `(0.35, 0.002)` | +1.603 | +1.484 | +1.137 |
| Symmetric | `(0.35, 0.02)` | +0.431 | +0.151 | +0.162 |
| Symmetric | `(0.35, 0.1)` | +0.039 | **-0.939** | +0.027 |
| Symmetric | `(0.65, 0.002)` | +5.172 | +3.854 | +4.190 |
| Symmetric | `(0.65, 0.02)` | +3.367 | +3.121 | +2.029 |
| Symmetric | `(0.65, 0.1)` | +0.973 | **-0.309** | +0.553 |
| Benign–toxic | `(0.35, 0.002)` | +0.730 | +0.672 | +0.450 |
| Benign–toxic | `(0.35, 0.02)` | +0.128 | **-0.352** | +0.111 |
| Benign–toxic | `(0.35, 0.1)` | +0.018 | **-0.859** | +0.016 |
| Benign–toxic | `(0.65, 0.002)` | +0.997 | +0.390 | +0.285 |
| Benign–toxic | `(0.65, 0.02)` | +0.000 | **-0.144** | +0.000 |
| Benign–toxic | `(0.65, 0.1)` | +0.000 | **-0.924** | +0.000 |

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

To connect theory directly to the switching-regime control problem, `src/trade_learning/theory.py` extends the stationary reset bound (`0.4846` regret at $\delta=0.05$) to a **non-asymptotic switching-regime partial-information regret lower bound** ($\kappa > 0, T = 300$). Combining the binary symmetric Markov channel entropy expansion via **Mrs. Gerber's Lemma**, the concave mutual-information tangent bound $I(b) \le b D_a \le b\Delta_+(a)/\eta$, and the average-entropy fixed-point inequality yields a closed-form lower bound for the reset switching model. It equals **11.5%–59.7%** of the reset model's own DP partial-information regret at $\theta \in \{0.35, 0.50, 0.65\}$. It is not a bound on the regret of the full model with signal and inventory dynamics ([appendix, section 4](../docs/mathematical_appendix.md)):

| $\theta$ | $\kappa$ | Tracking Bound | Tradeoff Bound | Combined Lower Bound | Reset-Model DP Regret | Tightness |
|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 0.002 | 0.1314 | 0.3998 | **0.3998** | 2.1895 | 18.3% |
| 0.35 | 0.020 | 0.7049 | 1.9357 | **1.9357** | 5.3289 | 36.3% |
| 0.35 | 0.100 | 4.5982 | 4.5721 | **4.5982** | 7.6983 | **59.7%** |
| 0.50 | 0.002 | 0.1498 | 0.3331 | **0.3331** | 2.2620 | 14.7% |
| 0.50 | 0.020 | 0.6604 | 1.8931 | **1.8931** | 6.3108 | 30.0% |
| 0.50 | 0.100 | 5.2657 | 5.2423 | **5.2657** | 10.8313 | 48.6% |
| 0.65 | 0.002 | 0.1736 | 0.2580 | **0.2580** | 2.2448 | 11.5% |
| 0.65 | 0.020 | 0.8723 | 1.6352 | **1.6352** | 6.7423 | 24.3% |
| 0.65 | 0.100 | 5.0993 | 5.3309 | **5.3309** | 12.9761 | 41.1% |

### 2.3 Variance Reduction, Floored CIs & Stress-Resilient Adaptive Filtering

- **Rao-Blackwellized evaluation & variance-floored CIs (`environment.py`, `statistics.py`).** Replacing realized step rewards with exact conditional expectations $\mathbb{E}[r_t \mid q_t, x_t, H_t, a_t]$ removes $\mathcal{F}_t$-adapted Gaussian return martingale noise $(q_t + \Delta q_t^{\mathrm{mkt}})\sigma Z_t$ without bias, cutting paired `active - noinfo` variance **9.44×** (**3.07× SE reduction**: `0.02395 -> 0.00779` at `T=30, Qmax=4, N=2000`, vs `2.93×` in variance and `1.71×` in SE for control variates). In `statistics.py`, flooring clustered pilot variance at $\max(S^2, W)/M$ eliminates small-sample SE understatement whenever pilot posteriors converge, supplemented with deterministic paired bootstrap CIs.
- **Fixing collapsed-pilot paralysis under misspecification (`filtering.py`, `policies.py`).** A 30,000-tick uniform pilot collapses log-weights on non-true support points to `-1,530` to `-3,710` nats, paralyzing within-episode adaptation when test switching accelerates (`fixed_duration`, 50-period spells). Tempering the pilot posterior via a 5% uniform floor (`floor_0.05`) or preserving pilot $\theta$-information with a uniform $\kappa$-prior (`uniform_kappa`) restores adaptation (400 paired RB episodes). The uniform $\kappa$-prior recovers more under `fixed_duration`, but it costs `0.29` to `0.31` when the model is right and `0.27` under `state_dependence`. The 5% floor recovers less and costs nothing measurable:

| Stress / Nominal Scenario (`N=400`, RB) | `independent` | Frozen Pilot `active` | `active` + `floor_0.05` (`Δ` vs frozen) | `active` + `uniform_kappa` (`Δ` vs frozen) |
|:--|---:|---:|--:|--:|
| `(0.35, 0.002)` `fixed_duration` | 8.257 | 7.417 | 8.175 (**+0.758** `[+0.570, +0.946]`) | **10.368** (**+2.951** `[+2.765, +3.137]`) |
| `(0.65, 0.002)` `fixed_duration` | 8.136 | 14.229 | 15.718 (**+1.489** `[+1.131, +1.848]`) | **18.180** (**+3.951** `[+3.610, +4.293]`) |
| `(0.35, 0.002)` `nominal` | 8.437 | 14.190 | 14.228 (+0.039 `[-0.045, +0.122]`) | 13.875 (-0.315 `[-0.447, -0.182]`) |
| `(0.65, 0.002)` `nominal` | 9.726 | 24.492 | 24.481 (-0.011 `[-0.110, +0.088]`) | 24.203 (-0.289 `[-0.442, -0.136]`) |
| `(0.65, 0.02)` `nominal` | 8.913 | 19.729 | 19.752 (+0.023 `[-0.050, +0.096]`) | 19.434 (-0.295 `[-0.475, -0.116]`) |
| `(0.65, 0.02)` `state_dependence` | 7.465 | 18.472 | 18.429 (-0.043 `[-0.116, +0.030]`) | 18.201 (-0.272 `[-0.448, -0.095]`) |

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
| `baseline_T15` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 15 | 0.44722 | 0.43602 | 0.43530 | +0.00073 | +0.00007 | +0.00065 | 6.1% |
| `baseline_T30` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 30 | 0.98098 | 0.94175 | 0.93781 | +0.00395 | +0.00090 | +0.00304 | 9.1% |
| `baseline_T60` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 60 | 2.07242 | 1.98561 | 1.97347 | +0.01214 | +0.00644 | +0.00570 | 12.3% |
| `baseline_T120` | sym | `(0.35, 0.002)` vs `(0.35, 0.10)` | 120 | 4.26029 | 4.12287 | 4.10031 | +0.02256 | +0.02500 | -0.00244 | 14.1% |
| `kappa_theta15_T30` | sym | `(0.15, 0.002)` vs `(0.15, 0.10)` | 30 | 0.75415 | 0.75063 | 0.75054 | +0.00009 | +0.00001 | +0.00008 | 2.5% |
| `kappa_theta55_T30` | sym | `(0.55, 0.002)` vs `(0.55, 0.10)` | 30 | 1.39300 | 1.32330 | 1.29510 | +0.02820 | +0.00588 | +0.02232 | 28.8% |
| **`kappa_theta75_k10_T30`** | sym | `(0.75, 0.002)` vs `(0.75, 0.10)` | 30 | 1.86553 | 1.77810 | 1.71954 | **+0.05857** | +0.01403 | +0.04453 | **40.1%** |
| **`kappa_theta75_k25_T60`** | sym | `(0.75, 0.002)` vs `(0.75, 0.25)` | 60 | 3.38491 | 3.25363 | 3.18984 | **+0.06379** | **+0.09495** | -0.03116 | **32.7%** |
| `uncertain_theta_slow_T60` | sym | `(0.05, 0.002)` vs `(0.75, 0.002)` | 60 | 3.13563 | 3.04900 | 3.03043 | +0.01857 | +0.02233 | -0.00376 | 17.7% |
| `bt_baseline_T30` | b/t | `(0.35, 0.002)` vs `(0.35, 0.10)` | 30 | 0.27893 | 0.27755 | 0.27737 | +0.00018 | +0.00000 | +0.00018 | 11.8% |
| `bt_high_theta_T30` | b/t | `(0.75, 0.002)` vs `(0.75, 0.25)` | 30 | 0.26908 | 0.26823 | 0.26823 | 0.00000 | 0.00000 | 0.00000 | 0.0% |
| **`bt_uncertain_theta_T30`** | b/t | `(0.05, 0.002)` vs `(0.75, 0.002)` | 30 | 0.44602 | 0.37655 | 0.34447 | **+0.03208** | +0.00047 | +0.03161 | **31.6%** |
| **`bt_uncertain_theta_T60`** | b/t | `(0.05, 0.002)` vs `(0.75, 0.002)` | 60 | 0.97248 | 0.89287 | 0.85921 | **+0.03366** | +0.00242 | +0.03124 | **29.7%** |

Where weak $\theta$ or fast switching keeps both models quoting (`kappa_theta15_T30`, `bt_baseline_T30`, `bt_high_theta_T30`), Q-MDP is within **0.07%** of the Bayes-adaptive optimum, so fast posterior-weighted control is enough there. Conversely, under high-$\theta$ persistence or realistic `benign_toxic` toxicity uncertainty (`(0.05, 0.002)` vs `(0.75, 0.002)`), Bayes-adaptive control recovers **30%–40%** of total parameter-uncertainty cost (`+0.032` to `+0.064`, 8×–16× the original baseline).

**Independent simulation.** `verification/check_phase_boundary.py` plays both policies on 40,000 paired trajectories per regime (`results/bayes_adaptive/phase_boundary_monte_carlo.json`). For `bt_uncertain_theta_T30` it gives `+0.0321` `[+0.0297, +0.0344]`, in line with the solver's `+0.0321`. The two symmetric cases keep their sign, but the `13×25×25` grid misses their size by about a quarter: `+0.0736` `[+0.0682, +0.0791]` against `+0.0586` for `kappa_theta75_k10_T30`, and `+0.0464` `[+0.0402, +0.0526]` against `+0.0638` for `kappa_theta75_k25_T60`. Differences of `0.0001`, such as `kappa_theta15_T30`, are below grid error.

---

## 4. Real-Market Microstructure Study (Binance Vision L1)

### 4.1 Data Provenance, Chronological Split & LOB Replay

`src/trade_learning/market/` implements a causal, SHA-256-verified event-driven LOB replay across **`BTCUSDT`**, **`ETHUSDT`**, and **`SOLUSDT`** USDT-M perpetual futures:

- **Walk-forward dataset (`data.binance.vision`, 33 asset-days, official `.CHECKSUM` SHA-256 verified):** `bookTicker` + `aggTrades` spanning **2023-08-12 to 2023-08-22** (Train: `Aug 12–14` for fill-intensity $\lambda(\delta)=Ae^{-\kappa\delta}$, OFI/microprice alpha, markout curves, the 3-state HMM and `M2`'s private likelihood; Validation: `Aug 15` selecting a single shared risk aversion $\gamma = 0.05$ on neutral `B3`; Strict OOS: `Aug 16–22`, **21 asset-days / 1.81M 1s steps** including the Aug 17–18 liquidation crash).
- **Quote thinning:** the loader keeps every best-price change plus the last quote of each 100 ms, so size changes in between are lost. For `BTCUSDT` on Aug 17 that keeps 1.34M of 16.5M rows.
- **Execution model (`replay.py`):** 1s decision cadence, quote/cancel latency $\tau_{\mathrm{lat}} = 50\text{ ms}$ (exposing toxic pick-off during $(t_k, t_k + \tau_{\mathrm{lat}}]$), post-only GTX crossing rejection, real tick-size rounding, `$10,000` clips, and `|q| <= 10` clips.
- **Two queue bounds:** `conservative` joins at the back of the displayed queue, and `optimistic` fills from the front. In both, a print fills at most its own size, so orders fill in parts. When the opposite quote moves through the order's price, the remainder fills. When it only reaches that price, the remainder fills in `conservative` alone.
- **Accounting:** exact pathwise bps waterfall (`Net PnL = Spread Capture + 5s Markout + Residual Inventory Drift - Fees - Liquidation`; max reconciliation error **`4.49e-09 bps/day`** across all runs).

**What the fill model leaves out.** Fills from a crossing quote ignore displayed size, and the strategies' own orders do not move the market. The results therefore apply to orders that are small next to the book, such as the `$10,000` clips used here.

### 4.2 Empirical Confirmation of Asymmetric Toxicity (`[0, theta_toxic]`)

Train-window calibration contradicts symmetric $\pm\theta$ adverse selection: market flow switches across persistent **Benign**, **Active**, and **Toxic-Sweep** regimes whose mean adverse selection is never negative and rises **2.8× to 14.9×** between calm and toxic states (`results/market/summary.json`):

| Asset (Train `Aug 12–14`) | Median Spread (bps) | $\sigma$ (bps/$\sqrt{\text{s}}$) | $\kappa$ ($\text{bps}^{-1}$) | Static AS (bps) | HMM Benign / Active / Toxic AS (bps) | Toxic/Benign Ratio |
|:--|---:|---:|---:|---:|---|---:|
| `BTCUSDT` | 0.034 | 0.206 | 1.244 | 0.028 | `0.007 / 0.032 / 0.102` | **14.9×** |
| `ETHUSDT` | 0.054 | 0.187 | 1.467 | 0.037 | `0.012 / 0.042 / 0.115` | **9.5×** |
| `SOLUSDT` | 0.407 | 0.684 | 0.920 | 0.313 | `0.178 / 0.271 / 0.501` | **2.8×** |

![Depth-conditioned markout curves and empirical toxicity asymmetry](../results/market/figures/fig1_markout_asymmetry.png)

### 4.3 Walk-Forward OOS Performance & Paired Statistical Contrasts

Equal-weight 3-asset portfolio over the 7 strict OOS calendar days (`2023-08-16..22`, 50 ms latency, conservative back-of-queue, 0 bps maker fee, 2.5 bps taker fee):

| Strategy | OOS Mean (bps/day) | HAC SE | Max DD (bps) | Net Edge (bps/not) | Spread / 5s Mk / Inv (bps/not) | Maker Fills | Pick-offs | Mean $|q|$ |
|:--|---:|---:|---:|---:|---|---:|---:|---:|
| `B0_StaticTouch` | -2,380.48 | 411.83 | 16,663.4 | -1.101 | `+0.12 / -1.14 / -0.09` | 1,354,218 | 59,730 | 5.94 |
| `B1_AvellanedaStoikov` | -1,073.29 | 276.62 | 7,513.0 | -1.001 | `+0.39 / -1.34 / -0.05` | 581,960 | 31,856 | 2.46 |
| `B2_StaticCarteaJaimungal` | -896.67 | 242.86 | 6,276.7 | -0.982 | `+0.41 / -1.34 / -0.05` | 501,211 | 28,943 | 2.39 |
| `B3_AdaptiveEWMA_CJ` | -403.50 | 95.42 | 2,824.5 | -1.073 | `+0.64 / -1.62 / -0.09` | 183,669 | 13,014 | 1.98 |
| **`M1_PublicHMM_CJ`** | **-167.62** | **12.88** | **1,173.3** | -1.106 | `+0.35 / -1.33 / -0.12` | 62,445 | 4,341 | 1.20 |
| **`M2_ExecFeedbackHMM_CJ`** | **-145.29** | **10.06** | **1,017.0** | -1.124 | `+0.35 / -1.33 / -0.13` | 55,143 | 3,887 | 1.11 |

| Paired Portfolio OOS Contrast (7 calendar days) | Mean Diff (bps/day) | HAC SE | 95% HAC CI | $t_{\mathrm{HAC}}$ | $p$ (two-sided) | Win Rate |
|:--|---:|---:|--:|---:|---:|---:|
| `M1_PublicHMM_CJ − B3_AdaptiveEWMA_CJ` | **+235.89** | 106.19 | `[-23.95, +495.73]` | +2.22 | 0.0681 | 7/7 (100%) |
| `M1_PublicHMM_CJ − B1_AvellanedaStoikov` | **+905.67** | 288.79 | `[+199.02, +1612.32]` | +3.14 | **0.0202** | 7/7 (100%) |
| `M1_PublicHMM_CJ − B0_StaticTouch` | **+2,212.87** | 424.11 | `[+1175.11, +3250.62]` | +5.22 | **0.0020** | 7/7 (100%) |
| `M2_ExecFeedbackHMM_CJ − M1_PublicHMM_CJ` | **+22.32** | 9.11 | `[+0.03, +44.62]` | +2.45 | **0.0498** | 6/7 (86%) |

**How to read these losses.** Every strategy loses about 1 bp per traded dollar, so the daily ranking mostly follows turnover: `M1` trades less than `B3`, and not quoting at all would beat both. When every day loses, maximum drawdown is close to the number of days times the mean loss and adds no information about risk. The annualized Sharpe ratio misleads here too: `M1` cuts the daily PnL standard deviation **7.4×** (`277.61 -> 37.71 bps/day`), which makes its negative ratio larger (-84.9 vs -27.8).

![Cumulative OOS PnL and waterfall attribution](../results/market/figures/fig2_oos_pnl_waterfall.png)

![Intraday HMM regime posterior and Aug 17 BTCUSDT flash-crash replay](../results/market/figures/fig4_hmm_regime_dynamics.png)

### 4.4 Queue Position, Latency & Maker-Fee Tiers

1. **Queue position matters at the touch, not away from it.** Moving from the back to the front of the queue improves static touch quoting (`B0`) by `0.61 bps/not` (`-1.101` to `-0.491`). For `B3` and `M1`, which quote deeper, it changes the edge by `-0.04` and `-0.05 bps/not`. This suggests that their orders fill mostly when the price sweeps through them, whatever their rank.
2. **Latency (`0..250 ms`):** raising quote/cancel latency from `0` to `250 ms` raises `M1`'s pick-off fill share from `0.0%` to `28.7%` and worsens its daily PnL from `-165.02` to `-175.19 bps/day` (`B3`: `-380.00 -> -423.87`).
3. **Maker-fee tiers (`-0.5` to `+2.0 bps`):** with a `-0.5 bps` rebate `M1` still loses `91.83 bps/day` (`-0.606 bps/not`). At `+2.0 bps` it loses `470.8` and `B0` loses `6,704.5`.

![Latency and maker-fee tier sensitivity](../results/market/figures/fig3_latency_fee_sensitivity.png)

---

## 5. Native C++20 Replay Engine, 32-Day Study, Untouched Holdout & Breakeven Frontier

### 5.1 Zero-Dependency C++20 LOB Replay & HMM Accelerator

`src/trade_learning/market/_fast_replay.cpp` (wired via `native.py` and `setup.py` with `optional=True` and a pure-Python fallback) implements the index builder, 3-state online HMM filter, built-in `B0..M2` quoting loops, precomputed-quotes kernel, and the reservation-schedule kernel that runs `M3`, `M4` and `M5` in pure ISO C++20 (`<Python.h>` buffer protocol + C++20 STL, Shewchuk exact summation, GIL-released hot loops, `-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic`).

Median wall-clock times for one cached day, `BTCUSDT 2023-08-17` with 3,502,815 events, on a 4-core x86-64 Linux container (`results/market/cpp_benchmark.json`, written by `verification/benchmark_replay.py`). "Fast" skips the per-fill records. Every aggregate matches Python exactly:

| Workload | Python (ms) | C++20 Full (ms) | C++20 Fast (ms) | Speedup (Full / Fast) | Fast Throughput | Max Diff |
|:--|---:|---:|---:|---:|---:|---:|
| `B0..M2` ladder | 26,059.9 | 1,091.1 | 374.8 | **23.9× / 69.5×** | — | `0.0` |
| `M1_PublicHMM_CJ` | 2,952.7 | 32.8 | 31.3 | **90.1× / 94.3×** | 111.9M ev/s | `0.0` |
| `M2_ExecFeedbackHMM_CJ` | 3,390.0 | 42.2 | 40.4 | **80.3× / 83.9×** | 86.7M ev/s | `0.0` |
| Reservation-schedule kernel, always-on touch | 4,417.0 | 371.3 | 78.8 | **11.9× / 56.0×** | 44.4M ev/s | `0.0` |
| `build_replay_index` | 194.3 | 13.1 | — | **14.9×** | 268.1M ev/s | `0.0` |

The complete study below, 216 asset-days with its frontier, takes 8 minutes on the same container once the data is cached.

### 5.2 Causal Cross-Asset Alpha & 32-Day Walk-Forward Study

`src/trade_learning/market/{alpha,strategies,fill_edge,frontier}.py` evaluates a contiguous **40-day / 120-asset-day** Binance USDT-M dataset (`2023-08-08..2023-09-16` × `BTCUSDT`, `ETHUSDT`, `SOLUSDT`), then a separate 32-day holdout (section 5.3). All 216 asset-days pass the official `.CHECKSUM` SHA-256 check:

- **Strict chronological split:** Train `Aug 8–13` (6d, fitting all ridge alpha weights, HMM calibrations, `M2`'s private likelihood and `M5`'s fill model) $\to$ Validation `Aug 14–15` (2d, freezing `gamma = 0.03` on neutral `B3`, `dir_pull_alpha_z = 0.75` on `M4` and `min_edge = 0.10 bps` on `M5`) $\to$ **OOS `Aug 16–Sep 16` (32 calendar days = 96 asset-days / 8.29M 1s steps)** spanning **Crash** (`4d`, including Aug 17–18, when `BTCUSDT` fell 9.3% open to close), **Trend/Squeeze** (`9d`), and **Calm** (`19d`) regimes. Maximum daily reconciliation error is **`4.49e-09 bps/day`**.
- **Causal alpha suite (`alpha.py`):** Combines multi-horizon (`1s`, `3s`, `10s`) Cont–Kukanov–Stoikov OFI, signed trade imbalance, bivariate self-exciting Hawkes buy/sell arrival intensity (`lambda_buy`, `lambda_sell`), and cross-asset `BTCUSDT -> ETHUSDT/SOLUSDT` lead-lag aligned by `btc_ts <= target_ts` (checked by real-tape 12:00 UTC scramble prefix-invariance tests).
- **Alpha strategies (`strategies.py`):** `M3_LeadLagHMM_CJ` adds that alpha to the reservation price of `M1_PublicHMM_CJ`. `M4_AsymSkewLeadLagHMM_CJ` adds asymmetric one-sided toxic skew and directional pull-back, which removes only the exposed side during sweeps.
- **Fill-conditioned quoting (`fill_edge.py`):** `M3` and `M4` forecast the unconditional price move, but an order fills when the market comes to it. `M5_FillEdge` instead fits the edge of a fill, its spread capture plus the 5 s markout after it, on the touch fills of the Train days under the same queue bound. It quotes a side at the touch when that prediction exceeds `min_edge`, and otherwise only to reduce inventory. Averaged over all Train touch fills, that edge is negative for every asset and both bounds (from `-0.09` to `-0.97 bps`), so the gain can only come from selecting fills.

Before execution, 5-second forward returns are predictable on all three assets (`results/market/multi_regime_alpha_ic.csv`):

| Asset (32 OOS Days, 5s Horizon) | `legacy_l1_ofi` IC | `btc_lead_lag_only` IC ($t_{\mathrm{HAC}}$) | `own_ofi_hawkes` IC | **`combined_alpha` IC** | $t_{\mathrm{HAC}}$ ($p$-value) | D10−D1 Spread (bps) |
|:--|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` | +0.1933 | — | +0.2009 | **+0.2009** | +20.25 (`2.0e-19`) | +0.819 |
| `ETHUSDT` | +0.1758 | +0.1368 (`+24.57`) | +0.1844 | **+0.1939** | +24.24 (`1.0e-21`) | +0.845 |
| `SOLUSDT` | +0.1433 | +0.0781 (`+17.84`) | +0.1483 | **+0.1541** | +16.60 (`5.7e-17`) | +1.282 |

Equal-weight 3-asset portfolio across the 32 OOS calendar days, from the back and from the front of the queue (`results/market/multi_regime_summary.json`):

| Strategy (50 ms, 0 bps) | Back (bps/d) | HAC SE | Max DD | Back Edge (bps/not) | Front (bps/d) | HAC SE | Front Edge (bps/not) | Front 5s Mk (bps) |
|:--|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_AdaptiveEWMA_CJ` | -367.93 | 34.40 | 11,773.6 | -0.937 | -323.95 | 33.36 | -0.821 | -1.387 |
| `M1_PublicHMM_CJ` | -211.55 | 7.38 | 6,769.8 | -0.975 | -188.65 | 8.12 | -0.881 | -1.258 |
| `M2_ExecFeedbackHMM_CJ` | -190.96 | 7.51 | 6,110.6 | -0.969 | -158.59 | 8.17 | -0.844 | -1.221 |
| `M3_LeadLagHMM_CJ` | -192.69 | 7.58 | 6,166.0 | -0.966 | -92.71 | 9.99 | -0.281 | -0.617 |
| `M4_AsymSkewLeadLagHMM_CJ` | -141.38 | 5.42 | 4,524.1 | -1.006 | -23.28 | 10.78 | -0.070 | -0.371 |
| **`M5_FillEdge`** | -3.93 | 11.28 | 373.2 | -0.475 | **+166.73** | 14.01 | **+0.224** | +0.064 |

From the back of the queue, no strategy makes money and `M5` hardly trades. From the front, `M4` ends slightly negative and `M5` is positive on 31 of 32 days, in every regime (Crash `+135.08`, Trend/Squeeze `+186.26`, Calm `+164.13 bps/day`).

**Trading less is not trading better.** Every step of the ladder improves daily PnL, but most of the back-of-queue gain comes from lower turnover. The split below gives the turnover effect at the old edge per dollar, then the edge effect at the new turnover:

| Paired Contrast (32 OOS Days) | Queue | Mean Diff (bps/day) | $t_{\mathrm{HAC}}$ | From Turnover | From Edge |
|:--|:--|---:|---:|---:|---:|
| `M1 − B3` | Back | +156.37 | +4.72 | +164.37 | -8.00 |
| `M2 − M1` | Back | +20.60 | +5.19 | +19.49 | +1.11 |
| `M3 − M1` | Back | +18.87 | +7.44 | +16.27 | +2.59 |
| `M4 − M3` | Back | +51.31 | +15.21 | +55.85 | -4.54 |
| `M5 − M4` | Back | +137.45 | +10.24 | +133.48 | +3.97 |
| `M1 − B3` | Front | +135.30 | +4.48 | +146.85 | -11.55 |
| `M2 − M1` | Front | +30.06 | +5.85 | +24.62 | +5.44 |
| `M3 − M1` | Front | +95.95 | +10.42 | -88.88 | +184.83 |
| `M4 − M3` | Front | +69.43 | +33.26 | +16.05 | +53.38 |
| `M5 − M4` | Front | +190.00 | +15.25 | +181.86 | +8.14 |

The alpha in `M3` and `M4` improves the edge of front-of-queue fills. It does nothing measurable for back-of-queue fills. The last rows need care: per dollar traded, `M4` earns more than `M5` on `BTCUSDT` (`+0.286` vs `+0.250 bps/not`) and is positive there on its own (`+132.73 bps/day`). `M5` gains by trading more where fills pay and almost nothing on `SOLUSDT`, where `M4` loses `217.60 bps/day`. Private feedback now helps in both cases: `M2 - M1` is `+20.60 bps/day` ($t = +5.19, p = 1.2\times 10^{-5}$, 27/32 days won) from the back and `+30.06` ($t = +5.85$) from the front. Most of that gain is `M2` quoting less than `M1`.

![32-day multi-regime OOS cumulative PnL, regime breakdown, and standalone causal 5s IC](../results/market/figures/fig5_multi_regime_alpha.png)

### 5.3 Untouched 32-Day Holdout

The 32 OOS days had already been studied when `M5` was designed. To test it on data that no choice had touched, the frozen study was run once on a holdout fixed in advance: every sixth day from `2023-09-17` to `2024-03-21`, 32 days and 96 asset-days, with every model and threshold unchanged since August 2023 (`results/market/holdout_daily.csv`):

| Strategy (50 ms, 0 bps) | Back (bps/d) | HAC SE | Max DD | Back Edge (bps/not) | Front (bps/d) | HAC SE | Front Edge (bps/not) | Front 5s Mk (bps) |
|:--|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_AdaptiveEWMA_CJ` | -467.95 | 45.60 | 14,974.4 | -0.791 | -452.91 | 47.81 | -0.786 | -1.552 |
| `M1_PublicHMM_CJ` | -91.07 | 16.26 | 2,914.2 | -0.908 | -84.22 | 14.16 | -0.857 | -1.199 |
| `M2_ExecFeedbackHMM_CJ` | -78.55 | 13.83 | 2,513.5 | -0.897 | -74.05 | 12.25 | -0.850 | -1.192 |
| `M3_LeadLagHMM_CJ` | -82.02 | 15.78 | 2,624.6 | -0.895 | -40.15 | 7.66 | -0.254 | -0.513 |
| `M4_AsymSkewLeadLagHMM_CJ` | -59.86 | 12.39 | 1,915.5 | -0.953 | -6.24 | 3.92 | -0.038 | -0.264 |
| **`M5_FillEdge`** | -9.63 | 13.84 | 516.0 | -0.573 | **+101.95** | 20.49 | **+0.129** | +0.012 |

- **The front-of-queue result holds.** `M5` earns `+101.95 bps/day` (95% HAC CI `[+60.16, +143.73]`, 28 of 32 days positive) and beats `M4` by `+108.19` ($t = +4.97$). This is 39% less than on the first 32 days.
- **It is mostly a `BTCUSDT` result.** By asset, `M5` earns `+285.54` on `BTCUSDT`, `+5.91` on `ETHUSDT` and `+14.38 bps/day` on `SOLUSDT`.
- **It depends on queue priority and on fees.** From the back of the queue `M5` makes `-9.63 bps/day` `[-37.85, +18.59]`. From the front, its edge is `+0.129 bps` per dollar on about `$79M` traded per asset-day, so a maker fee above `0.13 bps` removes it.
- **Private feedback still helps slightly.** `M2 - M1` is `+12.52 bps/day` ($p = 0.007$) from the back of the queue, almost all of it from lower turnover (`+12.21`).

These days are now used. A further change to `M5` needs new ones.

### 5.4 240-Cell Breakeven Frontier & Component Attribution Bridge

The frontier replays `latency_ms ∈ {0, 5, 10, 20, 50, 100}` × `{conservative, optimistic}` × `{B3, M1, M3, M4, M5}` on the 32 OOS days, 60 portfolio replays in all. Shifting each by `maker_fee_bps ∈ {-1.0, -0.5, 0.0, +1.0}` yields **240 frontier cells** (`88/240` positive, strictly decreasing in maker fee but not monotonic in latency, `results/market/breakeven_frontier.json`). `M5` keeps the model fitted at `50 ms` for every latency. Without a rebate only 6 cells are positive: `M5` from the front of the queue, at each latency.

| Component Attribution Stage (`32 OOS Days`) | Net Edge (bps/not) | $\Delta$ Edge (bps/not) | Daily PnL (bps/day) | $\Delta$ Daily PnL | Crosses Breakeven? |
|:--|---:|---:|---:|---:|:--:|
| `B3_AdaptiveEWMA_CJ` (`50 ms`, back of queue, `0.0 bps`) | -0.937 | — | -367.93 | — | No |
| `+ HMM Defense (M1)` | -0.975 | -0.038 | -211.55 | +156.37 | No |
| `+ Lead-Lag & Hawkes Alpha (M3)` | -0.966 | +0.010 | -192.69 | +18.87 | No |
| `+ Asymmetric Toxic Skew & Pull (M4)` | -1.006 | -0.040 | -141.38 | +51.31 | No |
| `+ Low Latency (5 ms)` | -0.990 | +0.016 | -136.14 | +5.23 | No |
| `+ Front of Queue` | -0.054 | +0.936 | -18.07 | +118.08 | No |
| `+ Fill-Edge Rule (M5)` | **+0.244** | +0.298 | **+186.18** | +204.24 | **Yes** |
| `+ Maker Rebate (-0.5 bps)` | **+0.744** | +0.500 | **+568.06** | +381.88 | **Yes** |

- *Back of the queue:* `M4` needs the best case of the grid, `0 ms` latency and a `-1.0 bps` rebate, to reach `+0.012 bps/not` (`+1.64 bps/day`). At `50 ms`, its breakeven maker fee is `-1.006 bps`.
- *Front of the queue:* this is an upper bound, because a live order joins behind the volume already displayed. `M4` stays just below zero without a rebate at every latency (`-0.088` to `-0.051 bps/not`). `M5` stays above it (`+0.217` to `+0.246 bps/not`).
- *The value of priority depends on the strategy:* at `50 ms` it is worth `0.94 bps/not` to `M4` and `0.09` to `M1`, so there is no single queue tax.

![240-cell breakeven frontier across latency, maker fee, queue priority, and component attribution bridge](../results/market/figures/fig6_breakeven_frontier.png)

---

## 6. Desk Conclusion: Private Feedback, Causal Alpha & Queue Priority

- **Queue position comes first.** On these three perpetuals, passive quoting from the back of the queue lost money for every strategy tested, on both sets of 32 days. No signal tested here changed that. The best response was to stop quoting.
- **With front-of-queue priority, conditioning on the fill turns the portfolio positive.** Return forecasts with an IC of 0.15 to 0.20 leave `M4` just below breakeven over the three assets, although it is positive on `BTCUSDT` alone. `M5` predicts the value of the fill itself and stays positive on the untouched holdout, by `0.13 bps` per traded dollar. Whether a live order can earn that depends on how close to the front it gets, which public data cannot show.
- **Private execution feedback has a small positive value.** With a likelihood fitted on its own fills, `M2` improves on `M1` over the 7-day window, the 32 OOS days and the holdout. It gains mainly by quoting less, and it still loses money overall. Public data keeps arriving while the quoter abstains, which avoids the self-censoring trap of the synthetic model.
- **Not tested here:** the theory and the Bayes-adaptive solver suggest that private feedback should matter more where public data is poor, such as OTC/RFQ venues, dark pools, or thin books. This study has no data from such venues.

---

## Revision Note (24 December 2026)

**The fill model was wrong, and correcting it reverses the main market result.** Once an order's turn had come, the replay let any trade fill all of it. A print of 0.001 BTC could fill an order of 0.25 BTC, so the published PnL did not depend on order size. A print now fills at most its own size. Every market result was rerun on the same data with the corrected Python and C++20 engines, which agree exactly.

| 32 OOS Days, 50 ms, 0 bps | Published Before | Now |
|:--|---:|---:|
| `M3`, front of queue | `+192.06` | `-92.71` |
| `M4`, front of queue | `+314.61` | `-23.28` |
| `M4`, back of queue | `-127.96` | `-141.38` |
| `M2 - M1`, back of queue | `-1.98` | `+20.60` |

- **Withdrawn:** the claims that `M3` and `M4` cross breakeven from the front of the queue without a rebate, and that the back of the queue costs a fixed `1.41 bps/not`.
- **`M2` was miscalibrated.** Its private likelihood came from how often a trade reached a price, which far exceeds how often its own order fills. It read normal non-fills as evidence. The likelihood is now fitted on Train fills, and `M2 - M1` changes sign.
- **New:** `M5`, the 32-day holdout, the split of daily gains into turnover and edge, and a script for the C++20 benchmark. Benchmark times are not comparable with the previous ones, because both the engine and the machine changed.
- **Tardis L2 results removed.** They were computed with the previous fill model on six asset-days and have not been rerun. [REPRODUCING.md](../REPRODUCING.md) gives the command.
- **Synthetic sections:** the published numbers are unchanged. Two new checks, one exact and one by simulation, limit what they show (sections 1 and 3.2), and section 2.3 now states what the uniform $\kappa$-prior costs.
