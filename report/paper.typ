// The Cost of Learning to Trade — Unified Quantitative Research Paper
// Compiled deterministically by report/build_pdf.py from verified results/.

#let data = json(bytes(sys.inputs.at("data")))
#let core = data.core
#let bayes = data.bayes
#let mkt = data.market
#let cpp = data.cpp
#let alpha = data.alpha
#let front = data.frontier

// Palette (publication navy / slate / muted teal)
#let navy = rgb("#16324F")
#let slate = rgb("#4A5568")
#let muted = rgb("#64748B")
#let teal = rgb("#0F766E")
#let ice = rgb("#F4F7FA")
#let highlight-fill = rgb("#EBF3F7")
#let rule-gray = rgb("#CBD5E1")

#set document(
  title: "The Cost of Learning to Trade: Regime Filtering, Bayes-Adaptive Control, and Real-Market Adverse Selection",
  author: "Hugo Lemonnier",
  date: none,
)

#set page(
  paper: "us-letter",
  margin: (x: 0.68in, top: 0.68in, bottom: 0.66in),
  header: context {
    if counter(page).get().first() > 1 {
      set text(size: 7.7pt, fill: muted)
      grid(
        columns: (1fr, auto),
        align: (left, right),
        smallcaps[The Cost of Learning to Trade],
        [Regime Filtering, Bayes-Adaptive Control & Real-Market LOB Study],
      )
      v(-4pt)
      line(length: 100%, stroke: 0.45pt + rule-gray)
    }
  },
  footer: context {
    set text(size: 7.7pt, fill: muted)
    line(length: 100%, stroke: 0.45pt + rule-gray)
    v(-3pt)
    grid(
      columns: (1fr, auto),
      align: (left, right),
      [Reproducible Quantitative Research Study · `the-cost-of-learning-to-trade`],
      [Page #counter(page).display("1 of 1", both: true)],
    )
  },
)

#set text(
  font: "Libertinus Serif",
  size: 9.35pt,
  fill: rgb("#1A202C"),
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.53em,
  spacing: 0.64em,
)

#show raw: set text(font: "DejaVu Sans Mono", size: 7.85pt, fill: navy)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  set block(above: 1.0em, below: 0.44em, sticky: true)
  set text(size: 11.3pt, weight: "bold", fill: navy)
  block[
    #it
    #v(-4pt)
    #line(length: 100%, stroke: 0.6pt + rgb("#D8E2EC"))
  ]
}
#show heading.where(level: 2): it => {
  set block(above: 0.78em, below: 0.32em, sticky: true)
  set text(size: 9.8pt, weight: "bold", fill: navy)
  it
}

#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 0.52em, below: 0.52em)

// Helper: clean booktabs table wrapper
#let qtable(caption: none, columns: auto, align: auto, header: (), rows: (), font-size: 7.6pt) = {
  block(breakable: false, width: 100%, above: 0.50em, below: 0.58em)[
    #if caption != none {
      text(size: 8.0pt, weight: "bold", fill: navy)[#caption]
      v(2pt)
    }
    #set text(size: font-size)
    #set par(justify: false, leading: 0.43em)
    #show raw: set text(font: "DejaVu Sans Mono", size: font-size - 0.4pt, fill: navy)
    #table(
      columns: columns,
      align: align,
      inset: (x: 4.0pt, y: 3.1pt),
      stroke: (x, y) => (
        top: if y == 0 { 1.1pt + navy } else if y == 1 { 0.65pt + navy } else { none },
        bottom: if y == rows.len() { 1.1pt + navy } else { 0.3pt + rgb("#E2E8F0") },
        left: none,
        right: none,
      ),
      fill: (x, y) => if y == 0 { ice } else if y > 0 and rows.at(y - 1).hl { highlight-fill } else { none },
      ..header.map(h => text(weight: "bold", fill: navy)[#h]),
      ..rows.map(r => r.cells).flatten(),
    )
  ]
}

#let qfig(path, caption, width: 100%) = {
  block(breakable: false, width: 100%, above: 0.50em, below: 0.58em)[
    #align(center)[
      #box(stroke: 0.45pt + rule-gray, radius: 2pt, inset: 2.5pt, fill: white)[
        #image(path, width: width)
      ]
    ]
    #v(2pt)
    #set text(size: 7.85pt, fill: slate)
    #set par(justify: true, leading: 0.45em)
    #caption
  ]
}

// ============================================================================
// MASTHEAD
// ============================================================================
#block(width: 100%, below: 0.60em)[
  #line(length: 100%, stroke: 2pt + navy)
  #v(4pt)
  #text(size: 7.7pt, weight: "bold", tracking: 0.08em, fill: teal)[
    QUANTITATIVE MICROSTRUCTURE & STOCHASTIC CONTROL RESEARCH
  ]
  #v(2.5pt)
  #text(size: 16.8pt, weight: "bold", fill: navy, hyphenate: false)[
    The Cost of Learning to Trade
  ]
  #v(1.5pt)
  #text(size: 10.2pt, style: "italic", fill: slate)[
    Regime Filtering, Bayes-Adaptive Control, and Real-Market Adverse Selection
  ]
  #v(5pt)
  #grid(
    columns: (auto, 1fr),
    column-gutter: 12pt,
    align: (left, right),
    text(size: 8.9pt, weight: "bold", fill: navy)[Hugo Lemonnier],
    text(size: 7.8pt, fill: muted)[
      #alpha.n_total_asset_days Binance UM Days + #mkt.n_tardis_asset_days Tardis L2 Days · C++20 #cpp.l1_fast_speedup Replay · #front.n_cells\-Cell Frontier
    ],
  )
  #v(3.5pt)
  #line(length: 100%, stroke: 0.6pt + rule-gray)
]

// ============================================================================
// EXECUTIVE SUMMARY CALLOUT
// ============================================================================
#block(
  width: 100%,
  fill: ice,
  stroke: (left: 2.5pt + navy, top: 0.4pt + rule-gray, right: 0.4pt + rule-gray, bottom: 0.4pt + rule-gray),
  inset: (x: 9pt, y: 6.5pt),
  radius: (right: 2pt),
  breakable: false,
)[
  #text(size: 9.1pt, weight: "bold", fill: navy)[Executive Summary]
  #v(2pt)
  #set text(size: 8.55pt)
  #set par(leading: 0.47em, spacing: 0.44em)
  A market maker's passive quotes simultaneously create inventory risk and generate execution feedback. This study determines when paying for execution information is economically optimal—from exact information-theoretic lower bounds and Chebyshev Bellman dynamic programming in hidden-regime markets, through a #bayes.n_regimes_total\-regime Bayes-adaptive phase boundary, to a C++20-accelerated walk-forward limit-order-book (LOB) backtest across 120 Binance USDT-M asset-days and 6 Tardis 5-level L2 snapshots. Five quantitative conclusions emerge:

  #enum(
    tight: true,
    spacing: 0.34em,
    [
      *Symmetric adverse-selection models overstate active exploration by $approx$#core.flow_ratio.* Under symmetric flow ($rho_t in {-theta, +theta}$), anti-informed counterparties in $H = -1$ create an artificial windfall ($+7.5 times$ spread), inflating `active` $minus$ `noinfo` to #core.sym_002_diff at $(0.65, 0.002)$. Realistic *benign-vs-toxic* flow ($rho_t in {0, +theta}$) contracts this gap *#core.flow_ratio* (#core.sym_002_diff $->$ #core.bt_002_diff, and #core.sym_020_diff $->$ #core.bt_020_diff at $kappa = 0.02$). Lightweight `belief_ucb` recovers *#core.ucb_pct_65–#core.ucb_pct_35* of active DP's gain without solving a POMDP.
    ],
    [
      *Switching-regime bounds, #core.solver_speedup faster solvers, and stress-resilient filtering.* A Mrs. Gerber + mutual-information fixed-point lower bound for the reset switching model equals *#core.tight_min–#core.tight_max* of that model's DP partial-information regret at $theta in {$#core.bounds_theta$}$. Chebyshev-Lobatto belief grids with scalar `noinfo` cut solver runtime *#core.solver_speedup* (#core.solver_ref_time $->$ #core.solver_cheb_time) and RAM *#core.solver_mem_ratio* (#core.solver_ref_ram $->$ #core.solver_cheb_ram) with lower error (#core.solver_cheb_err vs #core.solver_u641_err). Posterior tempering boosts `fixed_duration` stress objective by *#core.stress_gain_lo to #core.stress_gain_hi*.
    ],
    [
      *Bayes-adaptive control exhibits a sharp two-condition phase boundary.* Compact `int8` policies (*#bayes.ratio_bayes–#bayes.ratio_nf smaller* than dense `float64` Q-tables) and Rao-Blackwellized evaluation (*#bayes.mc_vr_bw–#bayes.mc_vr_kb variance reduction*) reconcile the baseline at *#bayes.ba_minus_wq* exact DP (*#bayes.hedge_share* hedging, *#bayes.active_share* active learning). Across #bayes.n_regimes_total regimes, Bayes-adaptive planning beats Q-MDP materially only under both an *observability conflict* and *sufficient horizon*—reaching *#bayes.peak_sym_ba_wq* (*#bayes.peak_sym_pct* uncertainty cost recovered) and *#bayes.bt_t30_ba_wq*–*#bayes.bt_t60_ba_wq* (*#bayes.bt_t30_pct* recovered) under benign-toxic toxicity uncertainty.
    ],
    [
      *On transparent CLOBs, filtering public order flow beats the adaptive desk baseline.* Across the #mkt.n_oos_asset_days\-asset-day crash study (#mkt.oos_span) at #mkt.latency_ms ms and conservative back-of-queue, 3-state HMM Cartea–Jaimungal (`M1`) beats adaptive EWMA-CJ (`B3`) on *#mkt.n_oos_days/#mkt.n_oos_days days*, cutting daily SE *#mkt.se_ratio* and max drawdown *#mkt.dd_cut_pct*, and cuts frozen Q1-2024 Tardis L2 bleed *#mkt.tardis_m1_b3* vs `B3` and *#mkt.tardis_m1_b1* vs `B1`. Private fill updates (`M2` $minus$ `M1`) yield #mkt.m2_m1_diff #mkt.m2_m1_ci bps/day overall (#mkt.m2_m1_edge bps/not edge; #mkt.sol_m2_m1 bps/day on thinner `SOLUSDT`).
    ],
    [
      *Causal cross-asset lead-lag, asymmetric toxic pull-back, and a #cpp.l1_fast_speedup C++20 engine map the exact breakeven frontier.* A zero-dependency C++20 replay kernel matches pure Python bit-for-bit (max diff #cpp.max_diff) at *#cpp.l1_speedup–#cpp.l1_fast_speedup* (L1) and *#cpp.l2_speedup–#cpp.l2_fast_speedup* (L2) speedup (#cpp.m1_ev_s ev/s), running a *#alpha.n_total_asset_days\-asset-day* contiguous walk-forward (#alpha.n_oos_days strict OOS days across Crash, Trend/Squeeze, and Calm) plus a *#front.n_cells\-cell breakeven frontier* in #alpha.elapsed_s. Causal `BTC` $->$ `ETH/SOL` lead-lag + Hawkes alpha (`M3`) and asymmetric one-sided toxic pull-back (`M4`) deliver 5s OOS IC of #alpha.btc_ic (BTC), #alpha.eth_ic (ETH; pure lead-lag #alpha.eth_ll_ic), and #alpha.sol_ic (SOL), beating `B3` on *#alpha.m4_b3_win OOS days (100%)* conservatively (`M4` $minus$ `B3` $= #alpha.m4_b3_diff$ bps/d, $t = #alpha.m4_b3_t$, Max DD #sym.minus#alpha.m4_dd_cut). Bracketing real queue priority between worst-case back-of-queue (`M4` narrows to #front.m4_cons_best_edge bps/not at 0 ms, $-1.0$ bps; $approx$#front.queue_tax bps/not queue tax) and idealized front-of-queue (`M4` reaches *#alpha.m4_opt_edge bps/not / #alpha.m4_opt_mean bps/d* at 50 ms, 0 bps across all three regimes) isolates the exact bridge to positive edge.
    ],
  )
]

// ============================================================================
// SECTION 1
// ============================================================================
= The Core Desk Question: When Does Execution Feedback Pay for Itself?

In a hidden-regime market with execution-return coupling $rho_t$ (formally specified in `docs/model_spec.md`, with complete proofs in `docs/mathematical_appendix.md`), posting a passive quote creates a dual-control trade-off. When the adverse-selection belief $b_t = Pr(H_t = +1 | cal(I)_t)$ is elevated, immediate expected quote payoff can be negative; yet abstaining from quoting censors private fill observations and delays detecting a transition back to benign flow.

Measuring genuine Value of Information (VOI) requires separating two structural artifacts of standard synthetic benchmarks (`results/core_benchmarks.json`):

1. *Symmetric anti-informed flow vs. realistic benign-vs-toxic flow.* Under symmetric coupling $rho_t in {-theta, +theta}$, the $H_t = -1$ state reverses adverse selection into *favorable* selection ($+sigma theta phi(a_k)$ per fill—at $theta = 0.65$, $7.5 times$ net spread). Any non-exploring baseline (`noinfo`) that temporarily abstains suffers an artificial windfall opportunity cost. Replacing symmetric coupling with realistic *benign-vs-toxic* flow $rho_t in {0, +theta}$—where benign counterparties are uninformed rather than systematically wrong—contracts the paired `active` $minus$ `noinfo` advantage by *#core.flow_ratio* at $(0.65, 0.002)$ and drives it to *zero* at $(0.65, 0.020)$ (Table 1).

#qtable(
  caption: [Table 1: Symmetric ($plus.minus theta$) vs. Benign–Toxic ($0, +theta$) Flow Ablation ($T = 300, Q_max = 5, N = 400$ Rao-Blackwellized episodes).],
  columns: (auto, 1.25fr, auto, auto, auto, auto),
  align: (left, left, right, right, right, right),
  header: ([Regime $(theta, kappa)$], [Flow Coupling Mode], [`Active` Mean], [`Noinfo` Mean], [Paired $Delta$], [95% CI]),
  rows: core.flow_rows.map(r => (
    hl: r.highlight,
    cells: (r.regime, r.mode, r.active, r.noinfo, strong(r.diff), r.ci),
  )),
)

2. *Lightweight exploration heuristics vs. full POMDP DP.* Benchmarking an active POMDP solely against zero-exploration `noinfo` omits inexpensive exploration rules layered directly onto the #core.solver_noinfo_time scalar `noinfo` value table (`src/trade_learning/policies.py`). Across 400 Rao-Blackwellized paired episodes (Table 2), `belief_ucb` ($c = 0.5$), one-step lookahead `voi1`, and `periodic_probe` ($g = 12$) recover the majority of active DP's gain at negligible compute. Full active DP extracts an incremental #core.active_minus_ucb_65 at $(0.65, 0.002)$ by timing probes at favorable public signal $x$ and low $|q|$, whereas `belief_ucb` is nearly indistinguishable from active DP at $(0.35, 0.002)$ (*#core.ucb_pct_35* captured).

#qtable(
  caption: [Table 2: Exploration Heuristics vs. Active POMDP DP ($T = 300, Q_max = 5, N = 400$ Rao-Blackwellized paired episodes).],
  columns: (1.55fr, auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right, right),
  font-size: 7.4pt,
  header: (
    [Policy],
    [$(0.65, 0.002)$ Mean], [$Delta$ vs `Noinfo`], [95% CI], [Gap Cap.],
    [$(0.35, 0.002)$ Mean], [$Delta$ vs `Noinfo`], [Gap Cap.],
  ),
  rows: core.exploration_rows.map(r => (
    hl: r.highlight,
    cells: (r.policy, r.mean_65, r.diff_65, r.ci_65, strong(r.pct_65), r.mean_35, r.diff_35, strong(r.pct_35)),
  )),
)

// ============================================================================
// SECTION 2
// ============================================================================
= Mathematical & Algorithmic Foundation

== Selected-Feedback Observation Law, Sign Invariance & Bellman Recursion

Given public signal $X_t in {-1, 0, 1\}$, midpoint return $R_t = mu X_t + sigma Z_t$, standardized innovation $z_t = (R_t - mu X_t) \/ sigma$, and depth threshold $a_(s, k)(x) = Phi^(-1)(p_(s, k)(x))$, the conditional fill probability on submitted side $s in S(A_t)$ under $H_t = h_0 in {-1, +1}$ is

$ c_(h_0, s)(z_t, X_t) = Phi((a_(s, k_s)(X_t) - h_0 theta s z_t) / sqrt(1 - theta^2)), quad ell_(h_0)(O_t | A_t, X_t) = product_(s in S(A_t)) c_(h_0, s)(z_t, X_t)^(f_(t, s)) (1 - c_(h_0, s)(z_t, X_t))^(1 - f_(t, s)). $

The regime mixture sits outside the product, yielding posterior $B_t = (b_t ell_+) \/ ((1 - b_t) ell_- + b_t ell_+)$ and predictive belief $b_(t+1) = Psi(B_t) := kappa + (1 - 2 kappa) B_t$. Because substituting $z |-> -z$ exchanges $ell_+$ and $ell_-$ while leaving $phi(z)$ invariant, the entire contemporaneous selected fill vector has identical distribution under $H = +1$ and $H = -1$:

$ scripts(Pr)_+(F = f | x, a) = integral_(-infinity)^infinity phi(z) ell_+(z, f) dif z = scripts(Pr)_-(F = f | x, a) quad ==> quad EE[B_t | F_t = f, x, a] = b_t. $

Consequently, neither public returns alone nor fills alone identify the current sign regime at fixed $theta$; sign evidence arises strictly from the joint return–fill observation (including submitted non-fills). By translation invariance in $(C_t, P_t)$, $(m, q, x, b)$ is a sufficient control state with exact Bellman recursion

$ V_m (q, x, b) = max_(a in cal(A)(q)) { overline(r)(q, x, b, a) + integral_(-infinity)^infinity phi(z) sum_f overline(ell)_b (z, f) sum_(x') K_(x x') V_(m-1) (q', x', Psi(B)) dif z }, quad V_0 (q, x, b) = -(h + c_T)|q|. $

By convexity of $V_m (q, x, dot)$ in $b$ and Jensen's inequality conditioned on $F = f$, active planning weakly dominates the no-information-value recursion $tilde(V)_m$ (which replaces $Psi(B)$ by $Psi(b)$ in continuation while retaining identical economics and online filtering at runtime). Full proofs appear in `docs/mathematical_appendix.md`.

== Solver Efficiency: Chebyshev-Lobatto Grids, Turnpike Compression & Scalar `noinfo`

Uniform belief grids under-resolve the boundary layers near $[kappa, 1 - kappa]$ where convex value curvature concentrates, forcing an expensive `B=1281` override (#core.solver_ref_ram, #core.solver_ref_time) at $(0.65, 0.002)$. Switching to a *Chebyshev-Lobatto* belief grid (`src/trade_learning/control.py`), evaluating conditional fill likelihoods in log-space via `log_ndtr`, adding stationary turnpike horizon compression, and evaluating `noinfo` via exact scalar `both_fill_probability` delivers a *#core.solver_speedup speedup* and *#core.solver_mem_ratio memory reduction* with *lower error* than Uniform `B=641` (Table 3).

#qtable(
  caption: [Table 3: Bellman Solver Efficiency Benchmark ($theta = 0.65, kappa = 0.002, T = 300, Q_max = 5$).],
  columns: (1.7fr, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right),
  header: ([Solver Configuration], [Solve Time], [Table RAM], [Nonzeros], [Initial $V_300$], [Error vs Ref]),
  rows: core.solver_rows.map(r => (
    hl: r.highlight,
    cells: (r.label, strong(r.time), r.ram, r.nnz, r.v300, r.err),
  )),
)

== Non-Asymptotic Switching-Regime Information Lower Bound ($kappa > 0$)

Extending the stationary one-step reset bound (`0.4846` expected regret at $delta = 0.05$, `docs/mathematical_appendix.md` §3) directly to switching regimes ($kappa in (0, 1/2), T = 300$), `src/trade_learning/theory.py` combines two exact inequalities for any causal policy against full information:

1. *Full-capacity tracking floor via Mrs. Gerber's Lemma (Wyner & Ziv, 1973):* Conditional entropy across the binary symmetric Markov channel satisfies $H(H_(t+1) | cal(F)_(t+1)) >= h_2(kappa * h_2^(-1)(max(0, H(H_t | cal(F)_t) - I_t)))$ with $I_t <= C_max$, giving $R_T >= R_T^"track" := gamma sum_(t=0)^(T-1) h_2^(-1)(u_t)$, where $gamma = min_a [Delta_+(a) + Delta_-(a)]$ is the concave per-step regret minorant slope.
2. *Probing-cost vs. tracking trade-off:* Concavity of mutual information in belief gives $I(H_t; O_t | b_t, a) <= b_t D_a <= b_t Delta_+(a) \/ eta$, implying $R_T >= eta T overline(I)$ alongside the stationary entropy fixed point $u^*(kappa, overline(I))$:

$ R_T >= max(R_T^"track", min_(overline(I) in [0, C_max]) max(eta T overline(I), gamma T h_2^(-1)(u^*(kappa, overline(I))))). $

At $theta in {$#core.bounds_theta$}$ (Table 4), this closed-form bound equals *#core.tight_min–#core.tight_max* of the DP partial-information regret of the reset switching model at $X = 0$, for which it is proven. It is not a bound on the regret of the full model with signal and inventory dynamics (`docs/mathematical_appendix.md` §4).

#qtable(
  caption: [Table 4: Non-Asymptotic Switching-Regime Regret Lower Bound vs. Reset-Model DP Regret ($T = 300$).],
  columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, auto),
  align: (right, right, right, right, right, right, right),
  header: ([$theta$], [$kappa$], [Tracking LB], [Trade-off LB], [Combined LB], [Reset-Model DP], [Tightness]),
  rows: core.bounds_rows.map(r => (
    hl: r.highlight,
    cells: (r.theta, r.kappa, r.tracking, r.tradeoff, strong(r.combined), r.dp, strong(r.tight)),
  )),
)

== Variance Reduction & Stress-Resilient Adaptive Filtering

*Rao-Blackwellized evaluation & variance-floored CIs (`environment.py`, `statistics.py`).* Replacing realized step rewards with exact conditional expectations $EE[r_t | q_t, x_t, H_t, a_t]$ removes $cal(F)_t$-adapted return martingale noise $(q_t + Delta q_t^"mkt") sigma Z_t$ without bias, cutting paired `active` $minus$ `noinfo` variance *#core.vr_factor* (*#core.vr_se_factor SE reduction*: #core.vr_raw_se $->$ #core.vr_rb_se at $T = 30, Q_max = 4, N = 2000$, vs #core.vr_cv_factor for control variates). Flooring clustered pilot variance at $max(S^2, W) \/ M$ prevents small-sample SE understatement when pilot posteriors concentrate.

*Tempering collapsed pilot posteriors under misspecification (`filtering.py`, `policies.py`).* A 30,000-tick uniform pilot drives log-weights on non-true support points to $-1,531$ through $-3,710$ nats, paralyzing within-episode adaptation when switching accelerates under `fixed_duration` (deterministic 50-period spells). Tempering the pilot prior via a 5% uniform floor (`floor_0.05`) or preserving pilot $theta$-information with a uniform $kappa$-prior (`uniform_kappa`) unlocks #core.stress_gain_lo to #core.stress_gain_hi stress recovery while preserving nominal performance (Table 5). Under `state_dependence` at $(0.65, 0.02)$, the sign-weighted public residual separates signal-conditioned toxicity (#core.sd_res_pos at $x = +1$ vs #core.sd_res_neg at $x = -1$), driving the online slope estimator to $hat(gamma) = #core.sd_gamma_hat$ (vs #core.sd_nom_gamma_hat nominally).

#qtable(
  caption: [Table 5: Stress-Resilient Posterior Tempering under `fixed_duration` Misspecification and Nominal Regimes ($N = 400$, RB).],
  columns: (1.55fr, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right),
  font-size: 7.5pt,
  header: (
    [Scenario], [Independent], [Frozen Active],
    [Floor 5%], [$Delta$ vs Frozen], [Uniform $kappa$], [$Delta$ vs Frozen],
  ),
  rows: core.stress_rows.map(r => (
    hl: r.highlight,
    cells: (r.scenario, r.indep, r.frozen, r.floor_mean, r.floor_diff, strong(r.uk_mean), strong(r.uk_diff)),
  )),
)

// ============================================================================
// SECTION 3
// ============================================================================
= Bayes-Adaptive Phase Boundary

The posterior-weighted controller $arg max_a sum_j w_j Q_j (q, x, b_j, a)$ (Q-MDP / `weighted_q`) optimistically assumes the true model parameters are revealed after one step. We solve the exact two-model joint-belief Bellman recursion (`src/trade_learning/bayes_adaptive/`) over $(m, q, x, w, b_0, b_1)$ across both `symmetric` and `benign_toxic` flows, storing compact `int8` policy tables (*#bayes.ratio_bayes–#bayes.ratio_nf smaller* than dense `float64` Q-tables: #bayes.int8_mb vs #bayes.dense_mb at #bayes.grid_str, eliminating the legacy multi-gigabyte disk footprint).

== Baseline Reconciliation (`(0.35, 0.002)` vs `(0.35, 0.10)`, $T = 30$)

At #bayes.grid_str GH#bayes.gh_nodes (`results/bayes_adaptive/baseline_reconciliation.json`), exact DP satisfies the strict delayed-revelation value hierarchy:

#math.equation(
  block: true,
  numbering: none,
  $ U^0 = #bayes.U0 = U^1 > U^2 = #bayes.U2 > U^3 = #bayes.U3 > V^"BA" = #bayes.V_BA > V^"FM" = #bayes.V_FM > V^"WQ" = #bayes.V_WQ > V^"NF" = #bayes.V_NF. $,
)

Exact `BA` $minus$ `WQ` is *#bayes.ba_minus_wq* (recovering *#bayes.pct_recov* of the #bayes.u0_minus_wq cost of parameter uncertainty), decomposing into *#bayes.hedge_share common-action hedging* (`FM` $minus$ `WQ` $= #bayes.fm_minus_wq$) and *#bayes.active_share active model learning* (`BA` $minus$ `FM` $= #bayes.ba_minus_fm$). On #bayes.mc_n paired compact-`int8` Monte Carlo trajectories, raw PnL noise (SE $= #bayes.mc_raw_se$) yields an inconclusive #bayes.mc_raw_mean #bayes.mc_raw_ci, whereas *Rao-Blackwellized evaluation* cuts variance *#bayes.mc_vr_bw* (SE $= #bayes.mc_rb_se$) and recovers *#bayes.mc_rb_mean #bayes.mc_rb_ci* (and `known` $minus$ `BA` $= #bayes.mc_kb_rb_mean$ #bayes.mc_kb_rb_ci, *#bayes.mc_vr_kb* variance reduction vs exact DP #bayes.u0_minus_ba).

== #bayes.n_regimes_total\-Regime Phase Boundary: When Does Joint-Belief Control Pay Off?

Sweeping #bayes.n_regimes_total regimes across horizon, switching-amplitude, uncertain-$theta$, and `benign_toxic` slices (`results/bayes_adaptive/phase_boundary.csv`, `13×25×25 GH19`) establishes two *necessary conditions* for Bayes-adaptive planning to materially outperform Q-MDP: (i) an *action-dependent observability conflict* across candidate models, and (ii) sufficient *learning-to-exploitation horizon* (Table 6).

#qtable(
  caption: [Table 6: Representative Regimes from the 20-Regime Bayes-Adaptive Phase Boundary (`13×25×25 GH19`).],
  columns: (1.42fr, auto, 1.32fr, auto, auto, auto, auto, auto, auto, auto),
  align: (left, center, left, right, right, right, right, right, right, right),
  font-size: 7.1pt,
  header: (
    [Regime], [Mode], [$(theta_0, kappa_0)$ vs $(theta_1, kappa_1)$], [$T$],
    [$U^0$], [$V^"BA"$], [$V^"WQ"$], [$V^"BA" - V^"WQ"$], [BA $minus$ FM], [% Recov.],
  ),
  rows: bayes.phase_rows.map(r => (
    hl: r.highlight,
    cells: (r.name, r.mode, r.pair, r.T, r.U0, r.V_BA, r.V_WQ, strong(r.ba_wq), r.ba_fm, strong(r.pct)),
  )),
)

Where weak $theta$ or fast switching keeps both candidate models quoting (`kappa_theta15_T30`, `bt_baseline_T30`, `bt_high_theta_T30`), Q-MDP lies within *0.01%–0.4%* of the Bayes-adaptive optimum, validating fast posterior-weighted control in practice. Conversely, under high-$theta$ persistence or realistic `benign_toxic` toxicity uncertainty (`(0.05, 0.002)` vs `(0.75, 0.002)`), Bayes-adaptive control recovers *30%–40%* of total parameter-uncertainty cost (#bayes.bt_t30_ba_wq to #bayes.peak_sym_ba_wq, 8–16$times$ the baseline).

// ============================================================================
// SECTION 4
// ============================================================================
= Real-Market Microstructure Study (Binance Vision L1 + Tardis L2)

== Data Provenance, Chronological Split & Conservative LOB Replay

To evaluate regime filtering and private-vs-public execution feedback under real order-book physics, `src/trade_learning/market/` implements a strictly causal, SHA-256-verified event-driven LOB replay across `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` USDT-M perpetual futures:

- *Baseline flash-crash study (`data.binance.vision`, #mkt.n_binance_asset_days asset-days, `.CHECKSUM` SHA-256 verified):* `bookTicker` + `aggTrades` spanning *Train* (#mkt.train_span: calibrating fill intensity $lambda(delta) = A e^(-kappa delta)$, microprice/OFI alpha, depth-conditioned markouts, and a 3-state Bayesian HMM), *Validation* (#mkt.val_span: selecting a single shared risk aversion $gamma = #mkt.gamma$ on neutral baseline `B3`), and *Strict OOS* (#mkt.oos_span: *#mkt.n_oos_asset_days asset-days / 1.81M 1s steps* covering the Aug 17–18 \$1B liquidation crash).
- *Out-of-regime L2 queue validation (Tardis 5-level `book_snapshot_5` + `trades`, #mkt.n_tardis_asset_days asset-days):* #mkt.tardis_span across all #mkt.n_symbols assets (median feed latency `4.1 ms`), running the frozen Aug-2023 calibrations completely untouched.
- *Execution physics & exact reconciliation (`replay.py`):* 1s decision cadence, explicit quote/cancel latency $tau_"lat" = #mkt.latency_ms$ ms (exposing resting quotes to toxic pick-off on $(t_k, t_k + tau_"lat"]$), post-only GTX crossing rejection, conservative back-of-L1/L2 queue depletion vs. optimistic touch-priority upper bound, exchange tick-size rounding, #mkt.order_notional clips, $|q| <= #mkt.max_clips$ clips, and exact pathwise bps waterfall reconciliation (`Net PnL = Spread Capture + 5s Markout + Residual Inventory Drift − Fees − Liquidation`; max error *#mkt.max_recon_err bps/day*).

== Empirical Confirmation of Asymmetric Toxicity ($[0, theta_"toxic"]$)

Train-window calibration directly refutes symmetric $plus.minus theta$ adverse selection: real order flow transitions across persistent *Benign*, *Active*, and *Toxic-Sweep* regimes whose conditional adverse selection is strictly nonnegative and jumps *#mkt.as_ratio_min to #mkt.as_ratio_max* between calm and toxic states (Table 7, Figure 1).

#qtable(
  caption: [Table 7: Train-Window Market Microstructure Calibration and 3-State HMM Asymmetric Toxicity (#mkt.train_span).],
  columns: (auto, auto, auto, auto, auto, 1.35fr, auto),
  align: (left, right, right, right, right, center, right),
  header: (
    [Asset], [Med. Spread (bps)], [$sigma$ (bps/$sqrt("s")$)], [$kappa$ ($"bps"^(-1)$)],
    [Static AS (bps)], [HMM Benign / Active / Toxic AS (bps)], [Toxic/Benign],
  ),
  rows: mkt.cal_rows.map(r => (
    hl: false,
    cells: (strong(r.symbol), r.spread, r.sigma, r.kappa, r.static_as, r.hmm_as, strong(r.ratio)),
  )),
)

#qfig(
  "/results/market/figures/fig1_markout_asymmetry.png",
  [*Figure 1:* OOS realized post-fill markout decay across horizons 0.1s–60s under conservative 50 ms fills (left) and train-calibrated 3-state HMM adverse-selection intensity (right). Realized adverse selection is strictly nonnegative and jumps #mkt.as_ratio_min–#mkt.as_ratio_max in toxic sweeps, confirming benign-vs-toxic asymmetry rather than symmetric $plus.minus theta$ flow.],
  width: 96%,
)

== Walk-Forward OOS Performance & Paired Statistical Contrasts

Table 8 reports equal-weight 3-asset portfolio performance across the #mkt.n_oos_days strict chronological OOS calendar days (#mkt.oos_span) under conservative back-of-queue fills, #mkt.latency_ms ms latency, #mkt.maker_fee_bps bps maker fee, and #mkt.taker_fee_bps bps taker fee; Table 9 reports paired Newey–West HAC statistical contrasts.

#qtable(
  caption: [Table 8: Strict Walk-Forward OOS Portfolio Performance (3-Asset Equal-Weight, #mkt.oos_span, #mkt.latency_ms ms, Conservative Queue).],
  columns: (1.42fr, auto, auto, auto, auto, 1.25fr, auto, auto, auto),
  align: (left, right, right, right, right, center, right, right, right),
  font-size: 7.3pt,
  header: (
    [Strategy], [OOS Mean (bps/d)], [HAC SE], [Max DD (bps)], [Net Edge (bps/not)],
    [Spread / 5s Mk / Inv], [Fills], [Pick-offs], [Mean $|q|$],
  ),
  rows: mkt.oos_rows.map(r => (
    hl: r.highlight,
    cells: (
      if r.highlight { strong(r.strategy) } else { r.strategy },
      if r.highlight { strong(r.mean) } else { r.mean },
      if r.highlight { strong(r.se) } else { r.se },
      if r.highlight { strong(r.dd) } else { r.dd },
      r.edge, r.waterfall, r.fills, r.pickoffs, r.abs_q,
    ),
  )),
)

#qtable(
  caption: [Table 9: Paired Newey–West HAC Portfolio OOS Contrasts (#mkt.n_oos_days Calendar Days, Conservative Back-of-Queue).],
  columns: (1.9fr, auto, auto, 1.18fr, auto, auto, auto),
  align: (left, right, right, right, right, right, right),
  font-size: 7.5pt,
  header: ([Paired Contrast], [Mean Diff (bps/d)], [HAC SE], [95% HAC CI], [$t_"HAC"$], [$p$ (2-sided)], [Win Rate]),
  rows: mkt.contrast_rows.map(r => (
    hl: r.sig,
    cells: (r.pair, strong(r.diff), r.se, r.ci, r.t, if r.sig { strong(r.p) } else { r.p }, strong(r.win)),
  )),
)

*Note on the negative-mean Sharpe paradox.* Under conservative back-of-queue fills at 0 bps maker fee (where unsubsidized passive quoting faces an $approx$1.1 bps/notional queue adverse-selection tax), daily means are negative across all strategies. Because `M1` reduces daily PnL standard deviation *#mkt.std_ratio* (#mkt.b3_std $->$ #mkt.m1_std bps/day) while cutting daily bleed *2.5$times$* (#mkt.b3_mean $->$ #mkt.m1_mean), raw annualized Sharpe $(mu \/ sigma) sqrt(365)$ becomes algebraically *more* negative—a well-known ratio artifact when $mu < 0$. Strategy dominance is properly assessed by paired daily PnL differences (*#mkt.n_oos_days/#mkt.n_oos_days days won*), drawdown reduction (*#sym.minus#mkt.dd_cut_pct*), and HAC SE reduction (*#mkt.se_ratio*), all decisively favoring `M1`.

#qfig(
  "/results/market/figures/fig2_oos_pnl_waterfall.png",
  [*Figure 2:* Cumulative equal-weight 3-asset OOS net PnL across the Aug 16–22 window including the Aug 17–18 liquidation crash (left) and exact pathwise bps/notional PnL waterfall attribution across spread capture, 5s markout, and residual inventory drift (right).],
  width: 94%,
)

#qfig(
  "/results/market/figures/fig4_hmm_regime_dynamics.png",
  [*Figure 3:* Intraday 3-state Bayesian HMM toxic-regime posterior $Pr("Toxic" | cal(I)_t)$, 10s volatility, and cumulative intraday MTM PnL during the Aug 17 `BTCUSDT` flash crash. Public order-flow features spike the toxic posterior ahead of the heaviest liquidation cascades, allowing `M1` to pull back before absorbing tail inventory.],
  width: 88%,
)

== Queue-Position Tax, Latency Half-Life, Fee Tiers & Out-of-Regime Tardis L2 Validation

Four sensitivity checks isolate the microstructure mechanisms governing real-market quoting profitability (Figure 4 and Table 10):

1. *Back-of-queue adverse-selection tax:* Comparing conservative back-of-queue vs. optimistic touch-priority fills isolates an *$approx$#mkt.qt_b0 bps/notional* queue tax on static touch (`B0`: #mkt.b0_cons_edge vs #mkt.b0_opt_edge bps/not) and *$approx$#mkt.qt_b3–#mkt.qt_m1 bps/notional* on adaptive/HMM strategies (`B3`: #mkt.b3_cons_edge vs #mkt.b3_opt_edge\; `M1`: #mkt.m1_cons_edge vs #mkt.m1_opt_edge).
2. *Latency half-life (0–250 ms):* Raising quote/cancel latency from 0 to 250 ms drives `M1`'s pick-off fill share monotonically from *0.0% to #mkt.m1_l250_pick_pct* (0 $->$ #mkt.m1_l250_pickoffs of #mkt.m1_l250_fills fills) and worsens daily PnL from #mkt.m1_l0_pnl to #mkt.m1_l250_pnl bps/day (`B3`: #mkt.b3_l0_pnl $->$ #mkt.b3_l250_pnl).
3. *Maker-fee tiers ($-0.5$ to $+2.0$ bps):* Under a VIP $-0.5$ bps maker rebate, `M1` lowers daily bleed to #mkt.m1_reb_pnl bps/day (#mkt.m1_reb_edge bps/not), while positive $+2.0$ bps maker fees degrade passive strategies linearly (`B0`: #mkt.b0_fee2_pnl bps/day; `M1`: #mkt.m1_fee2_pnl bps/day).
4. *Out-of-regime Tardis 5-level L2 validation (#mkt.tardis_span, #mkt.n_tardis_asset_days asset-days):* Running frozen Aug-2023 calibrations untouched on Q1 2024 5-level L2 snapshots confirms strong cross-regime generalization (Table 10): `M1` cuts daily bleed *#mkt.tardis_m1_b3* vs `B3` (#mkt.tardis_m1_mean vs #mkt.tardis_b3_mean bps/day) and *#mkt.tardis_m1_b1* vs `B1` (#mkt.tardis_b1_mean bps/day).

#qtable(
  caption: [Table 10: Out-of-Regime Tardis 5-Level L2 Validation (Frozen Aug-2023 Parameters on #mkt.tardis_span, Conservative L2 Queue).],
  columns: (1.7fr, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  header: ([Strategy], [Tardis L2 Mean (bps/d)], [Net Edge (bps/not)], [Maker Fills], [Pick-offs]),
  rows: mkt.tardis_rows.map(r => (
    hl: r.highlight,
    cells: (
      if r.highlight { strong(r.strategy) } else { r.strategy },
      if r.highlight { strong(r.mean) } else { r.mean },
      r.edge, r.fills, r.pickoffs,
    ),
  )),
)

#qfig(
  "/results/market/figures/fig3_latency_fee_sensitivity.png",
  [*Figure 4:* Quote/cancel latency half-life across 0–250 ms showing monotonic pick-off share expansion (left) and linear maker-fee sensitivity from VIP rebates ($-0.5$ bps) to taker-like fees ($+2.0$ bps) (right).],
  width: 92%,
)

// ============================================================================
// SECTION 5
// ============================================================================
= Native C++20 Replay Engine, 32-Day Multi-Regime Alpha & Breakeven Frontier

== Zero-Dependency C++20 LOB Replay & HMM Accelerator

Scaling event-driven LOB evaluation from 21 OOS asset-days to a #alpha.n_oos_asset_days\-asset-day multi-regime walk-forward and a #front.n_cells\-cell breakeven frontier requires native execution speed. `src/trade_learning/market/_fast_replay.cpp` (wired via `native.py` and `setup.py` with `optional=True` and graceful pure-Python fallback) implements the single-pass index builder, online 3-state HMM filter, built-in `B0..M2` quoting loops, precomputed-quotes kernel, and dynamic reservation-schedule kernel in pure ISO C++20 (`<Python.h>` buffer protocol + C++20 STL, Shewchuk exact summation, GIL-released hot loops, `-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic`, zero compiler warnings).

Across both real cached benchmark days (`results/market/cpp_benchmark.json`, Table 11), C++20 matches pure Python *bit-for-bit* (max diff #cpp.max_diff, reconciliation error $<=$ #cpp.l1_recon_usd USD on L1 and #cpp.l2_recon_usd USD on L2), delivering *#cpp.l1_speedup / #cpp.l1_fast_speedup* speedup on Binance L1 (3.50M events) and *#cpp.l2_speedup / #cpp.l2_fast_speedup* on Tardis 5-level L2 (1.74M events), up to #cpp.m1_ev_s events/s on `M1`. The reservation-schedule kernel also matches pure-Python `M3`/`M4` to $< 10^(-11)$, executing the entire #alpha.n_total_asset_days\-asset-day study plus #front.n_cells\-cell frontier in *#alpha.elapsed_s*.

#qtable(
  caption: [Table 11: Verified C++20 vs. Pure-Python LOB Replay Throughput and Bit-Exact Parity (`results/market/cpp_benchmark.json`).],
  columns: (1.85fr, auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right, right),
  font-size: 7.2pt,
  header: ([Workload], [Events], [Py (ms)], [C++ Full], [C++ Fast], [Speedup (Full/Fast)], [Peak], [Max Diff]),
  rows: cpp.rows.map(r => (
    hl: r.highlight,
    cells: (r.workload, r.events, r.py_ms, r.cpp_ms, r.fast_ms, strong(r.speedup), r.peak, r.diff),
  )),
)

== Strictly Causal Microstructure Alpha & 32-Day Multi-Regime Walk-Forward

To evaluate microstructure alpha and asymmetric toxic defense beyond a single crash week, `src/trade_learning/market/{alpha,strategies,frontier}.py` runs a contiguous *40-day / #alpha.n_total_asset_days\-asset-day* study (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, 120/120 SHA-256 verified): *Train* (#alpha.train_span, 6d, fitting all ridge alpha weights and HMM models) $->$ *Validation* (#alpha.val_span, 2d, freezing $gamma = #alpha.gamma$ and `dir_pull_alpha_z` $= #alpha.dir_pull_z$) $->$ *Strict OOS* (#alpha.oos_span, *#alpha.n_oos_days calendar days / #alpha.n_oos_asset_days asset-days / 8.29M 1s steps*; max reconciliation error #alpha.max_recon_err bps/day) spanning *Crash* (#alpha.n_crash d), *Trend/Squeeze* (#alpha.n_trend d), and *Calm* (#alpha.n_calm d) regimes.

- *Causal alpha suite (`alpha.py`):* Multi-horizon (1s, 3s, 10s) Cont–Kukanov–Stoikov OFI, signed trade imbalance, bivariate self-exciting Hawkes buy/sell arrival intensity, and cross-asset `BTCUSDT` $->$ `ETHUSDT/SOLUSDT` lead-lag strictly enforcing `btc_ts <= target_ts` (verified via real-tape 12:00 UTC scramble prefix-invariance tests). Table 12 confirms strong standalone 5s OOS predictive IC across all three assets.
- *New strategies (`strategies.py`):* `M3_LeadLagHMM_CJ` adds Train-calibrated lead-lag + OFI/Hawkes reservation-price alpha onto `M1`; `M4_AsymSkewLeadLagHMM_CJ` adds *asymmetric one-sided toxic skew and directional pull-back* (pulling only the exposed side during directional sweeps while continuing to quote passively on the safe side, plus Hawkes burst defense).

#qtable(
  caption: [Table 12: Standalone 32-Day OOS 5-Second Forward Return Predictive IC (`results/market/multi_regime_alpha_ic.csv`).],
  columns: (auto, auto, 1.2fr, auto, auto, 1.1fr, auto),
  align: (left, right, right, right, right, right, right),
  font-size: 7.5pt,
  header: ([Asset], [Legacy L1 OFI], [BTC Lead-Lag ($t_"HAC"$)], [Own OFI+Hawkes], [Combined IC], [$t_"HAC"$ ($p$-val)], [D10$-$D1 (bps)]),
  rows: alpha.ic_rows.map(r => (
    hl: false,
    cells: (strong(r.symbol), r.legacy, r.lead_lag, r.own, strong(r.combined), r.t_p, strong(r.d10_d1)),
  )),
)

#qtable(
  caption: [Table 13: 32-Day Multi-Regime OOS Portfolio Ladder (50 ms Latency, 0 bps Maker Fee; Conservative vs. Optimistic Upper Bound).],
  columns: (1.55fr, auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right, right),
  font-size: 7.3pt,
  header: (
    [Strategy], [Cons. (bps/d)], [HAC SE], [Max DD], [Cons. (bp/not)],
    [Opt. (bps/d)], [Opt. (bp/not)], [Opt. 5s Mk],
  ),
  rows: alpha.oos_rows.map(r => (
    hl: r.highlight,
    cells: (
      if r.highlight { strong(r.strategy) } else { r.strategy },
      if r.highlight { strong(r.cons_mean) } else { r.cons_mean },
      r.cons_se, r.cons_dd, r.cons_edge,
      if r.highlight { strong(r.opt_mean) } else { r.opt_mean },
      if r.highlight { strong(r.opt_edge) } else { r.opt_edge },
      r.opt_mk5s,
    ),
  )),
)

Every public-signal layer produces statistically decisive 32-day paired OOS gains under conservative back-of-queue (`M1` $minus$ `B3` $= #alpha.m1_b3_diff$ bps/d, $t = #alpha.m1_b3_t, p = #alpha.m1_b3_p$; `M3` $minus$ `M1` $= #alpha.m3_m1_diff$, $t = #alpha.m3_m1_t, p = #alpha.m3_m1_p$; `M4` $minus$ `M3` $= #alpha.m4_m3_diff$, $t = #alpha.m4_m3_t, p = #alpha.m4_m3_p$; *`M4` $minus$ `B3` $= #alpha.m4_b3_diff$ bps/d, $t = #alpha.m4_b3_t, p = #alpha.m4_b3_p$, #alpha.m4_b3_win = 100% win rate*, cutting Max DD *#sym.minus#alpha.m4_dd_cut* and SE *#alpha.m4_se_ratio*). Private execution feedback does not: `M2` $minus$ `M1` $= #alpha.m2_m1_cons_diff$ bps/d ($t = #alpha.m2_m1_cons_t, p = #alpha.m2_m1_cons_p$, #alpha.m2_m1_cons_win days won). Under the idealized queue-priority (`optimistic`) upper bound with zero rebate, `M3` (*#alpha.m3_opt_mean bps/d*, *#alpha.m3_opt_edge bps/not*) and `M4` (*#alpha.m4_opt_mean bps/d*, *#alpha.m4_opt_edge bps/not*, 5s markout *#alpha.m4_opt_mk5s bps*) cross cleanly positive across *all three regimes* (Crash #alpha.m4_crash_opt, Trend/Squeeze #alpha.m4_trend_opt, Calm #alpha.m4_calm_opt bps/d; `M4` $minus$ `M3` $= #alpha.m4_m3_opt_diff$, $t = #alpha.m4_m3_opt_t$; Figure 5).

#qfig(
  "/results/market/figures/fig5_multi_regime_alpha.png",
  [*Figure 5:* 32-day multi-regime OOS cumulative PnL under conservative back-of-queue (A) and idealized queue-priority (B) at 50 ms / 0 bps fee, regime-stratified daily conservative PnL with 95% HAC CIs across Crash, Trend/Squeeze, and Calm days (C), and standalone causal 5s OOS predictive IC across assets (D).],
  width: 75%,
)

== #front.n_cells\-Cell Breakeven Frontier & Component Attribution Bridge

Sweeping `latency_ms` $in {0, 5, 10, 20, 50, 100}$ $times$ `maker_fee_bps` $in {-1.0, -0.5, 0.0, +1.0}$ $times$ `{conservative, optimistic}` $times$ `{B3, M1, M3, M4}` maps *#front.n_cells cells* (*#front.n_positive/#front.n_cells positive*, strictly decreasing in maker fee but not monotonic in latency for conservative `B3`, `M1` and `M3`, `results/market/breakeven_frontier.json`, max reconciliation error $<=$ #front.max_recon_err bps/day; Table 14 & Figure 6).

#qtable(
  caption: [Table 14: Exact Component Attribution Bridge from Baseline `B3` to Positive OOS Edge (32 OOS Days, `breakeven_frontier.json`).],
  columns: (1.75fr, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, center),
  font-size: 7.5pt,
  header: ([Attribution Stage], [Net Edge (bp/not)], [$Delta$ Edge], [Daily PnL (bp/d)], [$Delta$ Daily PnL], [Breakeven?]),
  rows: front.bridge_rows.map(r => (
    hl: r.highlight,
    cells: (
      if r.highlight { strong(r.stage) } else { r.stage },
      if r.highlight { strong(r.edge) } else { r.edge },
      r.d_edge,
      if r.highlight { strong(r.pnl) } else { r.pnl },
      r.d_pnl,
      if r.highlight { strong(r.crosses) } else { r.crosses },
    ),
  )),
)

#block(breakable: false)[
  *Honest framing of fill-priority bounds.* Live exchange queue priority sits strictly between the two brackets:
  - *Worst-case back-of-queue (`conservative`):* Requiring the entire visible touch queue to clear imposes an exact *$approx$#front.queue_tax bps/notional* queue adverse-selection tax. Even at 0 ms latency and $-1.0$ bps maker rebate, `M4` narrows to *#front.m4_cons_best_edge bps/not* (#front.m4_cons_best_pnl bps/d, #front.m4_cons_best_win positive days, breakeven fee #front.m4_cons_best_be bps)—demonstrating that unprioritized back-of-queue quoting requires rebates above $approx$1.04 bps on thick perpetuals.
  - *Idealized front-of-queue (`optimistic` upper bound):* Represents immediate queue priority (and its high daily consistency reflects zero queue tax, not live-executable net Sharpe). Under this upper bound, `M3` and `M4` cross cleanly positive across all latencies 0–100 ms even at 0.0 bps zero rebate (`M4` at 5 ms, 0 bps: *#front.m4_opt_5_0_edge bps/not / #front.m4_opt_5_0_pnl bps/d*; at $-0.5$ bps VIP rebate: *#front.m4_opt_5_reb_edge bps/not / #front.m4_opt_5_reb_pnl bps/d*), while unenhanced `B3` ($-0.348$ bp/not) and `M1` ($-0.364$ bp/not) stay negative—proving that *both* causal alpha + asymmetric pull-back *and* queue priority (or VIP rebates) are jointly necessary.
]

#qfig(
  "/results/market/figures/fig6_breakeven_frontier.png",
  [*Figure 6:* 192-cell breakeven frontier for `M4` under conservative back-of-queue (A) vs. optimistic queue-priority upper bound (B), latency-curve crossing across strategies (C), and the exact 7-stage component attribution bridge from baseline `B3` to positive edge (D).],
  width: 81%,
)

// ============================================================================
// SECTION 6
// ============================================================================
= Desk Conclusion: Private Feedback, Causal Alpha & Queue Priority

Synthesizing the information-theoretic bounds, the Chebyshev/Bayes-adaptive phase boundary, and the 40-day Binance/Tardis LOB backtests yields a unified desk decision framework:

- *Thick, transparent CLOBs (`BTCUSDT`, `ETHUSDT`):* Bayesian HMM filtering of public order flow, realized volatility, and sweep intensity (`M1`) beats the adaptive baseline `B3`. Adding private feedback (`M2`) brings the portfolio no significant gain under either fill bound. Public data keeps arriving while the quoter abstains, avoiding the self-censoring trap of the synthetic model.
- *Opaque, thin, or high-latency venues:* Private execution feedback (`M2` / active probing) improves per-fill edge by #mkt.m2_m1_edge bps/notional in the flash-crash window (#mkt.sol_m2_m1 bps/d on thinner `SOLUSDT`) and adds a statistically insignificant #alpha.m2_m1_opt_diff bps/d ($p = #alpha.m2_m1_opt_p$) under 32-day queue-priority fills but #alpha.m2_m1_cons_diff bps/d ($p = #alpha.m2_m1_cons_p$) under back-of-queue fills. It becomes economically decisive in the phase-boundary region identified by our theory and solver: *OTC/RFQ dealer streams, dark pools, thin altcoin books, and high-latency venues*.
- *Crossing breakeven on thick perpetual CLOBs* requires stacking three orthogonal levers isolated by our 192-cell frontier: (1) *HMM toxic defense + asymmetric one-sided pull-back* (`M4` $minus$ `B3` $= #alpha.m4_b3_diff$ bps/d conservative, 100% win rate), (2) *strictly causal cross-asset lead-lag & Hawkes alpha* (lifting zero-rebate queue-priority edge from $-0.364$ to #alpha.m4_opt_edge bps/not), and (3) *queue priority / VIP maker rebates* to clear the $approx$#front.queue_tax bps/not back-of-queue adverse-selection tax.

#block(breakable: false, above: 0.70em)[
  #set text(size: 7.85pt, fill: slate)
  *Revision note (24 December 2026).* The replay now delivers private markouts to `M2` in fill order. Rerunning both studies on the same data changed only `M2` results and no conclusion. The largest change is the 32-day front-of-queue `M2` $minus$ `M1` gain, from +4.41 ($p = 0.086$) to #alpha.m2_m1_opt_diff bps/d ($p = #alpha.m2_m1_opt_p$).
]

// ============================================================================
// REFERENCES
// ============================================================================
#block(breakable: false, above: 0.70em)[
  #text(size: 10.1pt, weight: "bold", fill: navy)[References]
  #v(-3pt)
  #line(length: 100%, stroke: 0.6pt + rgb("#D8E2EC"))
  #v(2.5pt)
  #set text(size: 7.85pt, fill: slate)
  #set par(leading: 0.43em, spacing: 0.26em, hanging-indent: 1.2em)
  + Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. _Quantitative Finance_, 8(3), 217–224.
  + Cartea, Á., Jaimungal, S., & Penalva, J. (2015). _Algorithmic and High-Frequency Trading_. Cambridge University Press.
  + Cesa-Bianchi, N., Cesari, T., Colomboni, R., Foscari, L., & Pathak, V. (2025). Market making without regret. _arXiv:2411.13993_.
  + Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. _Journal of Financial Econometrics_, 12(1), 47–88.
  + Kaufmann, E., Cappé, O., & Garivier, A. (2016). On the complexity of best-arm identification in multi-armed bandit models. _JMLR_, 17(1), 1–42.
  + Lattimore, T., & Szepesvári, C. (2019). An information-theoretic approach to minimax regret in partial monitoring. _arXiv:1902.00470_.
  + Wyner, A. D., & Ziv, J. (1973). A theorem on the entropy of certain binary sequences and applications: Part I. _IEEE Trans. Information Theory_, 19(6), 769–772.
  + Zabaljauregui, D., & Campi, L. (2020). Optimal market making under partial information with general intensities. _arXiv:1902.01157_.
]
