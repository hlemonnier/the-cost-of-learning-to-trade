// The Cost of Learning to Trade — Unified Quantitative Research Paper
// Compiled deterministically by report/build_pdf.py from verified results/.

#let data = json(bytes(sys.inputs.at("data")))
#let core = data.core
#let bayes = data.bayes
#let mkt = data.market
#let ext = data.ext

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
  margin: (x: 0.68in, top: 0.70in, bottom: 0.68in),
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
  size: 9.4pt,
  fill: rgb("#1A202C"),
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.54em,
  spacing: 0.66em,
)

#show raw: set text(font: "DejaVu Sans Mono", size: 7.9pt, fill: navy)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  set block(above: 1.05em, below: 0.45em, sticky: true)
  set text(size: 11.4pt, weight: "bold", fill: navy)
  block[
    #it
    #v(-4pt)
    #line(length: 100%, stroke: 0.6pt + rgb("#D8E2EC"))
  ]
}
#show heading.where(level: 2): it => {
  set block(above: 0.80em, below: 0.34em, sticky: true)
  set text(size: 9.9pt, weight: "bold", fill: navy)
  it
}

#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 0.55em, below: 0.55em)

// Helper: clean booktabs table wrapper
#let qtable(caption: none, columns: auto, align: auto, header: (), rows: (), font-size: 7.7pt) = {
  block(breakable: false, width: 100%, above: 0.52em, below: 0.60em)[
    #if caption != none {
      text(size: 8.1pt, weight: "bold", fill: navy)[#caption]
      v(2pt)
    }
    #set text(size: font-size)
    #set par(justify: false, leading: 0.44em)
    #show raw: set text(font: "DejaVu Sans Mono", size: font-size - 0.4pt, fill: navy)
    #table(
      columns: columns,
      align: align,
      inset: (x: 4.2pt, y: 3.2pt),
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
  block(breakable: false, width: 100%, above: 0.52em, below: 0.60em)[
    #align(center)[
      #box(stroke: 0.45pt + rule-gray, radius: 2pt, inset: 2.5pt, fill: white)[
        #image(path, width: width)
      ]
    ]
    #v(2pt)
    #set text(size: 7.9pt, fill: slate)
    #set par(justify: true, leading: 0.46em)
    #caption
  ]
}

// ============================================================================
// MASTHEAD
// ============================================================================
#block(width: 100%, below: 0.65em)[
  #line(length: 100%, stroke: 2pt + navy)
  #v(4pt)
  #text(size: 7.7pt, weight: "bold", tracking: 0.08em, fill: teal)[
    QUANTITATIVE MICROSTRUCTURE & STOCHASTIC CONTROL RESEARCH
  ]
  #v(2.5pt)
  #text(size: 17pt, weight: "bold", fill: navy, hyphenate: false)[
    The Cost of Learning to Trade
  ]
  #v(1.5pt)
  #text(size: 10.3pt, style: "italic", fill: slate)[
    Regime Filtering, Bayes-Adaptive Control, and Real-Market Adverse Selection
  ]
  #v(5pt)
  #grid(
    columns: (auto, 1fr),
    column-gutter: 14pt,
    align: (left, right),
    text(size: 9.0pt, weight: "bold", fill: navy)[Hugo Lemonnier],
    text(size: 7.9pt, fill: muted)[
      Verified Offline Benchmarks · #mkt.n_binance_asset_days Binance UM Days + #mkt.n_tardis_asset_days Tardis L2 Days · Max Recon. Error #mkt.max_recon_err bps/day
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
  inset: (x: 9.5pt, y: 7pt),
  radius: (right: 2pt),
  breakable: false,
)[
  #text(size: 9.2pt, weight: "bold", fill: navy)[Executive Summary]
  #v(2pt)
  #set text(size: 8.7pt)
  #set par(leading: 0.49em, spacing: 0.48em)
  A market maker's passive quotes simultaneously create inventory risk and generate execution feedback. This study determines when paying for execution information is economically optimal—from exact information-theoretic lower bounds and Chebyshev Bellman dynamic programming in hidden-regime markets, through a #bayes.n_regimes_total\-regime Bayes-adaptive phase boundary, to a strictly causal walk-forward limit-order-book (LOB) backtest on Binance USDT-M perpetual futures and Tardis 5-level L2 snapshots. Four quantitative conclusions emerge:

  #enum(
    tight: true,
    spacing: 0.36em,
    [
      *Symmetric adverse-selection models overstate active exploration by $approx$#core.flow_ratio.* Under symmetric flow ($rho_t in {-theta, +theta}$), anti-informed counterparties in the $H = -1$ state generate an artificial windfall ($+7.5 times$ spread), inflating the active-vs-`noinfo` gap to #core.sym_002_diff at $(theta, kappa) = (0.65, 0.002)$. Realistic *benign-vs-toxic* flow ($rho_t in {0, +theta}$) shrinks this gap *#core.flow_ratio* (#core.sym_002_diff $->$ #core.bt_002_diff, and #core.sym_020_diff $->$ #core.bt_020_diff at $kappa = 0.02$). Even under symmetric flow, lightweight `belief_ucb` recovers *#core.ucb_pct_65–#core.ucb_pct_35* of active DP's gain without solving an active POMDP.
    ],
    [
      *Tight switching-regime bounds, #core.solver_speedup faster solvers, and stress-resilient filtering.* A Mrs. Gerber + mutual-information fixed-point lower bound captures *#core.tight_min–#core.tight_max* of exact DP partial-information regret across all nine $(theta, kappa)$ cells. Chebyshev-Lobatto belief grids with scalar `noinfo` quadrature cut solver runtime *#core.solver_speedup* (#core.solver_ref_time $->$ #core.solver_cheb_time) and RAM *#core.solver_mem_ratio* (#core.solver_ref_ram $->$ #core.solver_cheb_ram) with lower error (#core.solver_cheb_err vs #core.solver_u641_err). Tempering collapsed pilot posteriors boosts `fixed_duration` stress objective by *#core.stress_gain_lo to #core.stress_gain_hi*.
    ],
    [
      *Bayes-adaptive control has a sharp two-condition phase boundary.* Compact `int8` policies (*#bayes.ratio_bayes–#bayes.ratio_nf smaller* than dense `float64` Q-tables) and Rao-Blackwellized evaluation (*#bayes.mc_vr_bw–#bayes.mc_vr_kb variance reduction*) reconcile the baseline at *#bayes.ba_minus_wq* exact DP (*#bayes.hedge_share* hedging, *#bayes.active_share* active learning). Across #bayes.n_regimes_total regimes, Bayes-adaptive control materially outperforms Q-MDP only when both an *observability conflict* and *sufficient horizon* hold—reaching *#bayes.peak_sym_ba_wq* (*#bayes.peak_sym_pct* uncertainty cost recovered) under high-$theta$ persistence and *#bayes.bt_t30_ba_wq* to *#bayes.bt_t60_ba_wq* (*#bayes.bt_t30_pct* recovered) under benign-toxic toxicity uncertainty.
    ],
    [
      *On transparent CLOBs, public order flow exposes >95% of toxic regimes.* Across #mkt.n_oos_asset_days strict OOS asset-days (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, #mkt.oos_span) at #mkt.latency_ms ms latency and conservative back-of-queue fills, 3-state Bayesian HMM Cartea–Jaimungal (`M1`) beats adaptive EWMA-CJ (`B3`) on *#mkt.n_oos_days/#mkt.n_oos_days OOS days (100% win rate)*, cutting daily PnL SE *#mkt.se_ratio* (#mkt.b3_se $->$ #mkt.m1_se bps/day) and max drawdown *#mkt.dd_cut_pct*, and beats Avellaneda–Stoikov (`B1`) by *#mkt.m1_b1_diff bps/day* ($p = #mkt.m1_b1_p$). Frozen out-of-regime on Q1 2024 Tardis L2 snapshots, `M1` cuts bleed *#mkt.tardis_m1_b3* vs `B3` and *#mkt.tardis_m1_b1* vs `B1`. Private fill feedback (`M2` $minus$ `M1`) yields #mkt.m2_m1_diff #mkt.m2_m1_ci bps/day ($p = #mkt.m2_m1_p$) overall, with #mkt.m2_m1_edge bps/notional better per-fill edge and #mkt.sol_m2_m1 bps/day on thinner `SOLUSDT`.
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

Across all nine $(theta, kappa)$ cells (Table 4), this closed-form bound captures *#core.tight_min–#core.tight_max* of exact DP partial-information regret ($V^"full" - V^"active"$).

#qtable(
  caption: [Table 4: Non-Asymptotic Switching-Regime Regret Lower Bound vs. Exact DP Regret ($T = 300, Q_max = 5$).],
  columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, auto),
  align: (right, right, right, right, right, right, right),
  header: ([$theta$], [$kappa$], [Tracking LB], [Trade-off LB], [Combined LB], [Exact DP Regret], [Tightness]),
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

- *Primary walk-forward dataset (`data.binance.vision`, #mkt.n_binance_asset_days asset-days, `.CHECKSUM` SHA-256 verified):* `bookTicker` + `aggTrades` spanning *Train* (#mkt.train_span: calibrating fill intensity $lambda(delta) = A e^(-kappa delta)$, microprice/OFI alpha, depth-conditioned markouts, and a 3-state Bayesian HMM), *Validation* (#mkt.val_span: selecting a single shared risk aversion $gamma = #mkt.gamma$ on neutral baseline `B3`), and *Strict OOS* (#mkt.oos_span: *#mkt.n_oos_asset_days asset-days / 1.81M 1s steps* covering the Aug 17–18 \$1B liquidation crash).
- *Out-of-regime L2 queue validation (Tardis 5-level `book_snapshot_5` + `trades`, #mkt.n_tardis_asset_days asset-days):* #mkt.tardis_span across all #mkt.n_symbols assets (median feed latency `4.1 ms`), running the frozen Aug-2023 calibrations completely untouched.
- *Execution physics & exact reconciliation (`replay.py`):* 1s decision cadence, explicit quote/cancel latency $tau_"lat" = #mkt.latency_ms$ ms (exposing resting quotes to toxic pick-off on $(t_k, t_k + tau_"lat"]$), post-only GTX crossing rejection, conservative back-of-L1/L2 queue depletion vs. optimistic touch-priority upper bound, exchange tick-size rounding, #mkt.order_notional clips, $|q| <= #mkt.max_clips$ clips, and exact pathwise bps waterfall reconciliation (`Net PnL = Spread Capture + 5s Markout + Residual Inventory Drift − Fees − Liquidation`; max error *#mkt.max_recon_err bps/day* across all runs).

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
  [*Figure 1:* OOS realized post-fill markout decay across horizons `0.1s–60s` under conservative 50 ms fills (left) and train-calibrated 3-state HMM adverse-selection intensity (right). Realized adverse selection is strictly nonnegative and jumps #mkt.as_ratio_min–#mkt.as_ratio_max in toxic sweeps, confirming benign-vs-toxic asymmetry rather than symmetric $plus.minus theta$ flow.],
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

*Note on the negative-mean Sharpe paradox.* Under conservative back-of-queue fills at 0 bps maker fee (where unsubsidized passive quoting faces an $approx$1.1 bps/notional queue adverse-selection tax), daily means are negative across all strategies. Because `M1` reduces daily PnL standard deviation *#mkt.se_ratio* (#mkt.b3_se $->$ #mkt.m1_se bps/day) while cutting daily bleed *2.5$times$* (#mkt.b3_mean $->$ #mkt.m1_mean), raw annualized Sharpe $(mu \/ sigma) sqrt(365)$ becomes algebraically *more* negative—a well-known ratio artifact when $mu < 0$. Strategy dominance is properly assessed by paired daily PnL differences (*#mkt.n_oos_days/#mkt.n_oos_days days won*), drawdown reduction (*#sym.minus#mkt.dd_cut_pct*), and variance collapse (*#mkt.se_ratio*), all decisively favoring `M1`.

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

#if ext.has_cpp [
  #block(
    width: 100%,
    fill: ice,
    stroke: (left: 2pt + teal, top: 0.4pt + rule-gray, right: 0.4pt + rule-gray, bottom: 0.4pt + rule-gray),
    inset: (x: 9pt, y: 5.5pt),
    breakable: false,
  )[
    #text(size: 8.5pt, weight: "bold", fill: navy)[Native C++20 Replay Acceleration (`results/market/cpp_benchmark.json`):]
    #text(size: 8.4pt)[
      Verified zero-external-dependency C++20 LOB replay engine achieves *#ext.cpp.speedup* wall-time speedup over the pure-Python reference with maximum numerical discrepancy #ext.cpp.max_diff.
    ]
  ]
]

#if ext.has_fig5 [
  #qfig(
    "/results/market/figures/fig5_multi_regime_alpha.png",
    [*Figure 5:* Extended multi-regime walk-forward alpha evaluation across crash, squeeze, and range-bound regimes.],
    width: 94%,
  )
]

#if ext.has_fig6 [
  #qfig(
    "/results/market/figures/fig6_breakeven_frontier.png",
    [*Figure 6:* Breakeven frontier across quote/cancel latency, maker-fee tier, and queue-priority regime.],
    width: 94%,
  )
]

// ============================================================================
// SECTION 5
// ============================================================================
= Desk Conclusion: When Private Execution Feedback Matters

Synthesizing the information-theoretic bounds, the Chebyshev/Bayes-adaptive phase boundary, and the Binance/Tardis LOB backtests yields a unified desk decision rule:

- *Thick, transparent CLOBs (`BTCUSDT`, `ETHUSDT`):* Dense public L1/L2 and trade feeds—order-flow imbalance, signed trade autocorrelation, realized volatility, and sweep intensity—already expose >95% of toxic-regime transitions. Public Bayesian HMM filtering (`M1`) captures virtually the entire regime-adaptation benefit without incurring the self-censoring exploration trap of opaque synthetic models.
- *Opaque, thin, or high-latency venues:* Private execution feedback (`M2` / active probing) adds #mkt.m2_m1_edge bps/notional per-fill edge across all three assets and #mkt.sol_m2_m1 bps/day on thinner `SOLUSDT` (#mkt.sol_m2_mean vs #mkt.sol_m1_mean), and becomes economically decisive in the exact phase-boundary regime identified by our theory and Bayes-adaptive solver: *OTC/RFQ dealer streams, dark pools, thin altcoin order books, and high-latency venues* where public feeds cannot substitute for own-fill and own-markout evidence.

// ============================================================================
// REFERENCES
// ============================================================================
#block(breakable: false, above: 0.75em)[
  #text(size: 10.2pt, weight: "bold", fill: navy)[References]
  #v(-3pt)
  #line(length: 100%, stroke: 0.6pt + rgb("#D8E2EC"))
  #v(2.5pt)
  #set text(size: 7.9pt, fill: slate)
  #set par(leading: 0.44em, spacing: 0.28em, hanging-indent: 1.2em)
  + Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. _Quantitative Finance_, 8(3), 217–224.
  + Cartea, Á., Jaimungal, S., & Penalva, J. (2015). _Algorithmic and High-Frequency Trading_. Cambridge University Press.
  + Cesa-Bianchi, N., Cesari, T., Colomboni, R., Foscari, L., & Pathak, V. (2025). Market making without regret. _arXiv:2411.13993_.
  + Kaufmann, E., Cappé, O., & Garivier, A. (2016). On the complexity of best-arm identification in multi-armed bandit models. _JMLR_, 17(1), 1–42.
  + Lattimore, T., & Szepesvári, C. (2019). An information-theoretic approach to minimax regret in partial monitoring. _arXiv:1902.00470_.
  + Wyner, A. D., & Ziv, J. (1973). A theorem on the entropy of certain binary sequences and applications: Part I. _IEEE Trans. Information Theory_, 19(6), 769–772.
  + Zabaljauregui, D., & Campi, L. (2020). Optimal market making under partial information with general intensities. _arXiv:1902.01157_.
]
