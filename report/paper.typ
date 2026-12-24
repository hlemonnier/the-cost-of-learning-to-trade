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
      #alpha.n_total_asset_days Binance UM Asset-Days · #alpha.n_holdout_days\-Day Holdout · C++20 Replay · #front.n_cells\-Cell Frontier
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
  A market maker's passive quotes simultaneously create inventory risk and generate execution feedback. This study determines when paying for execution information is economically optimal—from exact information-theoretic lower bounds and Chebyshev Bellman dynamic programming in hidden-regime markets, through a #bayes.n_regimes_total\-regime Bayes-adaptive phase boundary, to a walk-forward limit-order-book (LOB) backtest across #alpha.n_total_asset_days Binance USDT-M asset-days, with a holdout that no choice had touched. Five quantitative conclusions emerge:

  #enum(
    tight: true,
    spacing: 0.34em,
    [
      *Symmetric adverse-selection models overstate active exploration by 5 to 6$times$.* Under symmetric flow ($rho_t in {-theta, +theta}$), anti-informed counterparties in $H = -1$ create an artificial windfall ($+7.5 times$ spread), inflating `active` $minus$ `noinfo` to #core.sym_002_diff at $(0.65, 0.002)$. Realistic *benign-vs-toxic* flow ($rho_t in {0, +theta}$) contracts this gap *#core.flow_ratio* in simulation (#core.sym_002_diff $->$ #core.bt_002_diff) and #core.flow_ratio_exact in exact values, and removes it at $kappa = 0.02$. Lightweight `belief_ucb` recovers *#core.ucb_pct_65–#core.ucb_pct_35* of active DP's gain under symmetric flow at $kappa = 0.002$, but does worse than not exploring in *#core.n_ucb_worse of #core.n_exact* settings.
    ],
    [
      *Switching-regime bounds, #core.solver_speedup faster solvers, and stress-resilient filtering.* A Mrs. Gerber + mutual-information fixed-point lower bound for the reset switching model equals *#core.tight_min–#core.tight_max* of that model's DP partial-information regret at $theta in {$#core.bounds_theta$}$. Chebyshev-Lobatto belief grids with scalar `noinfo` cut solver runtime *#core.solver_speedup* (#core.solver_ref_time $->$ #core.solver_cheb_time) and RAM *#core.solver_mem_ratio* (#core.solver_ref_ram $->$ #core.solver_cheb_ram) with lower error (#core.solver_cheb_err vs #core.solver_u641_err). A uniform $kappa$-prior adds *#core.stress_gain_lo to #core.stress_gain_hi* to the objective under `fixed_duration` stress and costs about 0.3 when the model is right.
    ],
    [
      *Bayes-adaptive control exhibits a sharp two-condition phase boundary.* Compact `int8` policies (*#bayes.ratio_bayes–#bayes.ratio_nf smaller* than dense `float64` Q-tables) and Rao-Blackwellized evaluation (*#bayes.mc_vr_bw–#bayes.mc_vr_kb variance reduction*) reconcile the baseline at *#bayes.ba_minus_wq* exact DP (*#bayes.hedge_share* hedging, *#bayes.active_share* active learning). Across #bayes.n_regimes_total regimes, Bayes-adaptive planning beats Q-MDP materially only under both an *observability conflict* and *sufficient horizon*—reaching *#bayes.peak_sym_ba_wq* (*#bayes.peak_sym_pct* uncertainty cost recovered) and *#bayes.bt_t30_ba_wq*–*#bayes.bt_t60_ba_wq* (*#bayes.bt_t30_pct* recovered) under benign-toxic toxicity uncertainty. Simulation confirms the second case and puts the first at #bayes.sim.kappa_theta75_k10_T30.mean.
    ],
    [
      *Filtering public order flow loses less than the adaptive baseline because it trades less.* Across the #mkt.n_oos_asset_days\-asset-day crash study (#mkt.oos_span) at #mkt.latency_ms ms and from the back of the queue, the 3-state HMM quoter `M1` makes *#mkt.m1_mean bps/day* against #mkt.b3_mean for adaptive EWMA-CJ (`B3`). It does better on #mkt.n_oos_days/#mkt.n_oos_days days ($p = #mkt.m1_b3_p$), with no better edge per traded dollar (#mkt.m1_cons_edge vs #mkt.b3_cons_edge bps/not). Private fill updates (`M2` $minus$ `M1`) add #mkt.m2_m1_diff #mkt.m2_m1_ci bps/day over the week and #alpha.m2_m1_cons_diff over 32 days, of which #alpha.m2_m1_cons_turnover comes from lower turnover.
    ],
    [
      *Queue position decides the sign of real-market PnL.* Without a rebate, every strategy loses money from the back of the queue. From the front, the alpha strategy `M4` still ends at #alpha.m4_opt_mean bps/day over #alpha.n_oos_days OOS days. The new `M5` quotes the touch only when the fill itself is predicted to pay. It earns *#alpha.m5_opt_mean bps/day* on those days and *#alpha.hold_m5_mean* #alpha.hold_m5_ci on #alpha.n_holdout_days later days that no choice had touched, where `M4` makes #alpha.hold_m4_mean. That gain is #alpha.hold_m5_edge bps per traded dollar, almost all of it on `BTCUSDT`, and it disappears from the back of the queue (#alpha.hold_m5_cons bps/day) or with a maker fee above #alpha.hold_m5_fee bps.
    ],
  )
]

// ============================================================================
// SECTION 1
// ============================================================================
= The Core Desk Question: When Does Execution Feedback Pay for Itself?

In a hidden-regime market with execution-return coupling $rho_t$ (formally specified in `docs/model_spec.md`, with complete proofs in `docs/mathematical_appendix.md`), posting a passive quote creates a dual-control trade-off. When the adverse-selection belief $b_t = Pr(H_t = +1 | cal(I)_t)$ is elevated, immediate expected quote payoff can be negative; yet abstaining from quoting censors private fill observations and delays detecting a transition back to benign flow.

Measuring genuine Value of Information (VOI) requires separating two structural artifacts of standard synthetic benchmarks (`results/core_benchmarks.json`):

1. *Symmetric anti-informed flow vs. realistic benign-vs-toxic flow.* Under symmetric coupling $rho_t in {-theta, +theta}$, the $H_t = -1$ state reverses adverse selection into *favorable* selection ($+sigma theta phi(a_k)$ per fill—at $theta = 0.65$, $7.5 times$ net spread). Any non-exploring baseline (`noinfo`) that temporarily abstains suffers an artificial windfall opportunity cost. Replacing symmetric coupling with realistic *benign-vs-toxic* flow $rho_t in {0, +theta}$—where benign counterparties are uninformed rather than systematically wrong—contracts the paired `active` $minus$ `noinfo` advantage by *#core.flow_ratio* at $(0.65, 0.002)$ and drives it to *zero* at $(0.65, 0.020)$ (Table 1). The first ratio comes from 400 episodes; exact values give #core.flow_ratio_exact.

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

2. *Lightweight exploration heuristics vs. full POMDP DP.* Benchmarking an active POMDP solely against zero-exploration `noinfo` omits inexpensive exploration rules layered directly onto the #core.solver_noinfo_time scalar `noinfo` value table (`src/trade_learning/policies.py`). Across 400 Rao-Blackwellized paired episodes (Table 2), `belief_ucb` ($c = 0.5$), one-step lookahead `voi1`, and `periodic_probe` ($g = 12$) recover the majority of active DP's gain at negligible compute. Full active DP extracts an incremental #core.active_minus_ucb_65 at $(0.65, 0.002)$ by timing probes at favorable public signal $x$ and low $|q|$, whereas `belief_ucb` is nearly indistinguishable from active DP at $(0.35, 0.002)$ (*#core.ucb_pct_35* captured). Both cases have symmetric flow and rare regime switches.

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

*These gains do not extend to other settings.* `verification/exploration_map.py` values each rule exactly on #core.n_exact settings: three $theta$, three $kappa$ and both flow modes. `belief_ucb` does worse than not exploring in #core.n_ucb_worse of them, including every setting at $kappa = 0.10$ or $theta = 0.15$. In the other six, `voi1` is ahead in two and behind in four, but it never costs more than a few hundredths anywhere (worst case #core.voi_worst), so it is the safer default (Table 3).

#qtable(
  caption: [Table 3: Exact Gain over `noinfo` by Flow Mode and Regime ($T = 300, Q_max = 5$, $theta >= 0.35$; shaded rows: `belief_ucb` loses to not exploring).],
  columns: (1.4fr, auto, auto, auto, auto),
  align: (left, left, right, right, right),
  header: ([Flow Coupling Mode], [Regime $(theta, kappa)$], [`active`], [`belief_ucb`], [`voi1`]),
  rows: core.exact_rows.map(r => (
    hl: r.highlight,
    cells: (r.flow, r.regime, r.active, r.ucb, r.voi),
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

By convexity of $V_m (q, x, dot)$ in $b$ and Jensen's inequality conditioned on $F = f$, under symmetric flow active planning weakly dominates the no-information-value recursion $tilde(V)_m$ (which replaces $Psi(B)$ by $Psi(b)$ in continuation while retaining identical economics and online filtering at runtime). Full proofs appear in `docs/mathematical_appendix.md`.

== Solver Efficiency: Chebyshev-Lobatto Grids, Turnpike Compression & Scalar `noinfo`

Uniform belief grids under-resolve the boundary layers near $[kappa, 1 - kappa]$ where convex value curvature concentrates, forcing an expensive `B=1281` override (#core.solver_ref_ram, #core.solver_ref_time) at $(0.65, 0.002)$. Switching to a *Chebyshev-Lobatto* belief grid (`src/trade_learning/control.py`), evaluating conditional fill likelihoods in log-space via `log_ndtr`, adding stationary turnpike horizon compression, and evaluating `noinfo` via exact scalar `both_fill_probability` delivers a *#core.solver_speedup speedup* and *#core.solver_mem_ratio memory reduction* with *lower error* than Uniform `B=641` (Table 4).

#qtable(
  caption: [Table 4: Bellman Solver Efficiency Benchmark ($theta = 0.65, kappa = 0.002, T = 300, Q_max = 5$).],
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

At $theta in {$#core.bounds_theta$}$ (Table 5), this closed-form bound equals *#core.tight_min–#core.tight_max* of the DP partial-information regret of the reset switching model at $X = 0$, for which it is proven. It is not a bound on the regret of the full model with signal and inventory dynamics (`docs/mathematical_appendix.md` §4).

#qtable(
  caption: [Table 5: Non-Asymptotic Switching-Regime Regret Lower Bound vs. Reset-Model DP Regret ($T = 300$).],
  columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, auto),
  align: (right, right, right, right, right, right, right),
  header: ([$theta$], [$kappa$], [Tracking LB], [Trade-off LB], [Combined LB], [Reset-Model DP], [Tightness]),
  rows: core.bounds_rows.map(r => (
    hl: r.highlight,
    cells: (r.theta, r.kappa, r.tracking, r.tradeoff, strong(r.combined), r.dp, strong(r.tight)),
  )),
)

== Variance Reduction & Stress-Resilient Adaptive Filtering

*Rao-Blackwellized evaluation & variance-floored CIs (`environment.py`, `statistics.py`).* Replacing realized step rewards with exact conditional expectations $EE[r_t | q_t, x_t, H_t, a_t]$ removes $cal(F)_t$-adapted return martingale noise $(q_t + Delta q_t^"mkt") sigma Z_t$ without bias, cutting paired `active` $minus$ `noinfo` variance *#core.vr_factor* (*#core.vr_se_factor SE reduction*: #core.vr_raw_se $->$ #core.vr_rb_se at $T = 30, Q_max = 4, N = 2000$, vs #core.vr_cv_factor in variance and #core.vr_cv_se_factor in SE for control variates). Flooring clustered pilot variance at $max(S^2, W) \/ M$ prevents small-sample SE understatement when pilot posteriors concentrate.

*Tempering collapsed pilot posteriors under misspecification (`filtering.py`, `policies.py`).* A 30,000-tick uniform pilot drives log-weights on non-true support points to $-1,531$ through $-3,710$ nats, paralyzing within-episode adaptation when switching accelerates under `fixed_duration` (deterministic 50-period spells). Tempering the pilot prior via a 5% uniform floor (`floor_0.05`) or preserving pilot $theta$-information with a uniform $kappa$-prior (`uniform_kappa`) restores adaptation (Table 6). The uniform $kappa$-prior recovers more (#core.stress_gain_lo to #core.stress_gain_hi), but it costs #core.uk_cost_lo to #core.uk_cost_hi when the model is right. The 5% floor recovers less and costs nothing measurable. Under `state_dependence` at $(0.65, 0.02)$, the sign-weighted public residual separates signal-conditioned toxicity (#core.sd_res_pos at $x = +1$ vs #core.sd_res_neg at $x = -1$), driving the online slope estimator to $hat(gamma) = #core.sd_gamma_hat$ (vs #core.sd_nom_gamma_hat nominally).

#qtable(
  caption: [Table 6: Stress-Resilient Posterior Tempering under `fixed_duration` Misspecification and Nominal Regimes ($N = 400$, RB).],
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

Sweeping #bayes.n_regimes_total regimes across horizon, switching-amplitude, uncertain-$theta$, and `benign_toxic` slices (`results/bayes_adaptive/phase_boundary.csv`, `13×25×25 GH19`) establishes two *necessary conditions* for Bayes-adaptive planning to materially outperform Q-MDP: (i) an *action-dependent observability conflict* across candidate models, and (ii) sufficient *learning-to-exploitation horizon* (Table 7).

#qtable(
  caption: [Table 7: Representative Regimes from the 20-Regime Bayes-Adaptive Phase Boundary (`13×25×25 GH19`).],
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

Where weak $theta$ or fast switching keeps both candidate models quoting (`kappa_theta15_T30`, `bt_baseline_T30`, `bt_high_theta_T30`), Q-MDP lies within *0.07%* of the Bayes-adaptive optimum, so fast posterior-weighted control is enough there. Conversely, under high-$theta$ persistence or realistic `benign_toxic` toxicity uncertainty (`(0.05, 0.002)` vs `(0.75, 0.002)`), Bayes-adaptive control recovers *30%–40%* of total parameter-uncertainty cost (#bayes.bt_t30_ba_wq to #bayes.peak_t60_ba_wq, 8–16$times$ the baseline).

*Independent simulation.* `verification/check_phase_boundary.py` plays both policies on #bayes.sim_n paired trajectories per regime (`phase_boundary_monte_carlo.json`). For `bt_uncertain_theta_T30` it gives #bayes.sim.bt_uncertain_theta_T30.mean #bayes.sim.bt_uncertain_theta_T30.ci, in line with the solver. The two symmetric cases keep their sign, but the coarse grid misses their size by about a quarter: #bayes.sim.kappa_theta75_k10_T30.mean #bayes.sim.kappa_theta75_k10_T30.ci against #bayes.sim.kappa_theta75_k10_T30.dp for `kappa_theta75_k10_T30`, and #bayes.sim.kappa_theta75_k25_T60.mean #bayes.sim.kappa_theta75_k25_T60.ci against #bayes.sim.kappa_theta75_k25_T60.dp for `kappa_theta75_k25_T60`. Differences of $10^(-4)$, such as `kappa_theta15_T30`, are below grid error.

// ============================================================================
// SECTION 4
// ============================================================================
= Real-Market Microstructure Study (Binance Vision L1)

== Data Provenance, Chronological Split & LOB Replay

To evaluate regime filtering and private-vs-public execution feedback under real order-book physics, `src/trade_learning/market/` implements a strictly causal, SHA-256-verified event-driven LOB replay across `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` USDT-M perpetual futures:

- *Flash-crash study (`data.binance.vision`, #mkt.n_binance_asset_days asset-days, `.CHECKSUM` SHA-256 verified):* `bookTicker` + `aggTrades` spanning *Train* (#mkt.train_span: calibrating fill intensity $lambda(delta) = A e^(-kappa delta)$, microprice/OFI alpha, depth-conditioned markouts, a 3-state Bayesian HMM, and `M2`'s private likelihood), *Validation* (#mkt.val_span: selecting a single shared risk aversion $gamma = #mkt.gamma$ on neutral baseline `B3`), and *Strict OOS* (#mkt.oos_span: *#mkt.n_oos_asset_days asset-days / 1.81M 1s steps* covering the Aug 17–18 liquidation crash).
- *Execution model (`replay.py`):* 1s decision cadence, explicit quote/cancel latency $tau_"lat" = #mkt.latency_ms$ ms (exposing resting quotes to toxic pick-off on $(t_k, t_k + tau_"lat"]$), post-only GTX crossing rejection, exchange tick-size rounding, #mkt.order_notional clips, and $|q| <= #mkt.max_clips$ clips.
- *Two queue bounds:* `conservative` joins at the back of the displayed queue, and `optimistic` fills from the front. In both, a print fills at most its own size, so orders fill in parts. When the opposite quote moves through the order's price, the remainder fills. When it only reaches that price, the remainder fills in `conservative` alone.
- *Accounting:* exact pathwise bps waterfall (`Net PnL = Spread Capture + 5s Markout + Residual Inventory Drift − Fees − Liquidation`; max error *#mkt.max_recon_err bps/day*).

*What the replay leaves out.* The loader keeps every best-price change plus the last quote of each 100 ms, so size changes in between are lost. Fills from a crossing quote ignore displayed size, and the strategies' own orders do not move the market. The results therefore apply to orders that are small next to the book.

== Empirical Confirmation of Asymmetric Toxicity ($[0, theta_"toxic"]$)

Train-window calibration contradicts symmetric $plus.minus theta$ adverse selection: real order flow transitions across persistent *Benign*, *Active*, and *Toxic-Sweep* regimes whose mean adverse selection is never negative and jumps *#mkt.as_ratio_min to #mkt.as_ratio_max* between calm and toxic states (Table 8, Figure 1).

#qtable(
  caption: [Table 8: Train-Window Market Microstructure Calibration and 3-State HMM Asymmetric Toxicity (#mkt.train_span).],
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
  [*Figure 1:* OOS realized post-fill markout decay across horizons 0.1s–60s under back-of-queue 50 ms fills (left) and train-calibrated 3-state HMM adverse-selection intensity (right). Mean adverse selection is never negative and jumps #mkt.as_ratio_min–#mkt.as_ratio_max in toxic sweeps, confirming benign-vs-toxic asymmetry rather than symmetric $plus.minus theta$ flow.],
  width: 96%,
)

== Walk-Forward OOS Performance & Paired Statistical Contrasts

Table 9 reports equal-weight 3-asset portfolio performance across the #mkt.n_oos_days strict chronological OOS calendar days (#mkt.oos_span) under conservative back-of-queue fills, #mkt.latency_ms ms latency, #mkt.maker_fee_bps bps maker fee, and #mkt.taker_fee_bps bps taker fee; Table 10 reports paired Newey–West HAC statistical contrasts.

#qtable(
  caption: [Table 9: Strict Walk-Forward OOS Portfolio Performance (3-Asset Equal-Weight, #mkt.oos_span, #mkt.latency_ms ms, Conservative Queue).],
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
  caption: [Table 10: Paired Newey–West HAC Portfolio OOS Contrasts (#mkt.n_oos_days Calendar Days, Conservative Back-of-Queue).],
  columns: (1.9fr, auto, auto, 1.18fr, auto, auto, auto),
  align: (left, right, right, right, right, right, right),
  font-size: 7.5pt,
  header: ([Paired Contrast], [Mean Diff (bps/d)], [HAC SE], [95% HAC CI], [$t_"HAC"$], [$p$ (2-sided)], [Win Rate]),
  rows: mkt.contrast_rows.map(r => (
    hl: r.sig,
    cells: (r.pair, strong(r.diff), r.se, r.ci, r.t, if r.sig { strong(r.p) } else { r.p }, strong(r.win)),
  )),
)

*How to read these losses.* Every strategy loses about 1 bp per traded dollar, so the daily ranking mostly follows turnover: `M1` trades less than `B3`, and not quoting at all would beat both. When every day loses, maximum drawdown is close to the number of days times the mean loss and adds no information about risk. The annualized Sharpe ratio misleads here too: `M1` cuts the daily PnL standard deviation *#mkt.std_ratio* (#mkt.b3_std $->$ #mkt.m1_std bps/day), which makes its negative ratio larger (#mkt.m1_sharpe vs #mkt.b3_sharpe).

#qfig(
  "/results/market/figures/fig2_oos_pnl_waterfall.png",
  [*Figure 2:* Cumulative equal-weight 3-asset OOS net PnL across the Aug 16–22 window including the Aug 17–18 liquidation crash (left) and exact pathwise bps/notional PnL waterfall attribution across spread capture, 5s markout, and residual inventory drift (right).],
  width: 94%,
)

#qfig(
  "/results/market/figures/fig4_hmm_regime_dynamics.png",
  [*Figure 3:* Intraday 3-state Bayesian HMM toxic-regime posterior $Pr("Toxic" | cal(I)_t)$, 10s volatility, and cumulative intraday MTM PnL during the Aug 17 `BTCUSDT` flash crash. `M1` quotes less when the toxic posterior is high.],
  width: 88%,
)

== Queue Position, Latency & Maker-Fee Tiers

1. *Queue position matters at the touch, not away from it.* Moving from the back to the front of the queue improves static touch quoting (`B0`) by *#mkt.qt_b0 bps/not* (#mkt.b0_cons_edge to #mkt.b0_opt_edge). For `B3` and `M1`, which quote deeper, it changes the edge by #mkt.qt_b3 and #mkt.qt_m1 bps/not. This suggests that their orders fill mostly when the price sweeps through them, whatever their rank.
2. *Latency (0–250 ms):* raising quote/cancel latency from 0 to 250 ms raises `M1`'s pick-off fill share from *0.0% to #mkt.m1_l250_pick_pct* (#mkt.m1_l250_pickoffs of #mkt.m1_l250_fills fills) and worsens its daily PnL from #mkt.m1_l0_pnl to #mkt.m1_l250_pnl bps/day (`B3`: #mkt.b3_l0_pnl $->$ #mkt.b3_l250_pnl).
3. *Maker-fee tiers ($-0.5$ to $+2.0$ bps):* with a $-0.5$ bps rebate `M1` still makes #mkt.m1_reb_pnl bps/day (#mkt.m1_reb_edge bps/not). At $+2.0$ bps it makes #mkt.m1_fee2_pnl and `B0` #mkt.b0_fee2_pnl.

#qfig(
  "/results/market/figures/fig3_latency_fee_sensitivity.png",
  [*Figure 4:* Quote/cancel latency half-life across 0–250 ms showing monotonic pick-off share expansion (left) and linear maker-fee sensitivity from VIP rebates ($-0.5$ bps) to taker-like fees ($+2.0$ bps) (right).],
  width: 92%,
)

// ============================================================================
// SECTION 5
// ============================================================================
= C++20 Replay Engine, 32-Day Study, Untouched Holdout & Breakeven Frontier

== Zero-Dependency C++20 LOB Replay & HMM Accelerator

`src/trade_learning/market/_fast_replay.cpp` (wired via `native.py` and `setup.py` with `optional=True` and a pure-Python fallback) implements the index builder, online 3-state HMM filter, built-in `B0..M2` quoting loops, precomputed-quotes kernel, and the reservation-schedule kernel that runs `M3`, `M4` and `M5` in pure ISO C++20 (`<Python.h>` buffer protocol + C++20 STL, Shewchuk exact summation, GIL-released hot loops, `-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic`).

On one cached day, #cpp.day with #cpp.events events, C++20 matches pure Python exactly (max diff #cpp.max_diff) and runs the `B0..M2` ladder *#cpp.speedup* faster, or *#cpp.fast_speedup* without per-fill records (Table 11). Once the data is cached, the complete study of #alpha.n_total_asset_days asset-days with its frontier takes #alpha.elapsed_min on 4 x86-64 cores.

#qtable(
  caption: [Table 11: C++20 vs. Pure-Python Replay on #cpp.day (Median Wall-Clock Times, `results/market/cpp_benchmark.json`).],
  columns: (1.85fr, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right),
  font-size: 7.2pt,
  header: ([Workload], [Py (ms)], [C++ Full], [C++ Fast], [Speedup (Full/Fast)], [Fast Throughput], [Max Diff]),
  rows: cpp.rows.map(r => (
    hl: r.highlight,
    cells: (r.workload, r.py_ms, r.cpp_ms, r.fast_ms, strong(r.speedup), r.peak, r.diff),
  )),
)

== Causal Alpha, Fill-Conditioned Quoting & 32-Day Walk-Forward

`src/trade_learning/market/{alpha,strategies,fill_edge,frontier}.py` runs a contiguous *40-day / 120-asset-day* study (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), then a separate #alpha.n_holdout_days\-day holdout. The 40 days split into *Train* (#alpha.train_span, 6d, fitting all ridge alpha weights, HMM models, `M2`'s private likelihood and `M5`'s fill model) $->$ *Validation* (#alpha.val_span, 2d, freezing $gamma = #alpha.gamma$, `dir_pull_alpha_z` $= #alpha.dir_pull_z$ and `M5`'s `min_edge` $= #alpha.min_edge$ bps) $->$ *OOS* (#alpha.oos_span, *#alpha.n_oos_days calendar days / #alpha.n_oos_asset_days asset-days / 8.29M 1s steps*; max reconciliation error #alpha.max_recon_err bps/day) spanning *Crash* (#alpha.n_crash d), *Trend/Squeeze* (#alpha.n_trend d), and *Calm* (#alpha.n_calm d) regimes.

- *Causal alpha suite (`alpha.py`):* Multi-horizon (1s, 3s, 10s) Cont–Kukanov–Stoikov OFI, signed trade imbalance, bivariate self-exciting Hawkes buy/sell arrival intensity, and cross-asset `BTCUSDT` $->$ `ETHUSDT/SOLUSDT` lead-lag strictly enforcing `btc_ts <= target_ts` (verified via real-tape 12:00 UTC scramble prefix-invariance tests). Before execution, 5s forward returns are predictable on all three assets (Table 12).
- *Alpha strategies (`strategies.py`):* `M3_LeadLagHMM_CJ` adds that alpha to the reservation price of `M1`. `M4_AsymSkewLeadLagHMM_CJ` adds asymmetric one-sided toxic skew and directional pull-back, which removes only the exposed side during sweeps.
- *Fill-conditioned quoting (`fill_edge.py`):* `M3` and `M4` forecast the unconditional price move, but an order fills when the market comes to it. `M5_FillEdge` instead fits the edge of a fill, its spread capture plus the 5 s markout after it, on the touch fills of the Train days under the same queue bound. It quotes a side at the touch when that prediction exceeds `min_edge`, and otherwise only to reduce inventory. Averaged over all Train touch fills, that edge is negative for every asset and both bounds, so the gain can only come from selecting fills.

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

#let ladder(caption, rows) = qtable(
  caption: caption,
  columns: (1.55fr, auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right, right),
  font-size: 7.3pt,
  header: (
    [Strategy], [Back (bps/d)], [HAC SE], [Back (bps/not)],
    [Front (bps/d)], [HAC SE], [Front (bps/not)], [Front 5s Mk],
  ),
  rows: rows.map(r => (
    hl: r.highlight,
    cells: (
      if r.highlight { strong(r.strategy) } else { r.strategy },
      r.cons_mean, r.cons_se, r.cons_edge,
      if r.highlight { strong(r.opt_mean) } else { r.opt_mean },
      r.opt_se,
      if r.highlight { strong(r.opt_edge) } else { r.opt_edge },
      r.opt_mk5s,
    ),
  )),
)

#ladder([Table 13: 32-Day OOS Portfolio Ladder from the Back and the Front of the Queue (50 ms, 0 bps Maker Fee).], alpha.oos_rows)

From the back of the queue, no strategy makes money and `M5` hardly trades. From the front, `M3` and `M4` stay negative (#alpha.m3_opt_mean and #alpha.m4_opt_mean bps/d) and `M5` earns *#alpha.m5_opt_mean bps/d* (#alpha.m5_opt_edge bps/not; Figure 5).

*Trading less is not trading better.* Every step of the ladder improves daily PnL, but most of the back-of-queue gain comes from lower turnover. Table 14 gives the turnover effect at the old edge per dollar, then the edge effect at the new turnover. The alpha in `M3` and `M4` improves the edge of front-of-queue fills and does nothing measurable for back-of-queue fills. `M5` gains mostly by trading more where fills pay. Private feedback helps under both bounds: `M2` $minus$ `M1` is #alpha.m2_m1_cons_diff bps/d ($t = #alpha.m2_m1_cons_t, p = #alpha.m2_m1_cons_p$, #alpha.m2_m1_cons_win days won) from the back and #alpha.m2_m1_opt_diff from the front, mostly because `M2` quotes less.

#qtable(
  caption: [Table 14: Paired 32-Day OOS Contrasts Split into Turnover and Edge Effects (bps/day).],
  columns: (1.2fr, auto, auto, auto, auto, auto),
  align: (left, left, right, right, right, right),
  font-size: 7.3pt,
  header: ([Paired Contrast], [Queue], [Mean Diff], [$t_"HAC"$], [From Turnover], [From Edge]),
  rows: alpha.split_rows.map(r => (
    hl: r.highlight,
    cells: (r.pair, r.queue, strong(r.diff), r.t, r.turnover, r.edge),
  )),
)

#qfig(
  "/results/market/figures/fig5_multi_regime_alpha.png",
  [*Figure 5:* 32-day multi-regime OOS cumulative PnL from the back (A) and the front (B) of the queue at 50 ms / 0 bps fee, regime-stratified daily back-of-queue PnL with 95% HAC CIs across Crash, Trend/Squeeze, and Calm days (C), and standalone causal 5s OOS predictive IC across assets (D).],
  width: 75%,
)

== Untouched #alpha.n_holdout_days\-Day Holdout

The 32 OOS days had already been studied when `M5` was designed. To test it on data that no choice had touched, the frozen study was run once on a holdout fixed in advance: every sixth day from #alpha.holdout_span, with every model and threshold unchanged since August 2023 (Table 15, `results/market/holdout_daily.csv`).

#ladder([Table 15: #alpha.n_holdout_days\-Day Holdout, Everything Frozen (50 ms, 0 bps Maker Fee).], alpha.holdout_rows)

- *The front-of-queue result holds.* `M5` earns *#alpha.hold_m5_mean bps/day* (95% HAC CI #alpha.hold_m5_ci, #alpha.hold_m5_up days positive) and beats `M4` by #alpha.hold_m5_m4_diff ($t = #alpha.hold_m5_m4_t$).
- *It is mostly a `BTCUSDT` result:* #alpha.hold_m5_btc on `BTCUSDT`, #alpha.hold_m5_eth on `ETHUSDT` and #alpha.hold_m5_sol bps/day on `SOLUSDT`.
- *It depends on queue priority and on fees.* From the back of the queue `M5` makes #alpha.hold_m5_cons bps/day. From the front, its edge is #alpha.hold_m5_edge bps per dollar on about \$#alpha.hold_m5_turnover traded per asset-day, so a maker fee above #alpha.hold_m5_fee bps removes it.
- *Private feedback still helps slightly:* `M2` $minus$ `M1` is #alpha.hold_m2_m1_diff bps/day ($p = #alpha.hold_m2_m1_p$) from the back of the queue, again mostly from lower turnover.

These days are now used. A further change to `M5` needs new ones.

== #front.n_cells\-Cell Breakeven Frontier & Component Attribution Bridge

The frontier replays `latency_ms` $in {0, 5, 10, 20, 50, 100}$ $times$ `{conservative, optimistic}` $times$ `{B3, M1, M3, M4, M5}` on the 32 OOS days, #front.n_replays portfolio replays in all. Shifting each by `maker_fee_bps` $in {-1.0, -0.5, 0.0, +1.0}$ gives *#front.n_cells cells* (*#front.n_positive/#front.n_cells positive*, strictly decreasing in maker fee but not monotonic in latency, `results/market/breakeven_frontier.json`; Table 16 & Figure 6). Without a rebate only #front.n_positive_free cells are positive: `M5` from the front of the queue, at each latency.

#qtable(
  caption: [Table 16: Component Attribution Bridge from Baseline `B3` to Positive OOS Edge (32 OOS Days, `breakeven_frontier.json`).],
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
  - *Back of the queue:* `M4` needs the best case of the grid, 0 ms latency and a $-1.0$ bps rebate, to reach *#front.m4_cons_best_edge bps/not* (#front.m4_cons_best_pnl bps/d).
  - *Front of the queue:* this is an upper bound, because a live order joins behind the volume already displayed. `M4` stays just below zero without a rebate at every latency (#front.m4_front_lo to #front.m4_front_hi bps/not). `M5` stays above it (*#front.m5_front_lo to #front.m5_front_hi bps/not*).
  - *The value of priority depends on the strategy:* at 50 ms it is worth #front.priority_m4 bps/not to `M4` and #front.priority_m1 to `M1`, so there is no single queue tax.
]

#qfig(
  "/results/market/figures/fig6_breakeven_frontier.png",
  [*Figure 6:* Breakeven frontier from the front of the queue for `M4` (A) and `M5` (B), edge against latency across strategies (C), and the component attribution bridge from baseline `B3` to positive edge (D).],
  width: 81%,
)

// ============================================================================
// SECTION 6
// ============================================================================
= Desk Conclusion: Private Feedback, Causal Alpha & Queue Priority

- *Queue position comes first.* On these three perpetuals, passive quoting from the back of the queue lost money for every strategy tested, on both sets of 32 days. No signal tested here changed that. The best response was to stop quoting.
- *With front-of-queue priority, conditioning on the fill turns the portfolio positive.* Return forecasts with an IC of 0.15 to 0.20 leave `M4` just below breakeven over the three assets, although it is positive on `BTCUSDT` alone. `M5` predicts the value of the fill itself and stays positive on the untouched holdout, by #alpha.hold_m5_fee bps per traded dollar. Whether a live order can earn that depends on how close to the front it gets, which public data cannot show.
- *Private execution feedback has a small positive value.* With a likelihood fitted on its own fills, `M2` improves on `M1` over the 7-day window, the 32 OOS days and the holdout. It gains mainly by quoting less, and it still loses money overall. Public data keeps arriving while the quoter abstains, which avoids the self-censoring trap of the synthetic model.
- *Not tested here:* the theory and the Bayes-adaptive solver suggest that private feedback should matter more where public data is poor, such as OTC/RFQ venues, dark pools, or thin books. This study has no data from such venues.

#block(breakable: false, above: 0.70em)[
  #set text(size: 7.85pt, fill: slate)
  *Revision note (24 December 2026).* The fill model was wrong, and correcting it reverses the main market result. Once an order's turn had come, the replay let any trade fill all of it, so a print of 0.001 BTC could fill an order of 0.25 BTC. A print now fills at most its own size. On the same 32 days, `M4` from the front of the queue goes from +314.61 to #alpha.m4_opt_mean bps/day and `M3` from +192.06 to #alpha.m3_opt_mean. The claims that both cross breakeven without a rebate, and that the back of the queue costs a fixed 1.41 bps/not, are withdrawn. `M2` is recalibrated on its own Train fills, and its gain over `M1` from the back of the queue goes from $-1.98$ to #alpha.m2_m1_cons_diff bps/day. The Tardis L2 results used the previous fill model and are removed until they are rerun. `M5`, the holdout, the turnover split and Table 3 are new.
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
