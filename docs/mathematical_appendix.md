# Mathematical Appendix: Filtering, Control, and Information-Theoretic Bounds

Exact derivations accompanying [docs/model_spec.md](model_spec.md) and [report/RESEARCH_REPORT.md](../report/RESEARCH_REPORT.md). All constants and integrals are implemented in `src/trade_learning/theory.py` and independently verified by `verification/verify_theory.py` and `tests/test_core_upgrades.py`.

---

## 1. Selected-Feedback Observation Law and Sign Invariance

Write $\mu = 0.03$, $\sigma = 0.30$, $d_k = h + k\Delta$ ($h = \Delta = 0.025$), passive fee $c_P = 0.001$, taker fee $c_T = 0.002$, and liquidation cost per unit $\ell = h + c_T = 0.027$. For a submitted passive side $s \in \{+1, -1\}$ at depth $k_s \in \{0, 1\}$, define

$$
a_{s, k_s}(x) = \Phi^{-1}\!\big(g(-0.3 - 0.7 k_s - 0.2 s x)\big), \qquad z = \frac{r - \mu x}{\sigma},
$$

where $g(u) = (1 + e^{-u})^{-1}$ and $\Phi, \phi$ denote the standard normal CDF and PDF. Mapping the observed return $r$ to $z$ uses only public parameters and reveals no innovation before the action is taken.

Under hidden regime $H_t = h_0 \in \{-1, +1\}$ and execution-return coupling $\rho_t = h_0 \theta$ ($\theta \in (0, 1)$), the conditional probability that side $s$ fills given $(z, x, h_0)$ is

$$
c_{h_0, s}(z, x) = \Phi\!\left(\frac{a_{s, k_s}(x) - h_0 \theta s z}{\sqrt{1 - \theta^2}}\right).
\tag{1}
$$

Because side-specific primitive noises $U_{t, +1}, U_{t, -1}$ are independent **conditional on both $(z, h_0)$**, the joint density of the public return and selected fill vector $f = (f_s)_{s \in S(a)}$ factorizes across submitted sides $S(a)$:

$$
L_{h_0}(r, f \mid x, a) = \frac{\phi(z)}{\sigma} \prod_{s \in S(a)} c_{h_0, s}(z, x)^{f_s} \big(1 - c_{h_0, s}(z, x)\big)^{1 - f_s}.
\tag{2}
$$

At pre-decision belief $b = \Pr(H_t = +1 \mid \mathcal{I}_t)$, the observable density is the regime mixture $(1 - b) L_- + b L_+$; the mixture sits **outside** the product. Letting $\ell_\pm$ denote the product in (2) without $\phi(z)/\sigma$, the measurement posterior $B$ and next-period predictive belief $b_{\mathrm{next}}$ are

$$
B(b, z, f, a, x) = \frac{b \ell_+}{(1 - b)\ell_- + b \ell_+}, \qquad b_{\mathrm{next}} = \Psi(B) := \kappa + (1 - 2\kappa) B.
\tag{3}
$$

Abstention and market orders have $S(a) = \varnothing$, so $\ell_+ = \ell_- = 1$, $B = b$, and only Markov prediction toward $\tfrac{1}{2}$ occurs. Submitted non-fills ($f_s = 0$) carry genuine likelihood evidence via $1 - c_{h_0, s}(z, x)$, whereas unsubmitted sides contribute nothing. Numerically, $\log c_{h_0, s}$ and $\log(1 - c_{h_0, s})$ are evaluated directly via $\log \Phi(\pm v)$ and combined with log-sum-exp to prevent tail underflow; boundary beliefs $b \in \{0, 1\}$ map to $\kappa, 1 - \kappa$ after prediction.

### 1.1 Proposition 1 (Contemporaneous Fill-Vector Sign Invariance)

*Under the symmetric model $\rho_t = H_t \theta$ at fixed $\theta$, the marginal law of the entire contemporaneous selected fill vector $F = (F_s)_{s \in S(a)}$ is identical under $H = +1$ and $H = -1$, for every state $x \in \{-1, 0, 1\}$ and every action $a \in \mathcal{A}$ (including asymmetric two-sided depths):*

$$
\Pr_+(F = f \mid x, a) = \int_{-\infty}^{\infty} \phi(z)\, \ell_+(z, f)\, dz = \int_{-\infty}^{\infty} \phi(z)\, \ell_-(-z, f)\, dz = \Pr_-(F = f \mid x, a).
\tag{4}
$$

*Proof.* By (1)–(2), replacing $(h_0, z)$ by $(-h_0, -z)$ leaves $h_0 \theta s z$ unchanged, so $\ell_+(z, f) = \ell_-(-z, f)$ pointwise. Since $\phi(z) = \phi(-z)$, the change of variables $z \mapsto -z$ establishes (4). $\square$

**Consequences.** Neither public returns $R_t$ alone nor the selected fill vector $F_t$ alone identifies the sign regime $H_t$ at fixed $\theta$. In particular, taking expectations over $Z$ conditional on $(F = f, x, a)$ yields the martingale identity

$$
\mathbb{E}\!\left[B(b, Z, F, a, x) \mid F = f, x, a\right] = b.
\tag{5}
$$

Identification of the current sign arises exclusively from the **joint return–fill observation**, including submitted non-fills. (By contrast, unconditional bid and ask latent scores have covariance $-\theta^2$, so two-sided fills can inform the *magnitude* $\theta$ when unknown, though not the sign $H_t$.)

### 1.2 Joint Filtering over Unknown Parameter Support

Let candidate parameter pairs $\{(\theta_j, \kappa_j)\}_{j=1}^J$ carry posterior weights $w_j$ and conditional regime beliefs $b_j$. Writing $m_j = (1 - b_j)\ell_{j,-} + b_j \ell_{j,+}$, Bayes' rule yields the exact sufficient update

$$
w_j^+ = \frac{w_j m_j}{\sum_{i=1}^J w_i m_i}, \qquad b_j^+ = \frac{b_j \ell_{j,+}}{m_j}, \qquad b_{j,\mathrm{next}} = \kappa_j + (1 - 2\kappa_j) b_j^+.
\tag{6}
$$

Because any admissible policy selects $A_t$ using only the public filtration $\mathcal{I}_t$ (plus independent private randomness), its action probability $\pi(A_t \mid \mathcal{I}_t)$ is common to every model $j$ and cancels exactly from the likelihood ratio in (6); no importance weighting is needed.

---

## 2. Marked-Wealth Identity, Bellman Control, and Value of Information

Define marked wealth $W_t = C_t + Q_t P_t$. For passive actions let $\Delta q_t = \sum_{s \in S(A_t)} s f_{t,s}$ and immediate midpoint-relative execution cash gain $G_t = \sum_{s \in S(A_t)} (d_{k_s} - c_P) f_{t,s}$. For a market order in direction $s$, $\Delta q_t = s$ and $G_t = -\ell$; for abstention, $\Delta q_t = G_t = 0$. The cash and inventory ledgers satisfy the exact pathwise identity

$$
W_{t+1} - W_t = G_t + (Q_t + \Delta q_t) R_t = G_t + Q_{t+1} R_t,
\tag{7}
$$

and hence terminal net PnL and penalized objective are

$$
\Pi_T = \sum_{t=0}^{T-1} (G_t + Q_{t+1} R_t) - \ell |Q_T|, \qquad J(\pi) = \mathbb{E}_\pi\!\left[\Pi_T - \lambda \sum_{t=0}^{T-1} Q_t^2\right].
\tag{8}
$$

Decomposing exposure returns pathwise yields

$$
Q_{t+1} R_t = \mu X_t Q_{t+1} + \sigma Z_t Q_t + \sigma Z_t \Delta q_t^{\mathrm{mkt}} + \sigma Z_t \Delta q_t^{\mathrm{pass}}.
\tag{9}
$$

The middle two terms are $\mathcal{F}_t$-adapted martingale increments with zero conditional expectation (the exact property exploited by Rao-Blackwellized evaluation in `src/trade_learning/environment.py`), whereas passive execution selection $\sigma Z_t \Delta q_t^{\mathrm{pass}}$ generally has nonzero mean.

### 2.1 Closed-Form Immediate Expected Reward

With $V_s = \rho s Z + \sqrt{1 - \rho^2}\, U_s$ and $(Z, V_s)$ jointly standard normal with correlation $\rho s$, Gaussian conditional expectation gives $\mathbb{E}[Z \mid V_s] = \rho s V_s$ and therefore

$$
\mathbb{E}[Z F_s \mid \rho, x, a] = \rho s \int_{-\infty}^{a_{s, k_s}(x)} v \phi(v)\, dv = -\rho s \phi\big(a_{s, k_s}(x)\big).
\tag{10}
$$

Under symmetric flow ($\rho_t = H_t \theta$, $\mathbb{E}[\rho_t \mid b] = (2b - 1)\theta$), the expected one-period increment less pre-decision risk charge for a passive action $a \in \mathcal{A}_P$ is

$$
\bar{r}(q, x, b, a) = -\lambda q^2 + q \mu x + \sum_{s \in S(a)} \Big[p_{s, k_s}(x)\big(d_{k_s} - c_P + s \mu x\big) - \sigma \theta (2b - 1)\, \phi\big(a_{s, k_s}(x)\big)\Big].
\tag{11}
$$

Under the asymmetric benign–toxic flow mode ($\rho_t \in \{0, +\theta\}$, $\mathbb{E}[\rho_t \mid b] = b\theta$), the adverse-selection factor $(2b - 1)$ in (11) becomes $b$, removing the artificial favorable-selection windfall at $H_t = -1$. For a market action in direction $s$, $\bar{r}(q, x, b, a) = -\lambda q^2 + (q + s)\mu x - \ell$.

### 2.2 Exact Finite-Horizon Bellman Recursion and Value of Information

By translation invariance in $(C_t, P_t)$ and absence of cash constraints, $(m, q, x, b)$ is a sufficient decision state for known $(\theta, \kappa)$, where $m \in \{0, \ldots, T\}$ is remaining periods. Writing $\bar{\ell}_b = (1 - b)\ell_- + b\ell_+$ and $q' = q + \Delta q(a, f)$:

$$
V_0(q, x, b) = -\ell |q|,
$$

$$
V_m(q, x, b) = \max_{a \in \mathcal{A}(q)} \left\{ \bar{r}(q, x, b, a) + \int_{-\infty}^{\infty} \phi(z) \sum_{f} \bar{\ell}_b(z, f) \sum_{x'} K_{x x'} V_{m-1}\!\big(q', x', \Psi(B)\big)\, dz \right\}.
\tag{12}
$$

The privileged full-information benchmark $U_m(q, x, H)$ observes current $H_t$ (not future states or innovations) with identical boundary, actions, and rewards, transitioning via $\sum_{H'} T_\kappa(H, H') U_{m-1}(q', x', H')$.

The matched **no-information-value (`noinfo`) planning recursion** $\widetilde{V}_m$ retains identical economics, admissibility, and realized fill transitions $q'$, replacing only $\Psi(B)$ by $\Psi(b)$ in (12).

### 2.3 Proposition 2 (Convexity and Nonnegative Value of Information)

*For every $m \ge 0$ and $(q, x)$, $b \mapsto V_m(q, x, b)$ is convex on $[0, 1]$. Under symmetric flow it also satisfies $V_m(q, x, b) \ge \widetilde{V}_m(q, x, b)$.*

*Proof.* Every fixed history-dependent policy $\pi$ has expected objective $J_m^\pi(q, x, b) = (1 - b) J_m^\pi(q, x, H=-1) + b J_m^\pi(q, x, H=+1)$, which is affine in $b$. Taking the pointwise supremum over all admissible policies establishes convexity of $V_m(q, x, \cdot)$.

For dominance under symmetric flow, induct on $m$ (with $V_0 = \widetilde{V}_0$). Under Proposition 1 and (5), $\mathbb{E}[\Psi(B) \mid F = f, x, a] = \Psi(\mathbb{E}[B \mid F = f, x, a]) = \Psi(b)$ for every fill realization $f$. By convexity of $V_{m-1}(q', x', \cdot)$ and Jensen's inequality conditional on $F = f$,

$$
\mathbb{E}\!\left[V_{m-1}\!\big(q', x', \Psi(B)\big) \mid F = f\right] \ge V_{m-1}\!\big(q', x', \Psi(b)\big) \ge \widetilde{V}_{m-1}\!\big(q', x', \Psi(b)\big),
\tag{13}
$$

where the second inequality uses the induction hypothesis. Averaging over $(F, X')$ and taking $\max_{a \in \mathcal{A}(q)}$ gives $V_m \ge \widetilde{V}_m$. $\square$

**Benign–toxic flow.** The dominance step does not carry over. When $\rho_t \in \{0, +\theta\}$, the probability that both sides fill depends on $\rho_t^2$, so a two-sided fill vector is itself informative and $\mathbb{E}[B \mid F = f, x, a] \neq b$ in general. There $\widetilde{V}_m$ is only a planning heuristic, not a proven lower bound. Active control still does at least as well as the deployed `noinfo` policy in both modes, because $V_m$ is a supremum over all admissible policies.

**Important operational distinction.** The deployed `noinfo` baseline executes actions from the $\widetilde{V}_m$ policy table while still updating its online belief $b_t$ via (3) after every realized step. Consequently its realized objective strictly exceeds its offline planning value $\widetilde{V}_T$ and must be evaluated directly against active control.

### 2.4 Joint-Belief Bayes-Adaptive Control and Delayed-Revelation Bounds

Under unknown two-model support $\{(\theta_0, \kappa_0), (\theta_1, \kappa_1)\}$, the sufficient belief state is $(w, b_0, b_1) \in [0, 1]^3$, updated via (6). Let $U^k$ denote the optimal value when the true model index is revealed after $k$ periods (so $U^0 = \sum_j w_j V_T^{(j)}$ is the known-parameter benchmark, and $U^1$ coincides with $U^0$ at $t = 0$ only if the first-step action is optimal for both models or after immediate pre-action revelation). The exact value hierarchy satisfies

$$
U^0 \ge U^1 \ge U^2 \ge \cdots \ge V^{\mathrm{BA}} \ge \max\!\big(V^{\mathrm{FM}}, V^{\mathrm{WQ}}\big) \ge V^{\mathrm{NF}},
\tag{14}
$$

where $V^{\mathrm{FM}}$ freezes model weight $w$ inside planning (still filtering $w$ online) and $V^{\mathrm{WQ}}$ is the Q-MDP posterior-weighted controller $\arg\max_a \sum_j w_j Q_j(q, x, b_j, a)$. The Bayes-adaptive advantage over Q-MDP decomposes cleanly into **active model learning** plus **common-action hedging**:

$$
V^{\mathrm{BA}} - V^{\mathrm{WQ}} = \underbrace{\big(V^{\mathrm{BA}} - V^{\mathrm{FM}}\big)}_{\text{active model learning}} + \underbrace{\big(V^{\mathrm{FM}} - V^{\mathrm{WQ}}\big)}_{\text{common-action hedging}}.
\tag{15}
$$

---

## 3. Non-Asymptotic Stationary Evidence and Regret Lower Bound

Consider the stationary one-period-reset reduction at $\theta = 0.35$: environment $\mathcal{E}_0$ has permanent $H = +1$ (toxic) and $\mathcal{E}_1$ has permanent $H = -1$ (favorable). Each of $n$ opportunities starts at $X = 0$, $Q = 0$, $C = 0$, $P = 1{,}000$, draws an independent $(Z, U_{+1}, U_{-1})$, admits all eleven actions, and liquidates any post-fill inventory at cost $\ell |q'|$ (so pre-decision inventory penalties vanish). Public histories persist across opportunities so policies may adapt arbitrarily.

Write $p_k = g(-0.3 - 0.7 k)$, $a_k = \Phi^{-1}(p_k)$, $v_k = d_k - c_P$, and $m(a) = |S(a)|$. By (10), the expected one-opportunity net PnL in $\mathcal{E}_0$ is

$$
r_0(a) = \sum_{s \in S(a)} \big\{ v_{k_s} p_{k_s} - \sigma \theta \phi(a_{k_s}) \big\} - \ell\, \mathbb{E}|F_+ - F_-|,
\tag{16}
$$

with opposite selection sign $+\sigma\theta\phi(a_{k_s})$ in $r_1(a)$. For two-sided quotes at depths $(k_b, k_a)$, the simultaneous-fill probability and expected liquidation exposure are

$$
B_{k_b, k_a} = \int_{-\infty}^{\infty} \phi(z)\, \Phi\!\left(\frac{a_{k_b} - \theta z}{\sqrt{1 - \theta^2}}\right) \Phi\!\left(\frac{a_{k_a} + \theta z}{\sqrt{1 - \theta^2}}\right) dz, \qquad \mathbb{E}|F_+ - F_-| = p_{k_b} + p_{k_a} - 2 B_{k_b, k_a}.
\tag{17}
$$

Market orders have $r_e = -2\ell = -0.054$; abstention has $r_e = 0$.

### 3.1 Lemma 1 (Strict Positivity of Informative Probing Cost)

*At $\theta = 0.35$, define $c_0 = \min_{k \in \{0, 1\}} \{\sigma \theta \phi(a_k) - v_k p_k\}$. Then $c_0 > 0$, every informative action satisfies $-r_0(a) \ge c_0 m(a)$, abstention is uniquely optimal in $\mathcal{E}_0$, and strictly profitable quoting exists in $\mathcal{E}_1$.*

*Proof.* For both $k \in \{0, 1\}$, $p_k = g(-0.3 - 0.7 k) \in (g(-1), \tfrac{1}{2})$. By Mills' inequality $\Phi(-1) < \phi(1) < g(-1)$, hence $a_k \in (-1, 0)$ and $\phi(a_k) > \phi(1)$. Therefore

$$
\sigma \theta \phi(a_k) - v_k p_k > 0.105\,\phi(1) - \frac{0.049}{2} > 0.0254 - 0.0245 > 0.
$$

Because $\ell\,\mathbb{E}|F_+ - F_-| \ge 0$, (16) gives $-r_0(a) \ge c_0 m(a) > 0$ for every passive action, while market orders yield $-0.054 < 0$. In $\mathcal{E}_1$, a single deep quote achieves $r_1 = (0.049 - 0.027) p_1 + 0.105 \phi(a_1) > 0$. $\square$

### 3.2 Theorem 1 (Adaptive Evidence and Economic Regret Lower Bound)

For depth $k \in \{0, 1\}$, define $u_{0, k}(z) = \Phi\!\big((a_k - \theta z)/\sqrt{1 - \theta^2}\big)$, $u_{1, k}(z) = u_{0, k}(-z)$, and per-side expected binary KL divergence

$$
I_k = \int_{-\infty}^{\infty} \phi(z)\, \mathrm{kl}\!\big(u_{0, k}(z),\, u_{1, k}(z)\big)\, dz, \qquad \mathrm{kl}(p, q) = p \log \frac{p}{q} + (1 - p) \log \frac{1 - p}{1 - q}.
\tag{18}
$$

*For any randomized, history-dependent policy $\pi$ over $n$ opportunities outputting a regime decision $\hat{e}_n \in \{0, 1\}$ with uniform error $\max_{e \in \{0, 1\}} \Pr_e^\pi(\hat{e}_n \ne e) \le \delta \in (0, \tfrac{1}{2})$, letting $\beta_\delta = (1 - 2\delta)\log\frac{1 - \delta}{\delta}$, $I_{\max} = \max(I_0, I_1)$, $D_{\mathrm{G}} = \frac{2\theta^2}{1 - \theta^2}$, $D_a = \sum_{s \in S(a)} I_{k_s}$, and $\eta = \min_{a : D_a > 0} \frac{-r_0(a)}{D_a}$, the total expected submitted sides $N = N_0 + N_1$ and expected regret $\mathcal{R}_0^\pi(n) = -\mathbb{E}_0^\pi \sum_{t=1}^n r_0(A_t)$ satisfy*

$$
\mathbb{E}_0^\pi[N] \ge \frac{\beta_\delta}{I_{\max}} \ge \frac{\beta_\delta}{D_{\mathrm{G}}}, \qquad n \ge \frac{\beta_\delta}{2 I_{\max}}, \qquad \mathcal{R}_0^\pi(n) \ge \eta \beta_\delta \ge \frac{c_0 \beta_\delta}{I_{\max}} \ge \frac{c_0 (1 - \theta^2)}{2\theta^2} \beta_\delta.
\tag{19}
$$

*Proof.* Let $Q_e^a$ be the selected-feedback law of $(Z, F)$ under action $a$ in $\mathcal{E}_e$. Conditional on $Z = z$, submitted sides are independent across $S(a)$, giving additive divergence $D_a = \mathrm{KL}(Q_0^a \| Q_1^a) = \sum_{s \in S(a)} I_{k_s}$ (and $D_a = 0$ for abstention and market orders). Before thresholding, each latent Gaussian score has conditional means $\pm \theta s z$ and variance $1 - \theta^2$, whose divergence is $2\theta^2 z^2 / (1 - \theta^2)$; data processing under thresholding and $\mathbb{E}[Z^2] = 1$ give $I_k \le D_{\mathrm{G}}$.

For any adaptive policy using the same public-history kernel under both hypotheses, the action kernel cancels from the transcript likelihood ratio. By the chain rule for KL divergence and the tower property,

$$
\mathrm{KL}(P_0^\pi \| P_1^\pi) = \mathbb{E}_0^\pi\!\left[\sum_{t=1}^n D_{A_t}\right] = I_0 \mathbb{E}_0^\pi[N_0] + I_1 \mathbb{E}_0^\pi[N_1].
\tag{20}
$$

Applying the data-processing inequality to $E = \{\hat{e}_n = 0\}$ (where $P_0^\pi(E) \ge 1 - \delta$ and $P_1^\pi(E) \le \delta$, Kaufmann–Cappé–Garivier 2016, Lemma 1) yields $\mathrm{KL}(P_0^\pi \| P_1^\pi) \ge \mathrm{kl}(1 - \delta, \delta) = \beta_\delta$. Combining with (20) and $N \le 2n$ yields the side-count and horizon bounds. Finally, every informative action satisfies $-r_0(a) \ge \eta D_a \ge c_0 m(a)$ and uninformative actions satisfy $-r_0(a) \ge 0$, so by the tower property $\mathcal{R}_0^\pi(n) = \mathbb{E}_0^\pi \sum_{t=1}^n [-r_0(A_t)] \ge \eta\,\mathrm{KL}(P_0^\pi \| P_1^\pi) \ge \eta \beta_\delta$. $\square$

### 3.3 Exact Constants at $\theta = 0.35, \delta = 0.05$

| Action Class | $r_0$ (Toxic $H=+1$) | $r_1$ (Favorable $H=-1$) | One-Step KL $D_a$ | Cost per Nat $-r_0 / D_a$ |
|:--|--:|--:|--:|--:|
| Abstention | 0.0000000 | 0.0000000 | 0.0000000 | — |
| One shallow quote (bid or ask) | -0.0424342 | 0.0398809 | 0.1674822 | 0.2533654 |
| One deep quote (bid or ask) | -0.0287328 | 0.0405662 | 0.1483586 | 0.1936712 |
| Two shallow quotes | -0.0761056 | 0.0885245 | 0.3349644 | 0.2272049 |
| One shallow + one deep quote | -0.0658375 | 0.0857765 | 0.3158408 | 0.2084515 |
| **Two deep quotes** | **-0.0542639** | 0.0843340 | 0.2967171 | **0.1828810** ($\eta$) |
| Market buy or sell | -0.0540000 | -0.0540000 | 0.0000000 | — |

At $\delta = 0.05$: $\beta_{0.05} = 2.6499951$ nats, $D_{\mathrm{G}} = 0.2792023$, $I_{\max} = I_0 = 0.1674822$, $c_0 = 0.0214714$, $\mathbb{E}_0[N] \ge 15.8225$ submitted sides ($n \ge 8$ opportunities), and $\mathcal{R}_0^\pi(n) \ge \eta \beta_{0.05} = \mathbf{0.4846337}$ (analytic Gaussian bound $0.2037913$). Notably, shallow quotes maximize information per side, whereas **two deep quotes minimize expected economic loss per nat** because two-sided fills partially cancel liquidation cost while preserving deeper spread capture.

### 3.4 Proposition 3 (Finite-Horizon Stopped-LRT Identification Risk)

Consider repeatedly submitting two deep quotes while $|L_t| < B = \log(2/\delta)$, where $L_t = \log(dP_0/dP_1)$ is accumulated from selected feedback, then abstaining until horizon $n$ and deciding $\hat{e}_n = \mathbf{1}\{L_\tau < 0\}$. Let $\alpha$ be the per-step Hellinger affinity of action 8 (both deep quotes):

$$
\alpha = \int_{-\infty}^{\infty} \phi(z) \prod_{s \in \{+1, -1\}} \left[\sqrt{c_{+, s} c_{-, s}} + \sqrt{(1 - c_{+, s})(1 - c_{-, s})}\right] dz < 1.
\tag{21}
$$

Under $\mathcal{E}_0$, $e^{-L_t}$ is a unit-mean martingale, so Markov's inequality bounds an erroneous lower-boundary stopping by $e^{-B}$; if no boundary is reached by $n$, the Chernoff bound gives $\Pr_0(L_n \le 0) \le \mathbb{E}_0[e^{-L_n/2}] = \alpha^n$. By symmetry under $\mathcal{E}_1$,

$$
\max_{e \in \{0, 1\}} \Pr_e(\hat{e}_n \ne e) \le e^{-B} + \alpha^n.
\tag{22}
$$

At $\theta = 0.35$, $\alpha = 0.9322425$, so $n = 55$ and $B = \log 40$ yield an analytic upper risk bound of $0.04609 < 0.05$.

---

## 4. Non-Asymptotic Switching-Regime Partial-Information Lower Bound ($\kappa > 0$)

To extend the information lower bound directly to switching regimes ($\kappa \in (0, \tfrac{1}{2})$, horizon $T$) against the full-information benchmark, consider the $T$-period reset switching model at $X = 0$ implemented in `switching_regret_bound()` (`src/trade_learning/theory.py`).

Let $r_+(a) = r_0(a)$, $r_-(a) = r_1(a)$, $r_\pm^* = \max_a r_\pm(a)$, and define action suboptimality gaps $\Delta_\pm(a) = r_\pm^* - r_\pm(a) \ge 0$. At pre-decision belief $b_t = \Pr(H_t = +1 \mid \mathcal{F}_t)$, the minimum one-step Bayes regret against full information is

$$
g(b) = \min_{a \in \mathcal{A}} \big[ b \Delta_+(a) + (1 - b) \Delta_-(a) \big].
\tag{23}
$$

Since $g$ is concave on $[0, 1]$ with $g(0) = g(1) = 0$ and $g(\tfrac{1}{2}) = \tfrac{1}{2}\gamma$ where $\gamma := \min_a [\Delta_+(a) + \Delta_-(a)]$, concavity gives $g(b) \ge \gamma \min(b, 1 - b)$. Letting $h_2(p) = -p\log p - (1-p)\log(1-p)$ denote binary entropy (in nats) and $h_2^{-1}: [0, \log 2] \to [0, \tfrac{1}{2}]$ its lower inverse, convexity of $u \mapsto h_2^{-1}(u)$ and Jensen's inequality yield

$$
\mathbb{E}\big[g(b_t)\big] \ge \gamma\,\mathbb{E}\big[\min(b_t, 1 - b_t)\big] = \gamma\,\mathbb{E}\!\left[h_2^{-1}\!\big(h_2(b_t)\big)\right] \ge \gamma\, h_2^{-1}\!\big(H(H_t \mid \mathcal{F}_t)\big).
\tag{24}
$$

Let $I_t = I(H_t; O_t \mid \mathcal{F}_t, A_t) = H(H_t \mid \mathcal{F}_t) - H(H_t \mid \mathcal{F}_t, A_t, O_t)$ be the conditional mutual information acquired at step $t$, bounded above by the single-step symmetric channel capacity $C_{\max} = \max_{a \in \mathcal{A}} I(H; O \mid b = \tfrac{1}{2}, a)$. After measurement, the binary regime passes through a binary symmetric Markov channel with crossover probability $\kappa$. By **Mrs. Gerber's Lemma** (Wyner & Ziv, 1973), writing $\kappa * p = \kappa(1 - p) + (1 - \kappa)p$,

$$
H(H_{t+1} \mid \mathcal{F}_{t+1}) \ge h_2\!\Big(\kappa * h_2^{-1}\!\big(\max\big(0,\, H(H_t \mid \mathcal{F}_t) - I_t\big)\big)\Big).
\tag{25}
$$

Combining (24)–(25) yields two complementary valid lower bounds on cumulative $T$-period Bayesian regret $R_T = \sum_{t=0}^{T-1} \mathbb{E}[b_t \Delta_+(A_t) + (1 - b_t)\Delta_-(A_t)]$:

1. **Full-Capacity Tracking Floor ($R_T^{\mathrm{track}}$):** Iterating (25) from $u_0 = \log 2$ with $I_t \le C_{\max}$ produces a deterministic entropy trajectory $u_0, \ldots, u_{T-1}$ satisfying $H(H_t \mid \mathcal{F}_t) \ge u_t$ for all $t$, hence

$$
R_T \ge R_T^{\mathrm{track}} := \gamma \sum_{t=0}^{T-1} h_2^{-1}(u_t).
\tag{26}
$$

2. **Probing-Cost vs. Tracking Trade-Off ($R_T^{\mathrm{tradeoff}}$):** For any fixed action $a$, the conditional mutual information $b \mapsto I(H; O \mid b, a)$ is concave on $[0, 1]$ with $I(0) = 0$ and right derivative $I'(0^+) = D_a = \mathrm{KL}(Q_0^a \| Q_1^a)$, so $I(H_t; O_t \mid b_t, a) \le b_t D_a \le \frac{1}{\eta} b_t \Delta_+(a)$. Summing over $t = 0, \ldots, T - 1$ with average information rate $\bar{I} = \frac{1}{T}\sum_{t=0}^{T-1} I_t \in [0, C_{\max}]$ gives $R_T \ge \eta T \bar{I}$. Simultaneously, because $u \mapsto h_2(\kappa * h_2^{-1}(\max(0, u - I)))$ is convex in $(u, I)$ and $H(H_0) = \log 2 \ge H(H_T \mid \mathcal{F}_T)$, averaging (25) over $t$ shows that average entropy $\bar{u} = \frac{1}{T}\sum_{t=0}^{T-1} H(H_t \mid \mathcal{F}_t)$ lies at or above the fixed point $u^*(\kappa, \bar{I})$ solving $u = h_2(\kappa * h_2^{-1}(\max(0, u - \bar{I})))$. Hence

$$
R_T \ge R_T^{\mathrm{tradeoff}} := \min_{\bar{I} \in [0, C_{\max}]} \max\!\Big(\eta T \bar{I},\; \gamma T\, h_2^{-1}\!\big(u^*(\kappa, \bar{I})\big)\Big),
\tag{27}
$$

and the combined non-asymptotic switching lower bound is $R_T \ge \max(R_T^{\mathrm{track}}, R_T^{\mathrm{tradeoff}})$. At $\theta \in \{0.35, 0.50, 0.65\}$, $\kappa \in \{0.002, 0.02, 0.10\}$ and $T = 300$, this closed-form bound equals **11.5%–59.7%** of the partial-information regret of the same reset model (`results/core_benchmarks.json`). `reset_model_regret()` computes that regret by dynamic programming over $b_t$ from $b_0 = \tfrac{1}{2}$, with 321 Chebyshev–Lobatto belief points and 81 Gauss–Hermite points. Linear interpolation of the convex value function understates regret and therefore overstates these ratios, while quadrature error has no fixed sign. Refining the grid to 1281 belief and 161 quadrature points lowers each by less than 0.05 percentage points. The bound does not apply to the full model with signal and inventory dynamics, whose regret it can exceed: at $(\theta, \kappa) = (0.15, 0.20)$ the bound is $1.85$ and the full-model regret is $1.80$. The published cells omit the benchmark value $\theta = 0.15$, where the bound equals 25.3%–78.2% of reset-model regret over the same $\kappa$ values.

---

## References

1. Wyner, A. D., & Ziv, J. (1973). *A Theorem on the Entropy of Certain Binary Sequences and Applications: Part I*. IEEE Transactions on Information Theory, 19(6), 769–772.
2. Avellaneda, M., & Stoikov, S. (2008). *High-Frequency Trading in a Limit Order Book*. Quantitative Finance, 8(3), 217–224.
3. Cartea, Á., Jaimungal, S., & Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press.
4. Kaufmann, E., Cappé, O., & Garivier, A. (2016). *On the Complexity of Best-Arm Identification in Multi-Armed Bandit Models*. JMLR, 17(1), 1–42.
5. Lattimore, T., & Szepesvári, C. (2019). *An Information-Theoretic Approach to Minimax Regret in Partial Monitoring*. arXiv:1902.00470.
6. Zabaljauregui, D., & Campi, L. (2020). *Optimal Market Making under Partial Information with General Intensities*. arXiv:1902.01157.
