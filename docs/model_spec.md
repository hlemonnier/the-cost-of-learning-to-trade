# Synthetic Market-Making Model Specification

Mathematical specification of the single-asset hidden-regime market-making environment, observation boundary, accounting identities, control formulation, and evaluation design. All prices and fees are expressed in consistent synthetic price units. Complete proofs of sign-invariance, Bellman value-of-information dominance, and non-asymptotic stationary and switching-regime regret lower bounds appear in [mathematical_appendix.md](mathematical_appendix.md).

---

## 1. Market Dynamics and Event Chronology

### 1.1 State, Horizon, and Inventory Bounds

An episode spans discrete periods $t = 0, \ldots, T - 1$ with default horizon $T = 300$. Each episode initializes at midpoint $P_0 = 1{,}000$, cash $C_0 = 0$, inventory $Q_0 = 0$, and public signal $X_0 = 0$. One order corresponds to one unit of the asset, inventory is bounded by $Q_t \in \{-Q_{\max}, \ldots, Q_{\max}\}$ with $Q_{\max} = 5$, and neither cash nor inventory carries across episodes. The market maker has no market impact.

### 1.2 Public Signal and Midpoint Return

The public signal $X_t \in \{-1, 0, 1\}$ evolves as a Markov chain with transition matrix

$$
K = \begin{pmatrix}
0.75 & 0.20 & 0.05 \\
0.10 & 0.80 & 0.10 \\
0.05 & 0.20 & 0.75
\end{pmatrix},
\qquad K_{ij} = \Pr(X_{t+1} = j \mid X_t = i),
$$

with rows and columns ordered as $(-1, 0, 1)$. Midpoint returns follow

$$
R_t = \mu X_t + \sigma Z_t, \qquad \mu = 0.03, \quad \sigma = 0.30, \quad Z_t \sim \mathcal{N}(0, 1), \qquad P_{t+1} = P_t + R_t.
$$

### 1.3 Hidden Execution Regime

A binary latent regime $H_t \in \{-1, +1\}$ initializes with $\Pr(H_0 = +1) = \Pr(H_0 = -1) = \tfrac{1}{2}$ and switches symmetrically in nominal environments with probability $\kappa \in (0, \tfrac{1}{2})$:

$$
\Pr(H_{t+1} = -H_t \mid H_t) = \kappa, \qquad \Pr(H_{t+1} = H_t \mid H_t) = 1 - \kappa, \qquad \rho_t = H_t \theta.
$$

Signal transitions, regime transitions, and Gaussian innovations are mutually independent across periods. The parameter $\rho_t$ governs execution-return dependence rather than midpoint drift.

### 1.4 Order of Events

At the start of period $t$, the policy observes $(P_t, X_t, C_t, Q_t)$ together with its prior observation history and selects one admissible action $A_t$ before $(R_t, F_t)$ are realized. Market orders execute immediately; passive quotes remain fixed for the period. The environment then draws $R_t$ and potential passive fills jointly given $(X_t, H_t)$, books realized executions, expires unfilled passive quotes, updates cash and inventory, and reveals $R_t$, selected quote outcomes, and the transitioned public signal $X_{t+1}$. After period $T - 1$, any residual inventory $Q_T$ is liquidated at $P_T$.

---

## 2. Actions and Passive Execution Law

### 2.1 Admissible Action Set

Let $s = +1$ denote a buy by the market maker (bid) and $s = -1$ a sell (ask). Each passive side may be absent ($\varnothing$, encoded `-1`), shallow ($k = 0$), or deep ($k = 1$), forming nine passive pairs $\mathcal{A}_P = \{\varnothing, 0, 1\}^2$ indexed lexicographically as action IDs $0, \ldots, 8$ (with action $0$ denoting abstention). Two market actions — market buy $M_b$ (ID $9$) and market sell $M_a$ (ID $10$) — complete the 11-action space $\mathcal{A} = \mathcal{A}_P \cup \{M_b, M_a\}$. Passive quotes and market orders cannot be combined in the same period.

An action $a \in \mathcal{A}$ is admissible at inventory $Q_t$ if and only if *every* subset of its submitted orders respects $|Q_{t+1}| \le Q_{\max}$; opposite-side fills are not relied upon to keep a boundary quote safe. Both passive sides may fill in the same period.

Execution prices and fees use constants

$$
h = 0.025, \qquad \Delta = 0.025, \qquad c_P = 0.001, \qquad c_T = 0.002.
$$

A passive quote on side $s$ at depth $k \in \{0, 1\}$ executes at $P_t - s(h + k\Delta)$ with per-fill fee $c_P$. A market order in direction $s$ executes at $P_t + sh$ with fee $c_T$. Unfilled passive quotes incur zero fee.

### 2.2 Marginal Fills and Return-Execution Coupling

With logistic link $g(u) = (1 + e^{-u})^{-1}$ and standard normal CDF $\Phi$, marginal passive fill probabilities are

$$
p_{s,k}(x) = g(-0.3 - 0.7k - 0.2sx).
$$

For each side $s \in \{+1, -1\}$, let $U_{t,s} \sim \mathcal{N}(0, 1)$ be independent across sides, periods, and of $Z_t$. Potential fill indicators are generated via the Gaussian copula

$$
V_{t,s} = \rho_t s Z_t + \sqrt{1 - \rho_t^2}\,U_{t,s}, \qquad F_{t,s,k} = \mathbf{1}\!\left\{V_{t,s} \le \Phi^{-1}\!\big(p_{s,k}(X_t)\big)\right\},
$$

sharing the same side noise $U_{t,s}$ across depths $k \in \{0, 1\}$ so deeper quotes fill only when shallower quotes would fill ($F_{t,s,1} \le F_{t,s,0}$). Potential outcomes exist only inside the simulator; observations expose selected fills as `1` (filled), `0` (submitted non-fill), or `-1` (side not submitted).

---

## 3. Information Boundary, Accounting, and Objective

### 3.1 Public Observation Filtration

Let $O_t$ denote the post-period public feedback comprising $R_t$ and the realized fill indicators of submitted passive sides (both sides are `-1` for abstention or market orders). The filtration available before action $A_t$ is

$$
\mathcal{I}_t = \sigma\!\left(P_0, X_0, C_0, Q_0, \{A_u, O_u, X_{u+1}, C_{u+1}, Q_{u+1}\}_{u < t}\right).
$$

Deployable policies receive only public observations and independent private randomness; hidden regimes $H_t$, future innovations, unselected fills, true environment parameters, and simulator seeds are confined to the evaluator and privileged oracle benchmarks.

### 3.2 Cash, Inventory, and Wealth Reconciliation

Writing $d_k = h + k\Delta$ and letting $f_{t,s} \in \{0, 1\}$ be the realized fill on submitted side $s$, passive execution updates are

$$
Q_{t+1} = Q_t + \sum_{s \in S(A_t)} s f_{t,s}, \qquad C_{t+1} = C_t + \sum_{s \in S(A_t)} f_{t,s}\big(-sP_t + d_{k_s} - c_P\big).
$$

Market execution in direction $s$ updates $Q_{t+1} = Q_t + s$ and $C_{t+1} = C_t - sP_t - h - c_T$. Abstention leaves $C_{t+1} = C_t$ and $Q_{t+1} = Q_t$. Defining marked wealth $W_t = C_t + Q_t P_t$ and immediate execution cash gain relative to midpoint $G_t$, each period satisfies the pathwise identity

$$
W_{t+1} - W_t = G_t + Q_{t+1} R_t.
$$

### 3.3 Terminal Liquidation and Penalised Objective

Mandatory terminal liquidation at $P_T$ closes all remaining inventory $Q_T$ at unit spread plus taker fee $(h + c_T = 0.027)$. Terminal net PnL and the inventory-penalised objective are

$$
\Pi_T = C_T + Q_T P_T - |Q_T|(h + c_T), \qquad J(\pi) = \mathbb{E}_\pi\!\left[\Pi_T - \lambda \sum_{t=0}^{T-1} Q_t^2\right], \quad \lambda = 0.002.
$$

The quadratic risk penalty is evaluated on **pre-decision** inventory $Q_t$ and is not deducted from cash. Net PnL $\Pi_T$ and penalised objective $J(\pi)$ are tracked separately.

---

## 4. Exact Bayesian Filtering and Control Formulation

### 4.1 Online Regime Filter

Given observed return $R_t$ and known $(\mu, \sigma)$, the standardized innovation $z_t = (R_t - \mu X_t)/\sigma$ is observable. Letting $a_{s,k}(x) = \Phi^{-1}(p_{s,k}(x))$ and

$$
c_{h,s}(z_t) = \Phi\!\left(\frac{a_{s,k_s}(X_t) - h\theta s z_t}{\sqrt{1 - \theta^2}}\right),
$$

the conditional fill likelihood under $H_t = h$ given $z_t$ factorizes across submitted sides $S(A_t)$:

$$
\ell_h(O_t \mid A_t, X_t) = \prod_{s \in S(A_t)} c_{h,s}(z_t)^{f_{t,s}} \big(1 - c_{h,s}(z_t)\big)^{1 - f_{t,s}}.
$$

With pre-decision belief $b_t = \Pr(H_t = +1 \mid \mathcal{I}_t)$, Bayes' rule and Markov prediction give

$$
B_t = \frac{b_t \ell_+}{(1 - b_t)\ell_- + b_t \ell_+}, \qquad b_{t+1} = \kappa + (1 - 2\kappa) B_t.
$$

Empty submissions yield $B_t = b_t$, decaying toward $\tfrac{1}{2}$. Because substituting $z \mapsto -z$ maps $H = +1$ to $H = -1$, returns alone or fills alone carry no sign information at fixed $\theta$; identification arises from the joint return-fill observation, including submitted non-fills.

### 4.2 Finite-Horizon Bellman Control

By translation invariance in $P_t$ and absence of cash constraints, $(m, q, x, b)$ — remaining periods $m$, inventory $q$, public signal $x$, and regime belief $b$ — is a sufficient decision state for known $(\theta, \kappa)$. The Bellman recursion is

$$
V_0(q, x, b) = -(h + c_T)|q|, \qquad V_m(q, x, b) = \max_{a \in \mathcal{A}(q)} \mathbb{E}\!\left[G + q' R - \lambda q^2 + \sum_{x'} K_{xx'} V_{m-1}(q', x', b')\right].
$$

The matched **no-information-value (`noinfo`)** ablation holds all economics, filtering, and inventory transitions identical while replacing $B_t$ with $b_t$ inside planning continuation (suppressing the value of future feedback conditioning while still filtering realized observations online).

---

## 5. Experimental Design and Stress Tests

### 5.1 Nominal Grid and Pilot Budget

| Component | Specification |
|:--|:--|
| Nominal parameter grid | $\theta \in \{0.15, 0.35, 0.65\} \times \kappa \in \{0.002, 0.02, 0.10\}$ (9 pairs) |
| Full episode / inventory | $T = 300$, $Q_{\max} = 5$, $P_0 = 1{,}000$, $C_0 = Q_0 = X_0 = 0$ |
| Restricted reference | $T_{\mathrm{ref}} = 30$, $Q_{\max} = 2$, $(\theta, \kappa) = (0.35, 0.02)$ |
| Pilot data budget | 100 episodes $\times$ 300 periods per replicate under uniform admissible policy $\beta(a \mid Q_t) = 1 / |\mathcal{A}(Q_t)|$ |
| Evaluation design | 10 independent pilots $\times$ 100 fresh test episodes per environment and policy (paired exogenous streams) |
| Core policy set | `abstain`, `taker`, `independent` ($\theta=0$), `myopic`, `noinfo`, `active`, `full_information` (privileged) |

Evaluation episodes reset to the pilot-fitted parameter posterior and $b = \tfrac{1}{2}$ at $t = 0$; online updates operate within each episode without accumulating across evaluation episodes.

### 5.2 Misspecification Stress Variants

Both stress tests retain the nominal public signal chain, return distribution, prices, fees, and marginal fill probabilities while freezing nominal policy configurations:

1. **State-dependent execution dependence (`state_dependence`):** $\rho_t = H_t \theta (1 + 0.25 X_t)$ with nominal switching rate $\kappa$.
2. **Non-geometric regime durations (`fixed_duration`):** $\rho_t = H_t \theta$ with deterministic 50-period spells and hidden uniform initial phase $D \sim \mathrm{Unif}\{0, \ldots, 49\}$: $H_t = H_0 (-1)^{\lfloor (t + D) / 50 \rfloor}$.

---

## References

1. Kaufmann, E., Cappé, O., & Garivier, A. (2016). *On the Complexity of Best-Arm Identification in Multi-Armed Bandit Models*. JMLR, 17(1), 1–42.
2. Zabaljauregui, D., & Campi, L. (2020). *Optimal Market Making under Partial Information with General Intensities*. arXiv:1902.01157.
3. Lattimore, T., & Szepesvári, C. (2019). *An Information-Theoretic Approach to Minimax Regret in Partial Monitoring*. arXiv:1902.00470.
4. Cesa-Bianchi, N., Cesari, T., Colomboni, R., Foscari, L., & Pathak, V. (2025). *Market Making without Regret*. arXiv:2411.13993.
