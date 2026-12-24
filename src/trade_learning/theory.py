"""Exact-integral constants and evidence for a stationary cost-of-learning bound.

This module is independent of the simulator and controller. It implements the
one-period-reset, constant-sign experiment in report/theory_appendix.md, not a
trading policy for the full benchmark. Floating-point integration illustrates
the analytic proof and is not a certified interval-arithmetic calculation.
"""
from __future__ import annotations

from functools import lru_cache
import itertools
import math

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, log_ndtr, logit, ndtr, ndtri, roots_hermitenorm

from .model import ACTIONS, CP, CT, DEPTH, H, SIGMA, fill_probability


_H = H
_DEPTH = DEPTH
_CP = CP
_CT = CT
_SIGMA = SIGMA
_LIQ = H + CT
_ACTIONS = tuple((int(b), int(a)) for b, a in ACTIONS)
_SQRT_TWO_PI = math.sqrt(2 * math.pi)


def _phi(z: float) -> float:
    return math.exp(-z * z / 2) / _SQRT_TWO_PI


def _theta_check(theta: float) -> None:
    if not np.isfinite(theta) or not 0 <= theta < 1:
        raise ValueError("theta must be finite and in [0, 1)")


def _integrate(function) -> tuple[float, float]:
    value, error = quad(function, -np.inf, np.inf, epsabs=2e-12, epsrel=2e-12, limit=300)
    return float(value), float(error)


def conditional_log_likelihood(theta: float, regime: int, x: int, z, depths, fills):
    """Log of the conditional selected-feedback mass given observed z and H.

    The common Gaussian return density is omitted; it cancels in every regime
    comparison. Missing sides must have a negative depth and fill=-1. A
    submitted side must have depth 0/1 and fill 0/1. z may be an array.
    """
    _theta_check(theta)
    if regime not in (-1, 1) or x not in (-1, 0, 1):
        raise ValueError("regime must be -1/+1 and x must be -1/0/+1")
    if len(depths) != 2 or len(fills) != 2:
        raise ValueError("Exactly two side positions are required")
    z = np.asarray(z, dtype=float)
    result = np.zeros_like(z)
    scale = math.sqrt(1 - theta * theta)
    for side, depth, fill in zip((1, -1), depths, fills):
        if depth < 0:
            if np.any(np.asarray(fill) != -1):
                raise ValueError("Unsubmitted sides must be marked missing (-1)")
            continue
        if depth not in (0, 1) or np.any(~np.isin(fill, (0, 1))):
            raise ValueError("Submitted depth must be 0/1 and fill must be 0/1")
        a = ndtri(fill_probability(x, side, depth))
        v = (a - regime * theta * side * z) / scale
        result += np.where(np.asarray(fill) == 1, log_ndtr(v), log_ndtr(-v))
    return float(result) if result.ndim == 0 else result


@lru_cache(maxsize=64)
def side_information(theta: float, depth: int) -> tuple[float, float]:
    """KL(Q_bad || Q_good) per submitted side at x=0, with error estimate."""
    _theta_check(theta)
    if depth not in (0, 1):
        raise ValueError("depth must be 0 or 1")
    if theta == 0:
        return 0.0, 0.0
    a = ndtri(expit(-.3 - .7 * depth))
    scale = math.sqrt(1 - theta * theta)

    def integrand(z):
        v0, v1 = (a - theta * z) / scale, (a + theta * z) / scale
        lp0, lp1 = log_ndtr(v0), log_ndtr(v1)
        lq0, lq1 = log_ndtr(-v0), log_ndtr(-v1)
        divergence = math.exp(lp0) * (lp0 - lp1) + math.exp(lq0) * (lq0 - lq1)
        return _phi(z) * divergence

    return _integrate(integrand)


@lru_cache(maxsize=128)
def joint_fill_probability(theta: float, bid_depth: int, ask_depth: int) -> tuple[float, float]:
    """Unconditional both-fill probability, identical under H=+1 and H=-1."""
    _theta_check(theta)
    if bid_depth not in (0, 1) or ask_depth not in (0, 1):
        raise ValueError("Both submitted depths must be 0 or 1")
    ab = ndtri(expit(-.3 - .7 * bid_depth))
    aa = ndtri(expit(-.3 - .7 * ask_depth))
    scale = math.sqrt(1 - theta * theta)
    return _integrate(lambda z: _phi(z) * ndtr((ab - theta * z) / scale) * ndtr((aa + theta * z) / scale))


def action_table(theta: float = .35) -> list[dict]:
    """All eleven actions with exact-formula rewards and numerical KL integrals."""
    _theta_check(theta)
    p = [float(expit(-.3 - .7 * k)) for k in (0, 1)]
    density = [_phi(float(ndtri(v))) for v in p]
    information = [side_information(theta, k)[0] for k in (0, 1)]
    rows = []
    for action, (bid, ask) in enumerate(_ACTIONS):
        depths = (bid, ask) if action < 9 else ()
        sides = sum(k >= 0 for k in depths)
        both = joint_fill_probability(theta, bid, ask)[0] if action < 9 and bid >= 0 and ask >= 0 else 0.0
        liquidation_units = sum(p[k] for k in depths if k >= 0) - 2 * both
        spread_net_fees = sum((_H + k * _DEPTH - _CP) * p[k] for k in depths if k >= 0)
        selection_magnitude = _SIGMA * theta * sum(density[k] for k in depths if k >= 0)
        kl = sum(information[k] for k in depths if k >= 0)
        if action >= 9:
            bad_reward = good_reward = -2 * _LIQ
            liquidation_units = 1.0
            name = "market_buy" if action == 9 else "market_sell"
        else:
            bad_reward = spread_net_fees - selection_magnitude - _LIQ * liquidation_units
            good_reward = spread_net_fees + selection_magnitude - _LIQ * liquidation_units
            name = "abstain" if action == 0 else f"bid_{bid}_ask_{ask}"
        rows.append({
            "action": action,
            "name": name,
            "bid_depth": bid,
            "ask_depth": ask,
            "sides": sides,
            "reward_bad": float(bad_reward),
            "reward_good": float(good_reward),
            "kl_bad_good": float(kl),
            "expected_terminal_units": float(liquidation_units),
            "both_fill_probability": float(both),
            "cost_per_nat": float(-bad_reward / kl) if kl else None,
        })
    return rows


@lru_cache(maxsize=64)
def feedback_affinity(theta: float, action: int = 8) -> tuple[float, float]:
    """Hellinger affinity integral for one selected action and observed return."""
    _theta_check(theta)
    if action not in range(11):
        raise ValueError("Invalid action")
    if action == 0 or action >= 9:
        return 1.0, 0.0
    depths = _ACTIONS[action]
    scale = math.sqrt(1 - theta * theta)

    def integrand(z):
        log_affinity = 0.0
        for side, depth in zip((1, -1), depths):
            if depth < 0:
                continue
            a = ndtri(expit(-.3 - .7 * depth))
            v0, v1 = (a - theta * side * z) / scale, (a + theta * side * z) / scale
            log_affinity += float(
                np.logaddexp(
                    .5 * (log_ndtr(v0) + log_ndtr(v1)),
                    .5 * (log_ndtr(-v0) + log_ndtr(-v1)),
                )
            )
        return _phi(z) * math.exp(log_affinity)

    return _integrate(integrand)


def reduction_constants(theta: float = .35, delta: float = .05) -> dict:
    """Compute exact-formula bounds for a reduction with all informative actions costly.

    Raises if the requested theta does not satisfy the simple positive
    pre-liquidation cost assumption used by the analytic economic proof.
    """
    _theta_check(theta)
    if theta == 0 or not 0 < delta < .5:
        raise ValueError("Need theta>0 and 0<delta<1/2 for identification")
    p = [float(expit(-.3 - .7 * k)) for k in (0, 1)]
    thresholds = [float(ndtri(v)) for v in p]
    side_costs = [_SIGMA * theta * _phi(thresholds[k]) - (_H + k * _DEPTH - _CP) * p[k] for k in (0, 1)]
    minimum_cost = min(side_costs)
    if minimum_cost <= 0:
        raise ValueError("This theta does not satisfy the strictly costly-feedback assumption")
    values_errors = [side_information(theta, k) for k in (0, 1)]
    side_kl = [ve[0] for ve in values_errors]
    gaussian_kl = 2 * theta * theta / (1 - theta * theta)
    beta = (1 - 2 * delta) * math.log((1 - delta) / delta)
    rows = action_table(theta)
    informative = [row for row in rows if row["sides"]]
    cheapest = min(informative, key=lambda row: row["cost_per_nat"])
    eta = cheapest["cost_per_nat"]
    affinity, affinity_error = feedback_affinity(theta, 8)
    return {
        "theta": theta,
        "delta": delta,
        "regime_bad": 1,
        "regime_good": -1,
        "fixed_signal": 0,
        "liquidation_cost_per_unit": _LIQ,
        "fill_probabilities": p,
        "thresholds": thresholds,
        "gross_cost_per_side_by_depth": side_costs,
        "minimum_gross_cost_per_side": minimum_cost,
        "continuous_side_kl": gaussian_kl,
        "side_kl_by_depth": side_kl,
        "maximum_side_kl": max(side_kl),
        "testing_kl_requirement": beta,
        "side_bound_gaussian": beta / gaussian_kl,
        "side_bound_exact": beta / max(side_kl),
        "period_bound_gaussian": beta / (2 * gaussian_kl),
        "period_bound_exact": beta / (2 * max(side_kl)),
        "minimum_integer_periods_exact": math.ceil(beta / (2 * max(side_kl))),
        "economic_bound_analytic": minimum_cost * beta / gaussian_kl,
        "economic_bound_exact_sides": minimum_cost * beta / max(side_kl),
        "minimum_cost_per_nat": eta,
        "minimum_cost_per_nat_action": cheapest["action"],
        "economic_bound_exact_action": eta * beta,
        "optimal_bad_action": max(rows, key=lambda row: row["reward_bad"])["action"],
        "optimal_good_action": max(rows, key=lambda row: row["reward_good"])["action"],
        "optimal_good_reward": max(row["reward_good"] for row in rows),
        "deep_two_sided_affinity": affinity,
        "quadrature_error_estimates": {
            "side_kl": [ve[1] for ve in values_errors],
            "affinity": affinity_error,
        },
        "numerical_status": (
            "Exact integral formulas evaluated by adaptive quadrature; "
            "error estimates are not certified interval bounds."
        ),
    }


def _binary_entropy(p: float) -> float:
    if p <= 0.0:
        return 0.0
    if p >= 0.5:
        return math.log(2.0)
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def _binary_entropy_inv(u: float) -> float:
    """Conservative lower inverse h_2^{-1}(u) on [0, ln 2] -> [0, 1/2]."""
    if u <= 0.0:
        return 0.0
    if u >= math.log(2.0):
        return 0.5
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binary_entropy(mid) < u:
            lo = mid
        else:
            hi = mid
    return lo


def _bsc_convolution(kappa: float, p: float) -> float:
    return kappa * (1.0 - p) + (1.0 - kappa) * p


def _mgl_stationary_entropy(kappa: float, info_rate: float) -> float:
    """Conservative lower root of u = h_2(kappa * h_2^{-1}(max(0, u - info_rate)))."""
    lo, hi = 0.0, math.log(2.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        rhs = _binary_entropy(_bsc_convolution(kappa, _binary_entropy_inv(max(0.0, mid - info_rate))))
        if mid < rhs:
            lo = mid
        else:
            hi = mid
    return lo


@lru_cache(maxsize=128)
def channel_capacity(theta: float, action: int = 4, quadrature_points: int = 161) -> float:
    """Exact symmetric binary-input mutual information I(H; O | b=1/2, action) at x=0."""
    _theta_check(theta)
    if action not in range(11):
        raise ValueError("Invalid action")
    if theta == 0.0 or action == 0 or action >= 9:
        return 0.0
    sides = [(s, k) for s, k in zip((1, -1), _ACTIONS[action]) if k >= 0]
    thresholds = [float(ndtri(fill_probability(0, s, k))) for s, k in sides]
    scale = math.sqrt(1.0 - theta * theta)
    nodes, weights = roots_hermitenorm(quadrature_points)
    weights = weights / _SQRT_TWO_PI
    mi = 0.0
    for bits in range(1 << len(sides)):
        lp = np.zeros_like(nodes)
        lm = np.zeros_like(nodes)
        for j, ((side, _), thr) in enumerate(zip(sides, thresholds)):
            direction = 1.0 if ((bits >> j) & 1) else -1.0
            lp += log_ndtr(direction * (thr - theta * side * nodes) / scale)
            lm += log_ndtr(direction * (thr + theta * side * nodes) / scale)
        pp, pm = np.exp(lp), np.exp(lm)
        mix = 0.5 * (pp + pm)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(
                mix > 0.0,
                0.5 * pp * (lp - np.log(mix)) + 0.5 * pm * (lm - np.log(mix)),
                0.0,
            )
        mi += float(np.dot(weights, term))
    return max(0.0, mi)


def _switching_check(theta: float, kappa: float, horizon: int) -> None:
    _theta_check(theta)
    if theta == 0.0:
        raise ValueError("theta must be strictly positive for regime switching regret")
    if not np.isfinite(kappa) or not 0.0 < kappa < 0.5:
        raise ValueError("kappa must lie strictly in (0, 0.5)")
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")


def reset_model_regret(
    theta: float = .35,
    kappa: float = .02,
    horizon: int = 300,
    belief_points: int = 321,
    quadrature_points: int = 81,
) -> float:
    """Optimal partial-information regret in the reset model of switching_regret_bound.

    Dynamic programming over b = P(H=+1) at fixed x=0, starting from b=1/2, on
    a Chebyshev-Lobatto grid with Gauss-Hermite return quadrature. The value
    function is convex in b, so linear interpolation overstates value and
    understates regret. Quadrature error has no fixed sign. This is a numerical
    approximation, not a certificate.
    """
    _switching_check(theta, kappa, horizon)
    if belief_points < 3 or quadrature_points < 1:
        raise ValueError("Need at least 3 belief points and 1 quadrature point")
    beliefs = 0.5 * (1.0 - np.cos(np.pi * np.arange(belief_points) / (belief_points - 1)))
    nodes, weights = roots_hermitenorm(quadrature_points)
    weights = weights / _SQRT_TWO_PI
    rows = action_table(theta)
    r_bad = np.array([row["reward_bad"] for row in rows])
    r_good = np.array([row["reward_good"] for row in rows])
    prior = beliefs[:, None]
    shape = (belief_points, quadrature_points)
    source = np.broadcast_to(np.arange(belief_points)[:, None], shape)
    kernels = np.zeros((len(rows), belief_points, belief_points))
    for action, row in enumerate(rows):
        # Market orders and abstention submit no passive side, so they reveal nothing.
        depths = (row["bid_depth"], row["ask_depth"]) if row["sides"] else (-1, -1)
        for fills in itertools.product(*[(0, 1) if depth >= 0 else (-1,) for depth in depths]):
            log_bad, log_good = (conditional_log_likelihood(theta, h, 0, nodes, depths, fills) for h in (1, -1))
            mass = (prior * np.exp(log_bad) + (1.0 - prior) * np.exp(log_good)) * weights
            posterior = expit(logit(prior) + log_bad - log_good)
            target = kappa + (1.0 - 2.0 * kappa) * posterior
            high = np.clip(np.searchsorted(beliefs, target, side="right"), 1, belief_points - 1)
            upper = (target - beliefs[high - 1]) / (beliefs[high] - beliefs[high - 1])
            np.add.at(kernels[action], (source, high - 1), mass * (1.0 - upper))
            np.add.at(kernels[action], (source, high), mass * upper)
    rewards = beliefs * r_bad[:, None] + (1.0 - beliefs) * r_good[:, None]
    value = np.zeros(belief_points)
    for _ in range(int(horizon)):
        value = np.max(rewards + kernels @ value, axis=0)
    full_information = horizon * 0.5 * (np.max(r_bad) + np.max(r_good))
    return float(full_information - np.interp(0.5, beliefs, value))


def switching_regret_bound(theta: float = .35, kappa: float = .02, horizon: int = 300) -> dict:
    """Non-asymptotic switching-regime Bayesian regret lower bound against full information.

    Combines two exact inequalities for any causal policy on the T-period
    reset switching model (Markov flip rate kappa in (0, 1/2), fixed x=0):
      1. Tracking-error floor via Mrs. Gerber's Lemma (Wyner-Ziv 1973):
         H(H_{t+1} | F_{t+1}) >= h_2(kappa * h_2^{-1}(max(0, H(H_t | F_t) - I_t))),
         with per-step Bayes regret >= gamma * h_2^{-1}(H(H_t | F_t)),
         where gamma = 2 * g_step(1/2) = min_a [Delta_+(a) + Delta_-(a)].
      2. Probing-cost inequality via concavity of mutual information in belief:
         I(H_t; O_t | F_t, A_t=a) <= b_t * D_a <= (b_t * Delta_+(a)) / eta,
         implying R_T >= eta * T * I_bar alongside R_T >= gamma * T * h_2^{-1}(u*(kappa, I_bar)).
    """
    _switching_check(theta, kappa, horizon)
    horizon = int(horizon)
    rows = action_table(theta)
    r_bad = np.array([row["reward_bad"] for row in rows], dtype=float)
    r_good = np.array([row["reward_good"] for row in rows], dtype=float)
    r_bad_star = float(np.max(r_bad))
    r_good_star = float(np.max(r_good))
    # Concave one-step regret minorant slope gamma = min_a [Delta_+(a) + Delta_-(a)].
    gamma = float(np.min((r_bad_star - r_bad) + (r_good_star - r_good)))
    informative = [row for row in rows if row["sides"] > 0]
    eta = min((r_bad_star - row["reward_bad"]) / row["kl_bad_good"] for row in informative)
    if eta <= 0.0 or gamma <= 0.0:
        raise ValueError("This theta does not satisfy positive bad-regime learning cost")
    capacities = [channel_capacity(theta, a) for a in range(11)]
    c_max = max(capacities)
    c_max_action = int(np.argmax(capacities))

    # Bound 1: Exact finite-T Mrs. Gerber tracking floor at full channel capacity.
    u = math.log(2.0)
    bayes_error_sum = 0.0
    for _ in range(horizon):
        bayes_error_sum += _binary_entropy_inv(u)
        u = _binary_entropy(_bsc_convolution(kappa, _binary_entropy_inv(max(0.0, u - c_max))))
    tracking_lb = gamma * bayes_error_sum

    # Bound 2: Stationary-average probing-cost vs tracking-error trade-off.
    def f_cost(rate: float) -> float:
        return eta * horizon * rate

    def f_track(rate: float) -> float:
        return gamma * horizon * _binary_entropy_inv(_mgl_stationary_entropy(kappa, rate))

    if f_cost(c_max) <= f_track(c_max):
        tradeoff_lb = f_track(c_max)
        optimal_rate = c_max
    else:
        lo, hi = 0.0, c_max
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f_cost(mid) < f_track(mid):
                lo = mid
            else:
                hi = mid
        tradeoff_lb = min(f_cost(hi), f_track(lo))
        optimal_rate = 0.5 * (lo + hi)

    lower_bound = max(tracking_lb, tradeoff_lb)
    return {
        "theta": float(theta),
        "kappa": float(kappa),
        "horizon": horizon,
        "expected_switches": float((horizon - 1) * kappa),
        "concave_regret_slope": gamma,
        "minimum_cost_per_nat": float(eta),
        "max_channel_capacity": float(c_max),
        "max_channel_capacity_action": c_max_action,
        "tracking_lower_bound": float(tracking_lb),
        "tradeoff_lower_bound": float(tradeoff_lb),
        "optimal_info_rate": float(optimal_rate),
        "regret_lower_bound": float(lower_bound),
        "per_period_lower_bound": float(lower_bound / horizon),
        "one_step_delay_floor": float(gamma * (0.5 + (horizon - 1) * kappa)),
    }


def simulate_identification(
    theta: float = .35,
    delta: float = .05,
    repeats: int = 40_000,
    seed: int = 2026092404,
) -> dict:
    """Stopped deep-two-sided likelihood-ratio test, using raw potential normals.

    Quote both deep sides while |log(dP_bad/dP_good)| < log(2/delta),
    then abstain for the remainder of a fixed number of reset opportunities.
    A finite-horizon sign decision completes the procedure. The risk bound
    exp(-boundary)+affinity**horizon follows from a stopped likelihood-ratio
    martingale and a fixed-horizon Chernoff inequality, derived in the appendix.
    The affinity used to choose the illustrative horizon is numerical.
    """
    constants = reduction_constants(theta, delta)
    affinity = constants["deep_two_sided_affinity"]
    # Extra two periods and a small numerical buffer protect against ordinary
    # floating-point integration discrepancies, without claiming certification.
    numerical_affinity_upper = affinity + max(1e-12, 10 * constants["quadrature_error_estimates"]["affinity"])
    horizon = math.ceil(math.log(delta / 2) / math.log(numerical_affinity_upper)) + 2
    boundary = math.log(2 / delta)
    outcomes = []
    rows = action_table(theta)
    quote_row = rows[8]
    child_seeds = np.random.SeedSequence(seed).spawn(2)
    threshold = ndtri(expit(-1.0))
    scale = math.sqrt(1 - theta * theta)
    for regime, sequence in zip((1, -1), child_seeds):
        rng = np.random.default_rng(sequence)
        llr = np.zeros(repeats)
        pnl = np.zeros(repeats)
        counts = np.zeros(repeats, dtype=np.int64)
        stopped = np.zeros(repeats, dtype=bool)
        for _ in range(horizon):
            selected = ~stopped
            n_active = int(np.sum(selected))
            if n_active == 0:
                break
            z, ub, ua = rng.standard_normal((3, n_active))
            fb = (regime * theta * z + scale * ub <= threshold).astype(np.int8)
            fa = (-regime * theta * z + scale * ua <= threshold).astype(np.int8)
            lp = conditional_log_likelihood(theta, 1, 0, z, (1, 1), (fb, fa))
            lm = conditional_log_likelihood(theta, -1, 0, z, (1, 1), (fb, fa))
            llr[selected] += lp - lm
            dq = fb - fa
            pnl[selected] += (fb + fa) * (.05 - .001) + dq * .30 * z - np.abs(dq) * _LIQ
            counts[selected] += 1
            stopped |= np.abs(llr) >= boundary
        wrong = llr < 0 if regime == 1 else llr >= 0
        rate = float(np.mean(wrong))
        actual_llr = regime * llr
        kl_compensator = counts * quote_row["kl_bad_good"]
        reward_mean = quote_row["reward_bad"] if regime == 1 else quote_row["reward_good"]
        pnl_compensator = counts * reward_mean
        result = {
            "regime": regime,
            "repeats": repeats,
            "error_rate": rate,
            "error_se": math.sqrt(rate * (1 - rate) / repeats),
            "mean_quoted_periods": float(np.mean(counts)),
            "mean_submitted_sides": float(2 * np.mean(counts)),
            "horizon_censoring_rate": float(np.mean(~stopped)),
            "mean_log_likelihood_ratio": float(np.mean(actual_llr)),
            "expected_kl_from_counts": float(np.mean(kl_compensator)),
            "kl_martingale_se": float(np.std(actual_llr - kl_compensator, ddof=1) / math.sqrt(repeats)),
            "mean_pnl": float(np.mean(pnl)),
            "pnl_se": float(np.std(pnl, ddof=1) / math.sqrt(repeats)),
            "expected_pnl_from_counts": float(np.mean(pnl_compensator)),
            "pnl_martingale_se": float(np.std(pnl - pnl_compensator, ddof=1) / math.sqrt(repeats)),
        }
        result["expected_regret_from_counts"] = (
            float(-np.mean(pnl_compensator))
            if regime == 1
            else float(horizon * constants["optimal_good_reward"] - np.mean(pnl_compensator))
        )
        outcomes.append(result)
    return {
        "policy": (
            "Quote both deep sides until the log-likelihood-ratio hits "
            "+/-log(2/delta), then abstain; classify at the fixed horizon"
        ),
        "theta": theta,
        "delta": delta,
        "seed": seed,
        "boundary": boundary,
        "horizon_opportunities": horizon,
        "affinity": affinity,
        "risk_bound_formula": "exp(-boundary) + affinity**horizon",
        "risk_bound_numerical": math.exp(-boundary) + affinity ** horizon,
        "scope_note": (
            "An identification experiment, not a proposed profit-maximising policy. "
            "Risk formula is analytic; numeric affinity is quadrature, not a certificate."
        ),
        "environments": outcomes,
    }
