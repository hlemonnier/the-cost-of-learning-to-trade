"""Finite-horizon control with scalar Bayesian beliefs and checked quadrature.

The exact model is integrated numerically: this is an approximation to its
continuous-belief Bellman recursion, not a certified optimum. Verification and
failure modes were specified before implementation in verification/verify_control.py
and report/control_notes.md.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from scipy import sparse
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri, roots_hermitenorm

from .model import (
    ACTIONS, CP, CT, DEPTH, H, K, LAMBDA, MU, REGIME_MODES, SIGMA,
    admissible, fill_probability, regime_mean_rho,
)
from .numerics import (CONTROL_FORMAT_VERSION, stable_argmax, numerical_contract,
                       source_fingerprint, build_fingerprint, file_sha256,
                       artifact_fingerprint, control_key)


MODES = frozenset(("active", "noinfo", "independent", "taker", "full", "voi1"))
BELIEF_GRIDS = frozenset(("chebyshev", "uniform"))


def make_belief_grid(belief_points, grid="chebyshev", mode="active"):
    """Construct a strictly increasing [0, 1] belief grid.

    Chebyshev-Lobatto nodes cluster quadratically near 0 and 1, resolving
    stationary boundary regions [kappa, 1 - kappa] without uniform grid blowup.
    """
    if mode == "full":
        return np.array([0.0, 1.0], dtype=np.float64)
    if grid not in BELIEF_GRIDS:
        raise ValueError(f"Unknown belief grid {grid!r}; expected one of {sorted(BELIEF_GRIDS)}")
    if (isinstance(belief_points, (bool, np.bool_))
            or not isinstance(belief_points, (int, np.integer))
            or belief_points < 2):
        raise ValueError("belief_points must be an integer >= 2")
    n = int(belief_points)
    if grid == "uniform":
        return np.linspace(0.0, 1.0, n, dtype=np.float64)
    nodes = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float64)))
    nodes[0] = 0.0
    nodes[-1] = 1.0
    if n % 2 == 1:
        nodes[n // 2] = 0.5
    return nodes


@dataclass
class ControlSolution:
    theta: float
    kappa: float
    horizon: int
    qmax: int
    quadrature_points: int
    mode: str
    beliefs: np.ndarray
    values: np.ndarray
    q_values: np.ndarray
    metadata: dict
    artifact: dict | None = None
    belief_grid: str = "chebyshev"
    turnpike_horizon: int | None = None
    turnpike_gain: float = 0.0
    regime_mode: str = "symmetric"

    def save(self, path):
        save_control(path, self)

    @property
    def stored_horizon(self):
        return int(self.values.shape[0] - 1)

    def value_at(self, remaining):
        """Return V[remaining], reconstructing shifted turnpike horizons when compressed."""
        if not isinstance(remaining, (int, np.integer)) or not 0 <= remaining <= self.horizon:
            raise ValueError("remaining must lie in 0..horizon")
        if remaining <= self.stored_horizon:
            return self.values[remaining]
        return self.values[self.stored_horizon] + (remaining - self.stored_horizon) * self.turnpike_gain

    def q_at(self, remaining):
        """Return Q[remaining], reconstructing shifted turnpike horizons when compressed."""
        if not isinstance(remaining, (int, np.integer)) or not 1 <= remaining <= self.horizon:
            raise ValueError("remaining must lie in 1..horizon")
        if remaining <= self.stored_horizon:
            return self.q_values[remaining]
        shift = (remaining - self.stored_horizon) * self.turnpike_gain
        base = self.q_values[self.stored_horizon]
        return np.where(np.isneginf(base), -np.inf, base + shift)

    def initial_value(self, q=0, x=0, belief=0.5):
        """Interpolate V[horizon](q, x, belief)."""
        v = self.value_at(self.horizon)[q + self.qmax, x + 1]
        return float(np.interp(belief, self.beliefs, v))


def _observation_log_outcomes(x, action, theta, nodes, regime_mode="symmetric"):
    """Return (inventory change, log L_minus(z), log L_plus(z)) for every visible outcome."""
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"Unknown regime_mode {regime_mode!r}; expected one of {sorted(REGIME_MODES)}")
    if action >= 9:
        zeros = np.zeros_like(nodes, dtype=np.float64)
        yield (1 if action == 9 else -1), zeros, zeros
        return
    submitted = [(s, int(k)) for s, k in zip((1, -1), ACTIONS[action]) if k >= 0]
    scale = np.sqrt(1 - theta * theta)
    thresholds = [float(ndtri(fill_probability(x, s, k))) for s, k in submitted]
    for bits in range(1 << len(submitted)):
        log_lm = np.zeros_like(nodes, dtype=np.float64)
        log_lp = np.zeros_like(nodes, dtype=np.float64)
        dq = 0
        for j, ((side, _), threshold) in enumerate(zip(submitted, thresholds)):
            filled = (bits >> j) & 1
            dq += side * filled
            direction = 1 if filled else -1
            # log_ndtr(-u) preserves deep-tail likelihoods without premature underflow.
            if regime_mode == "symmetric":
                log_lm += log_ndtr(direction * (threshold + theta * side * nodes) / scale)
            else:
                log_lm += float(log_ndtr(direction * threshold))
            log_lp += log_ndtr(direction * (threshold - theta * side * nodes) / scale)
        yield dq, log_lm, log_lp


def _observation_outcomes(x, action, theta, nodes, regime_mode="symmetric"):
    """Return (inventory change, L_minus(z), L_plus(z)) for every visible outcome."""
    for dq, log_lm, log_lp in _observation_log_outcomes(x, action, theta, nodes, regime_mode=regime_mode):
        yield dq, np.exp(log_lm), np.exp(log_lp)


def _both_fill_probability(x, bid_depth, ask_depth, theta, nodes, weights):
    """Exact scalar unconditional P(F_bid=1, F_ask=1 | x, depths, theta)."""
    p_bid = float(fill_probability(x, 1, bid_depth))
    p_ask = float(fill_probability(x, -1, ask_depth))
    if theta == 0.0:
        return p_bid * p_ask
    a_bid = float(ndtri(p_bid))
    a_ask = float(ndtri(p_ask))
    scale = np.sqrt(1.0 - theta * theta)
    # Sign-invariant under H -> -H by symmetry z -> -z of standard normal.
    prob = ndtr((a_bid - theta * nodes) / scale) * ndtr((a_ask + theta * nodes) / scale)
    return float(np.clip(np.dot(weights, prob), 0.0, min(p_bid, p_ask)))


def _nonactive_dq_outcomes(x, action, theta, beliefs, nodes, weights, regime_mode="symmetric"):
    """Exact (dq, prob_by_belief) pairs for non-active modes (scalar quadrature)."""
    nb = len(beliefs)
    if action == 0:
        return ((0, np.ones(nb, dtype=np.float64)),)
    if action >= 9:
        return ((1 if action == 9 else -1, np.ones(nb, dtype=np.float64)),)
    bid_depth, ask_depth = int(ACTIONS[action, 0]), int(ACTIONS[action, 1])
    if bid_depth >= 0 and ask_depth >= 0:
        p_bid = float(fill_probability(x, 1, bid_depth))
        p_ask = float(fill_probability(x, -1, ask_depth))
        p_both_toxic = _both_fill_probability(x, bid_depth, ask_depth, theta, nodes, weights)
        if regime_mode == "symmetric":
            p_both = np.full(nb, p_both_toxic, dtype=np.float64)
        else:
            p_both = (1.0 - beliefs) * (p_bid * p_ask) + beliefs * p_both_toxic
        return (
            (0, np.maximum(0.0, 1.0 - p_bid - p_ask + 2.0 * p_both)),
            (1, np.maximum(0.0, p_bid - p_both)),
            (-1, np.maximum(0.0, p_ask - p_both)),
        )
    if bid_depth >= 0:
        p = float(fill_probability(x, 1, bid_depth))
        return ((0, np.full(nb, 1.0 - p, dtype=np.float64)), (1, np.full(nb, p, dtype=np.float64)))
    p = float(fill_probability(x, -1, ask_depth))
    return ((0, np.full(nb, 1.0 - p, dtype=np.float64)), (-1, np.full(nb, p, dtype=np.float64)))


def _scalar_dq_outcomes(x, action, theta, nodes, weights):
    """Exact unconditional (dq, prob) pairs for non-active modes (no belief dependence)."""
    if action == 0:
        return ((0, 1.0),)
    if action >= 9:
        return ((1 if action == 9 else -1, 1.0),)
    bid_depth, ask_depth = int(ACTIONS[action, 0]), int(ACTIONS[action, 1])
    if bid_depth >= 0 and ask_depth >= 0:
        p_bid = float(fill_probability(x, 1, bid_depth))
        p_ask = float(fill_probability(x, -1, ask_depth))
        p_both = _both_fill_probability(x, bid_depth, ask_depth, theta, nodes, weights)
        return (
            (0, max(0.0, 1.0 - p_bid - p_ask + 2.0 * p_both)),
            (1, max(0.0, p_bid - p_both)),
            (-1, max(0.0, p_ask - p_both)),
        )
    if bid_depth >= 0:
        p = float(fill_probability(x, 1, bid_depth))
        return ((0, 1.0 - p), (1, p))
    p = float(fill_probability(x, -1, ask_depth))
    return ((0, 1.0 - p), (-1, p))


def _interpolate_belief_targets(beliefs, target, mass):
    """Build sparse CSR transition on any strictly increasing [0, 1] belief grid."""
    count = len(beliefs)
    clipped = np.clip(target, beliefs[0], beliefs[-1])
    high = np.clip(np.searchsorted(beliefs, clipped, side="right"), 1, count - 1)
    low = high - 1
    upper = (clipped - beliefs[low]) / (beliefs[high] - beliefs[low])
    rows = np.broadcast_to(np.arange(count)[:, None], mass.shape).ravel()
    cols = np.concatenate((low.ravel(), high.ravel()))
    data = np.concatenate(((mass * (1.0 - upper)).ravel(), (mass * upper).ravel()))
    kernel = sparse.coo_matrix((data, (np.tile(rows, 2), cols)), shape=(count, count)).tocsr()
    kernel.eliminate_zeros()
    return kernel


def _belief_kernel(beliefs, kappa, log_lm, log_lp, weights, active):
    """Sparse outcome-weighted transition on belief; rows need not sum to one."""
    b = beliefs[:, None]
    lm = np.exp(log_lm)[None, :]
    lp = np.exp(log_lp)[None, :]
    mixture = (1 - b) * lm + b * lp
    if active:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_prior_m = np.log1p(-b)
            log_prior_p = np.log(b)
        log_joint_m = log_prior_m + log_lm[None, :]
        log_joint_p = log_prior_p + log_lp[None, :]
        log_ev = logsumexp(np.stack((log_joint_m, log_joint_p), axis=-1), axis=-1)
        posterior = np.where(np.isfinite(log_ev), np.exp(log_joint_p - log_ev), b)
        target = np.clip(kappa + (1 - 2 * kappa) * posterior, 0, 1)
        mass = mixture * weights[None, :]
    else:
        target = np.clip(kappa + (1 - 2 * kappa) * b, 0, 1)
        mass = (mixture @ weights)[:, None]
    return _interpolate_belief_targets(beliefs, target, mass)


def _expected_rewards(theta, qmax, beliefs, valid, regime_mode="symmetric"):
    """Analytic expected marked-wealth increment minus pre-decision risk."""
    inventory = np.arange(-qmax, qmax+1)
    rewards = np.full((len(inventory), 3, len(beliefs), 11), -np.inf)
    mean_rho = regime_mean_rho(beliefs, theta, regime_mode)
    for qi, q in enumerate(inventory):
        for xi, x in enumerate((-1, 0, 1)):
            base = q*MU*x-LAMBDA*q*q
            for action in np.flatnonzero(valid[qi]):
                if action >= 9:
                    side = 1 if action == 9 else -1
                    rewards[qi, xi, :, action] = base+side*MU*x-H-CT
                else:
                    reward = np.full(len(beliefs), base, dtype=np.float64)
                    for side, depth in zip((1, -1), ACTIONS[action]):
                        if depth < 0:
                            continue
                        p = float(fill_probability(x, side, int(depth)))
                        threshold = ndtri(p)
                        density = np.exp(-0.5*threshold*threshold)/np.sqrt(2*np.pi)
                        reward += p*(H+depth*DEPTH-CP+side*MU*x)
                        reward -= SIGMA*mean_rho*density
                    rewards[qi, xi, :, action] = reward
    return rewards


def _build_operator(theta, kappa, qmax, beliefs, quadrature_points, mode, regime_mode="symmetric"):
    """Kernel acts on V averaged over next signal, avoiding threefold duplication."""
    started = time.perf_counter()
    effective_theta = 0.0 if mode == "independent" else theta
    # Non-active modes only need a scalar 1D both-fill probability integral.
    effective_quad = quadrature_points if mode == "active" else min(int(quadrature_points), 31)
    nodes, weights = roots_hermitenorm(effective_quad)
    weights = weights / np.sqrt(2 * np.pi)
    nb = len(beliefs)
    nq = 2 * qmax + 1
    valid = admissible(np.arange(-qmax, qmax + 1), qmax).copy()
    if mode == "taker":
        valid[:, 1:9] = False
    rewards = _expected_rewards(effective_theta, qmax, beliefs, valid, regime_mode=regime_mode)
    row_pieces, col_pieces, data_pieces = [], [], []
    if mode == "active":
        for xi, x in enumerate((-1, 0, 1)):
            for action in range(11):
                qs = np.flatnonzero(valid[:, action])
                if not len(qs):
                    continue
                for dq, log_lm, log_lp in _observation_log_outcomes(
                    x, action, effective_theta, nodes, regime_mode=regime_mode
                ):
                    kernel = _belief_kernel(beliefs, kappa, log_lm, log_lp, weights, True)
                    coo = kernel.tocoo()
                    for qi in qs:
                        qj = qi + dq
                        if not 0 <= qj < nq:
                            raise AssertionError("Admissibility mask admitted unsafe fill outcome")
                        row_pieces.append((qi * 3 + xi) * nb * 11 + coo.row * 11 + action)
                        col_pieces.append((qj * 3 + xi) * nb + coo.col)
                        data_pieces.append(coo.data)
    else:
        target = np.clip(kappa + (1.0 - 2.0 * kappa) * beliefs, 0.0, 1.0)[:, None]
        pred_coo = _interpolate_belief_targets(beliefs, target, np.ones((nb, 1))).tocoo()
        for xi, x in enumerate((-1, 0, 1)):
            for action in range(11):
                qs = np.flatnonzero(valid[:, action])
                if not len(qs):
                    continue
                for dq, prob in _nonactive_dq_outcomes(
                    x, action, effective_theta, beliefs, nodes, weights, regime_mode=regime_mode
                ):
                    if not np.any(prob > 0.0):
                        continue
                    scaled = pred_coo.data * prob[pred_coo.row]
                    for qi in qs:
                        qj = qi + dq
                        if not 0 <= qj < nq:
                            raise AssertionError("Admissibility mask admitted unsafe fill outcome")
                        row_pieces.append((qi * 3 + xi) * nb * 11 + pred_coo.row * 11 + action)
                        col_pieces.append((qj * 3 + xi) * nb + pred_coo.col)
                        data_pieces.append(scaled)
    nstate = nq * 3 * nb
    transition = sparse.coo_matrix(
        (np.concatenate(data_pieces), (np.concatenate(row_pieces), np.concatenate(col_pieces))),
        shape=(nstate * 11, nstate), dtype=np.float64,
    ).tocsr()
    transition.eliminate_zeros()
    mass = np.asarray(transition.sum(axis=1)).reshape(nq, 3, nb, 11)
    expected_mass = np.broadcast_to(valid[:, None, None, :], mass.shape)
    mass_error = float(np.max(np.abs(mass - expected_mass)))
    if mass_error > 1e-11:
        raise ArithmeticError(f"Transition kernel mass error {mass_error:g}")
    return transition, rewards, {
        "operator_build_seconds": time.perf_counter() - started,
        "transition_nonzeros": int(transition.nnz),
        "transition_storage_bytes": int(transition.data.nbytes + transition.indices.nbytes
                                        + transition.indptr.nbytes),
        "max_transition_mass_error": mass_error,
        "effective_planning_theta": effective_theta,
        "effective_quadrature_points": effective_quad,
    }


def _bellman_step(transition, rewards, continuation):
    # K rows are current x; columns are next x. Preserve (q,current x,b) order.
    expected_next_signal = np.einsum("xy,qyb->qxb", K, continuation, optimize=True)
    return rewards+(transition @ expected_next_signal.ravel()).reshape(rewards.shape)


def solve_control(
    theta,
    kappa,
    horizon,
    qmax,
    belief_points,
    quadrature_points,
    mode="active",
    *,
    belief_grid="chebyshev",
    turnpike_tol=None,
    regime_mode="symmetric",
):
    """Solve the declared finite-horizon approximate Bellman problem.

    q_values[n,q+qmax,x+1,bindex,a] uses periods remaining n; invalid actions
    and the unused q_values[0] are -inf. Full mode always uses beliefs [0,1],
    interpreted as observed current regimes, with exact next-regime averaging.
    When mode='voi1', computes exact 1-step active value-of-information backup
    over the fast noinfo continuation value function.
    When turnpike_tol is set (e.g. 1e-5), backward induction stops once
    span(V_n - V_{n-1}) <= turnpike_tol and optimal actions match, storing only
    the non-stationary terminal horizons plus the stationary average-reward gain.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown control mode {mode!r}; expected one of {sorted(MODES)}")
    if belief_grid not in BELIEF_GRIDS:
        raise ValueError(f"Unknown belief grid {belief_grid!r}; expected one of {sorted(BELIEF_GRIDS)}")
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"Unknown regime_mode {regime_mode!r}; expected one of {sorted(REGIME_MODES)}")
    if not (np.isfinite(theta) and 0 <= theta < 1):
        raise ValueError("theta must lie in [0,1)")
    if not (np.isfinite(kappa) and 0 <= kappa <= 1):
        raise ValueError("kappa must lie in [0,1]")
    for name, value, minimum in (("horizon", horizon, 0), ("qmax", qmax, 1),
                                  ("belief_points", belief_points, 2),
                                  ("quadrature_points", quadrature_points, 1)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if turnpike_tol is not None:
        if isinstance(turnpike_tol, (bool, np.bool_)) or not np.isfinite(turnpike_tol) or turnpike_tol <= 0:
            raise ValueError("turnpike_tol must be a positive finite float or None")
    started = time.perf_counter()
    effective_grid = "uniform" if mode == "full" else belief_grid
    beliefs = make_belief_grid(belief_points, grid=effective_grid, mode=mode)
    if mode == "voi1":
        noinfo_sol = solve_control(
            theta, kappa, horizon, qmax, belief_points, quadrature_points, "noinfo",
            belief_grid=effective_grid, turnpike_tol=turnpike_tol, regime_mode=regime_mode,
        )
        transition, rewards, metadata = _build_operator(
            theta, kappa, qmax, beliefs, quadrature_points, "active", regime_mode=regime_mode,
        )
        if noinfo_sol.turnpike_horizon is not None and noinfo_sol.stored_horizon < horizon:
            stored_horizon = min(int(horizon), noinfo_sol.stored_horizon + 1)
            turnpike_horizon = stored_horizon
            turnpike_gain = float(noinfo_sol.turnpike_gain)
        else:
            stored_horizon = int(horizon)
            turnpike_horizon = None
            turnpike_gain = 0.0
        shape = (stored_horizon + 1, 2 * qmax + 1, 3, len(beliefs))
        values = np.empty(shape, dtype=np.float64)
        q_values = np.full((*shape, 11), -np.inf, dtype=np.float64)
        values[0] = noinfo_sol.values[0]
        for remaining in range(1, stored_horizon + 1):
            q_values[remaining] = _bellman_step(transition, rewards, noinfo_sol.value_at(remaining - 1))
            chosen = stable_argmax(q_values[remaining])
            values[remaining] = np.take_along_axis(q_values[remaining], chosen[..., None], -1)[..., 0]
    else:
        shape = (horizon + 1, 2 * qmax + 1, 3, len(beliefs))
        values = np.empty(shape, dtype=np.float64)
        q_values = np.full((*shape, 11), -np.inf, dtype=np.float64)
        values[0] = -(H + CT) * np.abs(np.arange(-qmax, qmax + 1))[:, None, None]
        transition, rewards, metadata = _build_operator(
            theta, kappa, qmax, beliefs, quadrature_points, mode, regime_mode=regime_mode,
        )
        turnpike_horizon = None
        turnpike_gain = 0.0
        prev_chosen = None
        stored_horizon = int(horizon)
        for remaining in range(1, horizon + 1):
            q_values[remaining] = _bellman_step(transition, rewards, values[remaining - 1])
            chosen = stable_argmax(q_values[remaining])
            values[remaining] = np.take_along_axis(q_values[remaining], chosen[..., None], -1)[..., 0]
            if turnpike_tol is not None and remaining >= 2:
                delta = values[remaining] - values[remaining - 1]
                span = float(np.max(delta) - np.min(delta))
                if span <= turnpike_tol and np.array_equal(chosen, prev_chosen):
                    turnpike_horizon = int(remaining)
                    turnpike_gain = 0.5 * float(np.max(delta) + np.min(delta))
                    stored_horizon = turnpike_horizon
                    values = np.ascontiguousarray(values[: stored_horizon + 1])
                    q_values = np.ascontiguousarray(q_values[: stored_horizon + 1])
                    break
            prev_chosen = chosen
    grid_desc = "Chebyshev-Lobatto" if effective_grid == "chebyshev" else "uniform"
    metadata.update({
        "solve_seconds": time.perf_counter() - started,
        "table_storage_bytes": int(values.nbytes + q_values.nbytes + beliefs.nbytes),
        "approximation": f"Gauss-Hermite continuation integration; {grid_desc} linear belief interpolation",
        "belief_grid": effective_grid,
        "regime_mode": regime_mode,
        "reward_integration": "analytic expected marked-wealth increment",
        "tie_breaking": numerical_contract(),
        "requested_belief_points": int(belief_points),
        "stored_horizon": stored_horizon,
        "turnpike_tol": None if turnpike_tol is None else float(turnpike_tol),
        "turnpike_horizon": turnpike_horizon,
        "turnpike_gain": float(turnpike_gain),
        "noinfo_semantics": "prediction-only belief in planning; scalar unconditional fill quadrature",
        "full_semantics": "current regime observed, next regime averaged; no future innovation access",
    })
    return ControlSolution(
        float(theta), float(kappa), int(horizon), int(qmax), int(quadrature_points),
        mode, beliefs, values, q_values, metadata,
        belief_grid=effective_grid,
        turnpike_horizon=turnpike_horizon,
        turnpike_gain=float(turnpike_gain),
        regime_mode=regime_mode,
    )


def feedback_suppressed_q(solution, remaining):
    """Same active continuation, changing only feedback conditioning this step."""
    if solution.mode != "active":
        raise ValueError("The fixed continuation must come from an active solution")
    if not isinstance(remaining, (int, np.integer)) or not 1 <= remaining <= solution.horizon:
        raise ValueError("remaining must identify a positive solved horizon")
    transition, rewards, _ = _build_operator(
        solution.theta, solution.kappa, solution.qmax, solution.beliefs,
        solution.quadrature_points, "noinfo", regime_mode=solution.regime_mode,
    )
    return _bellman_step(transition, rewards, solution.value_at(remaining - 1))


class CacheIntegrityError(ValueError):
    """A control artifact is incomplete, stale, corrupt, or inconsistent."""


def _specification(solution):
    spec = {
        'theta': solution.theta,
        'kappa': solution.kappa,
        'horizon': solution.horizon,
        'qmax': solution.qmax,
        'mode': solution.mode,
        'belief_points': solution.metadata.get('requested_belief_points', len(solution.beliefs)),
        'quadrature_points': solution.quadrature_points,
        'belief_grid': 'uniform' if solution.mode == 'full' else solution.belief_grid,
        'turnpike_tol': solution.metadata.get('turnpike_tol'),
        'regime_mode': solution.regime_mode,
    }
    return spec


def _checked_mask(specification):
    required = {
        'theta', 'kappa', 'horizon', 'qmax', 'mode',
        'belief_points', 'quadrature_points', 'belief_grid', 'turnpike_tol', 'regime_mode',
    }
    if set(specification) != required:
        raise CacheIntegrityError('Unexpected control specification fields')
    if specification['mode'] not in MODES:
        raise CacheIntegrityError('Unknown control mode')
    if specification['belief_grid'] not in BELIEF_GRIDS:
        raise CacheIntegrityError('Unknown belief grid')
    if specification['regime_mode'] not in REGIME_MODES:
        raise CacheIntegrityError('Unknown regime_mode')
    if specification['mode'] == 'full' and specification['belief_grid'] != 'uniform':
        raise CacheIntegrityError('Full mode requires uniform 2-point endpoints')
    turnpike_tol = specification['turnpike_tol']
    if turnpike_tol is not None:
        if type(turnpike_tol) not in (int, float) or not np.isfinite(turnpike_tol) or turnpike_tol <= 0:
            raise CacheIntegrityError('Invalid specification turnpike_tol')
    for name, minimum in (('horizon', 0), ('qmax', 1), ('belief_points', 2), ('quadrature_points', 1)):
        value = specification[name]
        if type(value) is not int or value < minimum:
            raise CacheIntegrityError(f'Invalid specification {name}')
    for name, upper, closed in (('theta', 1., False), ('kappa', 1., True)):
        value = specification[name]
        out_of_range = value > upper if closed else value >= upper
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0 or out_of_range:
            raise CacheIntegrityError(f'Invalid specification {name}')
    qmax = specification['qmax']
    mask = admissible(np.arange(-qmax, qmax + 1), qmax).copy()
    if specification['mode'] == 'taker':
        mask[:, 1:9] = False
    return mask


def _check_arrays(specification, arrays, stored_horizon=None):
    valid = _checked_mask(specification)
    nb = 2 if specification['mode'] == 'full' else specification['belief_points']
    horizon = specification['horizon'] if stored_horizon is None else stored_horizon
    if type(horizon) is not int or not 0 <= horizon <= specification['horizon']:
        raise CacheIntegrityError('Invalid stored horizon')
    if specification['turnpike_tol'] is None and horizon != specification['horizon']:
        raise CacheIntegrityError('Unexpected horizon truncation without turnpike compression')
    shape = (horizon + 1, 2 * specification['qmax'] + 1, 3, nb)
    shapes = {'beliefs': (nb,), 'values': shape, 'q_values': (*shape, 11)}
    for name, array in arrays.items():
        if array.shape != shapes[name] or array.dtype != np.dtype('float64') or not array.flags.c_contiguous:
            raise CacheIntegrityError(f'{name}: incorrect shape, dtype, or memory layout')
    expected_grid = make_belief_grid(nb, grid=specification['belief_grid'], mode=specification['mode'])
    if not np.array_equal(arrays['beliefs'], expected_grid):
        raise CacheIntegrityError('Beliefs must equal the declared [0,1] grid')
    if not np.all(np.isneginf(arrays['q_values'][0])):
        raise CacheIntegrityError('Terminal Q rows must contain only -infinity')
    terminal = -(H + CT) * np.abs(np.arange(-specification['qmax'], specification['qmax'] + 1))[:, None, None]
    if not np.array_equal(arrays['values'][0], np.broadcast_to(terminal, shape[1:])):
        raise CacheIntegrityError('Incorrect terminal liquidation values')
    mask = np.broadcast_to(valid[:, None, None, :], shapes['q_values'][1:])
    # Bounded per-horizon working memory, even for large memory-mapped tables.
    for n in range(1, horizon + 1):
        q = arrays['q_values'][n]
        if not np.all(np.isfinite(q[mask])) or not np.all(np.isneginf(q[~mask])):
            raise CacheIntegrityError(f'Q legality/finite/sentinel structure failed at horizon {n}')
        selected = stable_argmax(q)
        values = np.take_along_axis(q, selected[..., None], -1)[..., 0]
        if not np.array_equal(arrays['values'][n], values):
            raise CacheIntegrityError(f'V does not equal selected-action Q at horizon {n}')
    return hashlib.sha256(np.ascontiguousarray(valid).tobytes()).hexdigest()


def save_control(path, solution, *, metadata_name='metadata.json', specification=None):
    """Publish a complete, content-bound artifact atomically; never replace one.

    Rebuilding an existing artifact requires an explicit new destination or an
    operator's deliberate removal of the old destination. No implicit repair.
    """
    path = Path(path)
    if path.exists():
        raise CacheIntegrityError(
            f'Artifact already exists: {path}; explicitly choose a new cache or remove this entry'
        )
    spec = dict(specification or _specification(solution))
    if spec != _specification(solution):
        raise CacheIntegrityError('Save specification does not match solved settings')
    arrays = {name: getattr(solution, name) for name in ('beliefs', 'values', 'q_values')}
    mask_hash = _check_arrays(spec, arrays, stored_horizon=solution.stored_horizon)
    record = {'format_version': CONTROL_FORMAT_VERSION, 'specification': spec,
              'key': control_key(spec), 'numerical_contract': numerical_contract(),
              'source': source_fingerprint(), 'build': build_fingerprint(),
              'admissibility_sha256': mask_hash, 'solver': solution.metadata,
              'seconds': solution.metadata['solve_seconds'], 'arrays': {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{path.name}-', dir=path.parent))
    try:
        for name, array in arrays.items():
            target = temporary / f'{name}.npy'
            np.save(target, array, allow_pickle=False)
            record['arrays'][name] = {'shape': list(array.shape), 'dtype': array.dtype.str,
                                     'bytes': target.stat().st_size, 'sha256': file_sha256(target)}
        record['artifact_sha256'] = artifact_fingerprint(record)
        (temporary / metadata_name).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
        if path.exists():
            raise CacheIntegrityError(f'Artifact appeared during construction: {path}')
        os.rename(temporary, path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return record


def load_control(path, mmap_mode='r', *, metadata_name='metadata.json', expected_specification=None):
    """Fail closed on stale provenance, byte corruption, or semantic mismatch."""
    path = Path(path)
    if mmap_mode not in ('r', None):
        raise CacheIntegrityError('Control artifacts may only be loaded read-only')
    try:
        record = json.loads((path / metadata_name).read_text())
        if record['format_version'] != CONTROL_FORMAT_VERSION:
            raise CacheIntegrityError('Unsupported/stale control-table format')
        spec = record['specification']
        _checked_mask(spec)
        if expected_specification is not None and spec != expected_specification:
            raise CacheIntegrityError('Cache settings do not match requested settings')
        if record['key'] != control_key(spec):
            raise CacheIntegrityError('Cache logical key does not match settings')
        for name, expected in (('numerical_contract', numerical_contract()),
                               ('source', source_fingerprint()), ('build', build_fingerprint())):
            if record[name] != expected:
                raise CacheIntegrityError(f'Stale or modified {name} provenance')
        if record['artifact_sha256'] != artifact_fingerprint(record):
            raise CacheIntegrityError('Artifact metadata digest mismatch')
        if set(record['arrays']) != {'beliefs', 'values', 'q_values'}:
            raise CacheIntegrityError('Missing or unexpected array declarations')
        arrays = {}
        for name, declared in record['arrays'].items():
            file = path / f'{name}.npy'
            if file.stat().st_size != declared['bytes'] or file_sha256(file) != declared['sha256']:
                raise CacheIntegrityError(f'{name}: byte digest or size mismatch')
            array = np.load(file, mmap_mode=mmap_mode, allow_pickle=False)
            if list(array.shape) != declared['shape'] or array.dtype.str != declared['dtype']:
                raise CacheIntegrityError(f'{name}: array/header metadata mismatch')
            array.setflags(write=False)
            arrays[name] = array
        solver_meta = record['solver']
        stored_horizon = solver_meta.get('stored_horizon', spec['horizon'])
        if _check_arrays(spec, arrays, stored_horizon=stored_horizon) != record['admissibility_sha256']:
            raise CacheIntegrityError('Admissibility-mask digest mismatch')
        args = {
            key: value for key, value in spec.items()
            if key not in ('belief_points', 'turnpike_tol')
        }
        return ControlSolution(
            **args,
            **arrays,
            metadata=solver_meta,
            artifact=record,
            turnpike_horizon=solver_meta.get('turnpike_horizon'),
            turnpike_gain=float(solver_meta.get('turnpike_gain', 0.0)),
        )
    except CacheIntegrityError:
        raise
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise CacheIntegrityError(f'Invalid or incomplete control artifact {path}: {exc}') from exc
