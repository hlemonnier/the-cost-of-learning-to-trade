"""Compact generalized two-model joint-belief Bellman DP solver.

Maintains a joint belief over four latent states:
    (M0, H=-1), (M0, H=+1), (M1, H=-1), (M1, H=+1)
represented in product coordinates ``(w, b0, b1)`` where ``w = P(M0)`` and
``b_m = P(H=+1 | M_m)``.

Key design upgrades over the legacy dense-table prototype:
1. Supports arbitrary two-model pairs ``(theta_0, kappa_0)`` vs
   ``(theta_1, kappa_1)`` (both second-order persistence uncertainty and
   first-order toxicity uncertainty).
2. Supports both ``symmetric`` (``rho in {-theta, +theta}``) and realistic
   ``benign_toxic`` (``rho in {0, +theta}``) adverse-selection regimes.
3. Supports ``uniform``, ``endpoint_sine`` (uniform weight + Chebyshev-Lobatto
   conditional beliefs), and full ``chebyshev`` (Chebyshev-Lobatto on all three
   axes) physical belief meshes with exact multilinear barycentric interpolation.
4. Stores optimal policies as compact ``int8`` tables (88x smaller than dense
   float64 Q-tables) with exact lossless turnpike horizon compression.
5. Computes delayed-revelation relaxations (U0, U1, U2, U3) AND exact
   zero-variance DP policy evaluations of ``weighted_q``, ``frozen_model``,
   and ``no_feedback`` on the true joint-belief Bayes operator.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.special import log_ndtr, logsumexp, ndtri, roots_hermitenorm

from ..model import (
    ACTIONS,
    CP,
    CT,
    DEPTH,
    LAMBDA,
    MU,
    SIGMA,
    H,
    K,
    admissible,
    fill_probability,
)
from ..numerics import stable_argmax

BELIEF_GEOMETRIES = ("uniform", "endpoint_sine", "chebyshev")
REGIME_MODES = ("symmetric", "benign_toxic")
UPDATE_MODES = ("bayes", "frozen_model", "no_feedback")
VALUE_KINDS = (
    "bayes",
    "reveal1",
    "reveal2",
    "reveal3",
    "frozen_model",
    "no_feedback",
)
POLICY_KINDS = ("bayes", "weighted_q", "frozen_model", "no_feedback")


def _validate_int(name: str, value: object, minimum: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _regime_rhos(theta: float, regime_mode: str) -> tuple[float, float]:
    """Return ``(rho_minus, rho_plus)`` for hidden signs ``(-1, +1)``."""
    if regime_mode == "symmetric":
        return (-float(theta), float(theta))
    if regime_mode == "benign_toxic":
        return (0.0, float(theta))
    raise ValueError(f"regime_mode must be one of {REGIME_MODES}")


@dataclass(frozen=True)
class JointSolverSpec:
    """Configuration for a generalized two-model joint-belief DP solve."""

    thetas: tuple[float, float] = (0.35, 0.35)
    kappas: tuple[float, float] = (0.002, 0.10)
    horizon: int = 30
    qmax: int = 2
    weight_points: int = 17
    belief_points: int = 33
    quadrature_points: int = 21
    known_belief_points: int = 161
    known_quadrature_points: int = 61
    belief_geometry: str = "endpoint_sine"
    regime_mode: str = "symmetric"

    def __post_init__(self) -> None:
        thetas = tuple(float(t) for t in self.thetas)
        kappas = tuple(float(k) for k in self.kappas)
        if (
            len(thetas) != 2
            or not np.isfinite(thetas).all()
            or min(thetas) < 0.0
            or max(thetas) >= 1.0
        ):
            raise ValueError("thetas must be two finite values in [0, 1)")
        if (
            len(kappas) != 2
            or not np.isfinite(kappas).all()
            or min(kappas) < 0.0
            or max(kappas) > 1.0
        ):
            raise ValueError("kappas must be two finite values in [0, 1]")
        object.__setattr__(self, "thetas", thetas)
        object.__setattr__(self, "kappas", kappas)
        if self.belief_geometry not in BELIEF_GEOMETRIES:
            raise ValueError(f"belief_geometry must be one of {BELIEF_GEOMETRIES}")
        if self.regime_mode not in REGIME_MODES:
            raise ValueError(f"regime_mode must be one of {REGIME_MODES}")
        for name, lower in (
            ("horizon", 0),
            ("qmax", 1),
            ("weight_points", 2),
            ("belief_points", 2),
            ("quadrature_points", 1),
            ("known_belief_points", 2),
            ("known_quadrature_points", 1),
        ):
            object.__setattr__(self, name, _validate_int(name, getattr(self, name), lower))

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        return (self.weight_points, self.belief_points, self.belief_points)

    @property
    def grid_size(self) -> int:
        return int(self.weight_points * self.belief_points * self.belief_points)


def _chebyshev_unit_axis(count: int) -> np.ndarray:
    """Symmetric Chebyshev-Lobatto nodes on ``[0, 1]`` (exact 0, 0.5, 1)."""
    u = np.linspace(0.0, 1.0, count, dtype=np.float64)
    axis = np.sin(0.5 * np.pi * u) ** 2
    axis[count // 2 :] = 1.0 - axis[: (count + 1) // 2][::-1]
    axis[0] = 0.0
    axis[-1] = 1.0
    if count % 2 == 1:
        axis[count // 2] = 0.5
    axis.flags.writeable = False
    return axis


@lru_cache(maxsize=64)
def grid_axes(spec: JointSolverSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return immutable physical probability axes ``(w, b0, b1)``."""
    if spec.belief_geometry == "uniform":
        w_axis = np.linspace(0.0, 1.0, spec.weight_points, dtype=np.float64)
        b_axis = np.linspace(0.0, 1.0, spec.belief_points, dtype=np.float64)
    elif spec.belief_geometry == "endpoint_sine":
        w_axis = np.linspace(0.0, 1.0, spec.weight_points, dtype=np.float64)
        b_axis = _chebyshev_unit_axis(spec.belief_points)
    else:
        w_axis = _chebyshev_unit_axis(spec.weight_points)
        b_axis = _chebyshev_unit_axis(spec.belief_points)
    w_axis.flags.writeable = False
    b_axis.flags.writeable = False
    return w_axis, b_axis, b_axis


def grid_coordinates(spec: JointSolverSpec) -> np.ndarray:
    """Return ``(grid_size, 3)`` flattened physical coordinates ``(w, b0, b1)``."""
    axes = grid_axes(spec)
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _validated_joint(joint: np.ndarray) -> np.ndarray:
    p = np.asarray(joint, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] != 4 or not np.isfinite(p).all() or np.any(p < 0.0):
        raise ValueError("joint belief must be finite nonnegative with last axis 4")
    mass = p.sum(axis=-1, keepdims=True)
    if np.any(np.abs(mass - 1.0) > 1e-10):
        raise ValueError("joint probabilities must sum to one")
    return p / mass


def coordinates_to_joint(coordinates: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` product coordinates ``(w, b0, b1)`` to ``(..., 4)``."""
    c = np.asarray(coordinates, dtype=np.float64)
    if (
        c.ndim < 1
        or c.shape[-1] != 3
        or not np.isfinite(c).all()
        or np.any((c < 0.0) | (c > 1.0))
    ):
        raise ValueError("coordinates must have last axis 3 and lie in [0, 1]")
    w, b0, b1 = np.moveaxis(c, -1, 0)
    return np.stack((w * (1.0 - b0), w * b0, (1.0 - w) * (1.0 - b1), (1.0 - w) * b1), axis=-1)


def joint_to_coordinates(joint: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` joint beliefs to ``(..., 3)`` ``(w, b0, b1)``."""
    p = _validated_joint(joint)
    w0 = p[..., 0] + p[..., 1]
    w1 = p[..., 2] + p[..., 3]
    b0 = np.divide(p[..., 1], w0, out=np.full_like(w0, 0.5), where=w0 > 0.0)
    b1 = np.divide(p[..., 3], w1, out=np.full_like(w1, 0.5), where=w1 > 0.0)
    return np.stack((w0, b0, b1), axis=-1)


def _corners(
    coordinates: np.ndarray,
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
):
    """Yield 8 nonnegative physical-coordinate trilinear corner ``(col, weight)`` pairs."""
    physical = np.clip(np.asarray(coordinates, dtype=np.float64), 0.0, 1.0)
    b_len = len(axes[1])
    cells = []
    fracs = []
    for idx, axis in enumerate(axes):
        pos = physical[..., idx]
        cell = np.clip(np.searchsorted(axis, pos, side="right") - 1, 0, len(axis) - 2)
        cells.append(cell)
        fracs.append((pos - axis[cell]) / (axis[cell + 1] - axis[cell]))
    low = np.stack(cells, axis=-1)
    frac = np.stack(fracs, axis=-1)
    for dw in (0, 1):
        for db0 in (0, 1):
            for db1 in (0, 1):
                col = ((low[..., 0] + dw) * b_len + low[..., 1] + db0) * b_len + low[..., 2] + db1
                wt = frac[..., 0] if dw else (1.0 - frac[..., 0])
                wt = wt * (frac[..., 1] if db0 else (1.0 - frac[..., 1]))
                wt = wt * (frac[..., 2] if db1 else (1.0 - frac[..., 2]))
                yield col, wt


def _nearest_grid_index(
    coordinates: np.ndarray,
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Map physical ``(..., 3)`` coordinates to nearest flattened grid node indices."""
    physical = np.clip(np.asarray(coordinates, dtype=np.float64), 0.0, 1.0)
    b_len = len(axes[1])
    idx_list = []
    for dim, axis in enumerate(axes):
        pos = physical[..., dim]
        hi = np.clip(np.searchsorted(axis, pos, side="left"), 1, len(axis) - 1)
        lo = hi - 1
        choose_hi = (pos - axis[lo]) > (axis[hi] - pos)
        idx_list.append(np.where(choose_hi, hi, lo))
    return (idx_list[0] * b_len + idx_list[1]) * b_len + idx_list[2]


def observation_log_likelihood_general(
    signal: np.ndarray,
    return_: np.ndarray,
    actions: np.ndarray,
    fills: np.ndarray,
    candidate_theta: np.ndarray | tuple[float, ...],
    regime_mode: str = "symmetric",
) -> np.ndarray:
    """Compute ``log P(selected fills | return, model, H_t, action)``.

    Supports arbitrary candidate ``theta`` vectors and both ``symmetric``
    (``rho in {-theta, +theta}``) and ``benign_toxic`` (``rho in {0, +theta}``).
    Output shape is ``(episodes, models, 2)`` with hidden signs ``(-1, +1)``.
    """
    thetas = np.atleast_1d(np.asarray(candidate_theta, dtype=np.float64))
    if (
        thetas.ndim != 1
        or thetas.size < 1
        or not np.isfinite(thetas).all()
        or np.any((thetas < 0.0) | (thetas >= 1.0))
    ):
        raise ValueError("candidate_theta must be nonempty and in [0, 1)")
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"regime_mode must be one of {REGIME_MODES}")

    x = np.atleast_1d(np.asarray(signal))
    r = np.atleast_1d(np.asarray(return_, dtype=np.float64))
    act = np.atleast_1d(np.asarray(actions))
    fl = np.asarray(fills)
    if x.ndim != 1 or r.shape != x.shape or act.shape != x.shape or fl.shape != x.shape + (2,):
        raise ValueError("public feedback dimensions do not match")
    if not np.isin(x, (-1, 0, 1)).all() or not np.isfinite(r).all():
        raise ValueError("invalid public signal or return")
    if not np.issubdtype(act.dtype, np.integer) or np.any((act < 0) | (act > 10)):
        raise ValueError("invalid action IDs")
    depths = ACTIONS[act]
    submitted = depths >= 0
    if not np.all(fl[~submitted] == -1) or not np.isin(fl[submitted], (0, 1)).all():
        raise ValueError("fill masks must distinguish unsubmitted -1 from observed 0/1")

    z = (r - MU * x) / SIGMA
    rho = np.stack([_regime_rhos(float(th), regime_mode) for th in thetas], axis=0)
    scale = np.sqrt(1.0 - rho * rho)[None, :, :]
    ll = np.zeros((len(x), len(thetas), 2), dtype=np.float64)
    for side_idx, side in enumerate((1, -1)):
        thr = ndtri(fill_probability(x, side, np.maximum(depths[:, side_idx], 0)))
        std = (thr[:, None, None] - z[:, None, None] * side * rho[None, :, :]) / scale
        signed = np.where(fl[:, side_idx, None, None] == 1, std, -std)
        contrib = log_ndtr(signed)
        ll += np.where(submitted[:, side_idx, None, None], contrib, 0.0)
    return ll


def filter_step_general(
    beliefs: np.ndarray,
    log_weights: np.ndarray,
    signal: np.ndarray,
    return_: np.ndarray,
    actions: np.ndarray,
    fills: np.ndarray,
    thetas: tuple[float, ...] | np.ndarray,
    kappas: tuple[float, ...] | np.ndarray,
    regime_mode: str = "symmetric",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact log-space multi-model filter step for arbitrary ``(thetas, kappas)``."""
    b = np.asarray(beliefs, dtype=np.float64)
    lw = np.asarray(log_weights, dtype=np.float64)
    k = np.atleast_1d(np.asarray(kappas, dtype=np.float64))
    ll = observation_log_likelihood_general(signal, return_, actions, fills, thetas, regime_mode)
    if b.shape != ll.shape[:2] or lw.shape != b.shape or k.shape != (b.shape[1],):
        raise ValueError("beliefs, log_weights, and model counts must match")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_prior = np.stack((np.log1p(-b), np.log(b)), axis=-1)
    log_joint = log_prior + ll
    model_log_ev = logsumexp(log_joint, axis=-1)
    post_b = np.exp(log_joint[..., 1] - model_log_ev)
    next_b = np.clip(k[None, :] + (1.0 - 2.0 * k[None, :]) * post_b, 0.0, 1.0)
    prior_lw = lw - logsumexp(lw, axis=1, keepdims=True)
    joint_lw = prior_lw + model_log_ev
    pred_ll = logsumexp(joint_lw, axis=1)
    return next_b, joint_lw - pred_ll[:, None], pred_ll


def update_joint(
    joint: np.ndarray,
    signal: np.ndarray,
    return_: np.ndarray,
    actions: np.ndarray,
    fills: np.ndarray,
    thetas: tuple[float, float] = (0.35, 0.35),
    kappas: tuple[float, float] = (0.002, 0.10),
    mode: str = "bayes",
    regime_mode: str = "symmetric",
) -> np.ndarray:
    """Condition four-state joint belief on selected feedback, then predict ``H_{t+1}``."""
    if mode not in UPDATE_MODES:
        raise ValueError(f"unknown update mode {mode!r}")
    spec = JointSolverSpec(thetas=thetas, kappas=kappas, horizon=0, regime_mode=regime_mode)
    p = _validated_joint(joint)
    orig_shape = p.shape
    p_flat = p.reshape(-1, 4)
    ll = observation_log_likelihood_general(
        np.asarray(signal).reshape(-1),
        np.asarray(return_, dtype=np.float64).reshape(-1),
        np.asarray(actions).reshape(-1),
        np.asarray(fills).reshape(-1, 2),
        spec.thetas,
        spec.regime_mode,
    )
    if len(ll) != len(p_flat):
        raise ValueError("feedback count must equal joint belief count")
    coords = joint_to_coordinates(p_flat)
    prior_w = np.stack((coords[:, 0], 1.0 - coords[:, 0]), axis=1)
    b = coords[:, 1:]
    if mode == "no_feedback":
        weights = prior_w
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_b = np.stack((np.log1p(-b), np.log(b)), axis=-1)
        log_cond = log_b + ll
        log_ev = logsumexp(log_cond, axis=-1)
        cond_post = np.exp(log_cond[..., 1] - log_ev)
        if mode == "frozen_model":
            weights = prior_w
            b = np.where(np.isfinite(log_ev), cond_post, b)
        else:
            with np.errstate(divide="ignore"):
                log_w = np.log(prior_w)
            log_joint_w = log_w + log_ev
            log_mass = logsumexp(log_joint_w, axis=1)
            if not np.isfinite(log_mass).all():
                raise ArithmeticError("observation has zero probability under joint prior")
            weights = np.exp(log_joint_w - log_mass[:, None])
            b = np.where(weights > 0.0, cond_post, b)
    k = np.asarray(spec.kappas, dtype=np.float64)
    next_b = np.clip(k[None, :] + (1.0 - 2.0 * k[None, :]) * b, 0.0, 1.0)
    out = np.stack((weights * (1.0 - next_b), weights * next_b), axis=-1).reshape(orig_shape)
    return out / out.sum(axis=-1, keepdims=True)


def _observation_outcomes(
    x: int,
    action: int,
    thetas: tuple[float, float],
    nodes: np.ndarray,
    regime_mode: str,
):
    """Yield ``(dq, lm0, lp0, lm1, lp1)`` likelihood arrays at quadrature ``nodes``."""
    if action >= 9:
        ones = np.ones_like(nodes)
        yield (1 if action == 9 else -1), ones, ones, ones, ones
        return
    submitted = [(s, int(k)) for s, k in zip((1, -1), ACTIONS[action]) if k >= 0]
    thresholds = [float(ndtri(fill_probability(x, s, k))) for s, k in submitted]
    rhos = [_regime_rhos(th, regime_mode) for th in thetas]
    scales = [(np.sqrt(1.0 - rm * rm), np.sqrt(1.0 - rp * rp)) for rm, rp in rhos]
    for bits in range(1 << len(submitted)):
        log_lm = [np.zeros_like(nodes), np.zeros_like(nodes)]
        log_lp = [np.zeros_like(nodes), np.zeros_like(nodes)]
        dq = 0
        for j, ((side, _), thr) in enumerate(zip(submitted, thresholds)):
            fill = (bits >> j) & 1
            direction = 1.0 if fill else -1.0
            dq += side * fill
            for m in (0, 1):
                rm, rp = rhos[m]
                sm, sp = scales[m]
                log_lm[m] += log_ndtr(direction * (thr - rm * side * nodes) / sm)
                log_lp[m] += log_ndtr(direction * (thr - rp * side * nodes) / sp)
        yield (
            dq,
            np.exp(log_lm[0]),
            np.exp(log_lp[0]),
            np.exp(log_lm[1]),
            np.exp(log_lp[1]),
        )


def expected_rewards(
    spec: JointSolverSpec,
    coordinates: np.ndarray | None = None,
) -> np.ndarray:
    """Analytic expected one-step marked-wealth increment minus pre-decision risk."""
    c = grid_coordinates(spec) if coordinates is None else np.asarray(coordinates, dtype=np.float64)
    w, b0, b1 = c[:, 0], c[:, 1], c[:, 2]
    rm0, rp0 = _regime_rhos(spec.thetas[0], spec.regime_mode)
    rm1, rp1 = _regime_rhos(spec.thetas[1], spec.regime_mode)
    mean_rho = (
        w * ((1.0 - b0) * rm0 + b0 * rp0)
        + (1.0 - w) * ((1.0 - b1) * rm1 + b1 * rp1)
    )
    inv = np.arange(-spec.qmax, spec.qmax + 1)
    valid = admissible(inv, spec.qmax)
    result = np.full((len(inv), 3, len(c), 11), -np.inf, dtype=np.float64)
    for qi, q in enumerate(inv):
        for xi, x in enumerate((-1, 0, 1)):
            base = q * MU * x - LAMBDA * q * q
            for action in np.flatnonzero(valid[qi]):
                if action >= 9:
                    side = 1 if action == 9 else -1
                    result[qi, xi, :, action] = base + side * MU * x - H - CT
                else:
                    reward = np.full(len(c), base, dtype=np.float64)
                    for side, depth in zip((1, -1), ACTIONS[action]):
                        if depth < 0:
                            continue
                        prob = float(fill_probability(x, side, int(depth)))
                        thr = float(ndtri(prob))
                        density = float(np.exp(-0.5 * thr * thr) / np.sqrt(2.0 * np.pi))
                        reward += prob * (H + int(depth) * DEPTH - CP + side * MU * x)
                        reward -= SIGMA * mean_rho * density
                    result[qi, xi, :, action] = reward
    return result


@dataclass(frozen=True)
class KnownModelSolution:
    """Scalar known-model hidden-regime DP solution on Chebyshev-Lobatto beliefs."""

    theta: float
    kappa: float
    horizon: int
    qmax: int
    regime_mode: str
    beliefs: np.ndarray
    values: np.ndarray
    q_values: np.ndarray
    solve_seconds: float


def solve_known_model(
    theta: float,
    kappa: float,
    horizon: int,
    qmax: int,
    belief_points: int = 161,
    quadrature_points: int = 61,
    regime_mode: str = "symmetric",
) -> KnownModelSolution:
    """Solve single-model hidden-regime DP on Chebyshev-Lobatto belief nodes."""
    started = time.perf_counter()
    beliefs = _chebyshev_unit_axis(belief_points)
    rm, rp = _regime_rhos(theta, regime_mode)
    sm, sp = np.sqrt(1.0 - rm * rm), np.sqrt(1.0 - rp * rp)
    nodes, weights = roots_hermitenorm(quadrature_points)
    weights = weights / np.sqrt(2.0 * np.pi)

    inv = np.arange(-qmax, qmax + 1)
    nq = len(inv)
    nb = len(beliefs)
    valid = admissible(inv, qmax)

    # Analytic expected rewards
    mean_rho = (1.0 - beliefs) * rm + beliefs * rp
    rewards = np.full((nq, 3, nb, 11), -np.inf, dtype=np.float64)
    for qi, q in enumerate(inv):
        for xi, x in enumerate((-1, 0, 1)):
            base = q * MU * x - LAMBDA * q * q
            for action in np.flatnonzero(valid[qi]):
                if action >= 9:
                    side = 1 if action == 9 else -1
                    rewards[qi, xi, :, action] = base + side * MU * x - H - CT
                else:
                    r = np.full(nb, base, dtype=np.float64)
                    for side, depth in zip((1, -1), ACTIONS[action]):
                        if depth < 0:
                            continue
                        prob = float(fill_probability(x, side, int(depth)))
                        thr = float(ndtri(prob))
                        density = float(np.exp(-0.5 * thr * thr) / np.sqrt(2.0 * np.pi))
                        r += prob * (H + int(depth) * DEPTH - CP + side * MU * x)
                        r -= SIGMA * mean_rho * density
                    rewards[qi, xi, :, action] = r

    # Sparse belief kernels grouped by (xi, action, dq)
    b_col = beliefs[:, None]
    kernels: dict[tuple[int, int, int], sparse.csr_matrix] = {}
    for xi, x in enumerate((-1, 0, 1)):
        for action in range(11):
            grouped: dict[int, sparse.csr_matrix] = {}
            if action >= 9:
                outcomes = [(1 if action == 9 else -1, np.ones_like(nodes), np.ones_like(nodes))]
            else:
                submitted = [(s, int(k)) for s, k in zip((1, -1), ACTIONS[action]) if k >= 0]
                thrs = [float(ndtri(fill_probability(x, s, k))) for s, k in submitted]
                outcomes = []
                for bits in range(1 << len(submitted)):
                    llm = np.zeros_like(nodes)
                    llp = np.zeros_like(nodes)
                    dq = 0
                    for j, ((side, _), thr) in enumerate(zip(submitted, thrs)):
                        fill = (bits >> j) & 1
                        direction = 1.0 if fill else -1.0
                        dq += side * fill
                        llm += log_ndtr(direction * (thr - rm * side * nodes) / sm)
                        llp += log_ndtr(direction * (thr - rp * side * nodes) / sp)
                    outcomes.append((dq, np.exp(llm), np.exp(llp)))
            total_mass = np.zeros(nb, dtype=np.float64)
            for dq, lm, lp in outcomes:
                mix = (1.0 - b_col) * lm[None, :] + b_col * lp[None, :]
                post = np.divide(
                    b_col * lp[None, :],
                    mix,
                    out=np.broadcast_to(b_col, mix.shape).copy(),
                    where=mix > 0.0,
                )
                target = np.clip(kappa + (1.0 - 2.0 * kappa) * post, 0.0, 1.0)
                mass = mix * weights[None, :]
                cell = np.clip(np.searchsorted(beliefs, target, side="right") - 1, 0, nb - 2)
                frac = (target - beliefs[cell]) / (beliefs[cell + 1] - beliefs[cell])
                rows = np.broadcast_to(np.arange(nb)[:, None], mass.shape).ravel()
                cols = np.concatenate((cell.ravel(), (cell + 1).ravel()))
                data = np.concatenate(((mass * (1.0 - frac)).ravel(), (mass * frac).ravel()))
                ker = sparse.coo_matrix(
                    (data, (np.tile(rows, 2), cols)),
                    shape=(nb, nb),
                    dtype=np.float64,
                ).tocsr()
                ker.eliminate_zeros()
                grouped[dq] = ker if dq not in grouped else (grouped[dq] + ker)
            for dq, ker in grouped.items():
                total_mass += np.asarray(ker.sum(axis=1)).ravel()
                kernels[(xi, action, dq)] = ker
            if float(np.max(np.abs(total_mass - 1.0))) > 1e-10:
                raise ArithmeticError("Known-model transition kernel mass error")

    values = np.empty((horizon + 1, nq, 3, nb), dtype=np.float64)
    q_values = np.full((horizon + 1, nq, 3, nb, 11), -np.inf, dtype=np.float64)
    values[0] = -(H + CT) * np.abs(inv)[:, None, None]
    for rem in range(1, horizon + 1):
        exp_next = np.einsum("xy,qyb->qxb", K, values[rem - 1], optimize=True)
        q_slice = rewards.copy()
        for (xi, action, dq), ker in kernels.items():
            qi = np.flatnonzero(valid[:, action])
            q_slice[qi, xi, :, action] += (ker @ exp_next[qi + dq, xi].T).T
        q_values[rem] = q_slice
        chosen = stable_argmax(q_slice, axis=-1)
        values[rem] = np.take_along_axis(q_slice, chosen[..., None], axis=-1)[..., 0]

    return KnownModelSolution(
        theta=float(theta),
        kappa=float(kappa),
        horizon=int(horizon),
        qmax=int(qmax),
        regime_mode=regime_mode,
        beliefs=beliefs,
        values=values,
        q_values=q_values,
        solve_seconds=time.perf_counter() - started,
    )


def _interp_known_q(
    sol: KnownModelSolution,
    remaining: int,
    q: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Interpolate scalar known-model Q scores on Chebyshev-Lobatto beliefs."""
    beliefs = sol.beliefs
    nb = len(beliefs)
    pos = np.clip(np.asarray(b, dtype=np.float64), 0.0, 1.0)
    lo = np.clip(np.searchsorted(beliefs, pos, side="right") - 1, 0, nb - 2)
    frac = (pos - beliefs[lo]) / (beliefs[lo + 1] - beliefs[lo])
    qi = np.asarray(q, dtype=np.int64) + sol.qmax
    xi = np.asarray(x, dtype=np.int64) + 1
    a_val = sol.q_values[remaining, qi, xi, lo]
    b_val = sol.q_values[remaining, qi, xi, lo + 1]
    legal = admissible(np.asarray(q, dtype=np.int64), sol.qmax)
    a_safe = np.where(legal, a_val, 0.0)
    b_safe = np.where(legal, b_val, 0.0)
    return np.where(legal, a_safe + (b_safe - a_safe) * frac[..., None], -np.inf)


def _interp_known_v(
    sol: KnownModelSolution,
    remaining: int,
    q: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Interpolate scalar known-model values on Chebyshev-Lobatto beliefs."""
    if remaining == 0:
        return -(H + CT) * np.abs(np.asarray(q, dtype=np.float64))
    beliefs = sol.beliefs
    nb = len(beliefs)
    pos = np.clip(np.asarray(b, dtype=np.float64), 0.0, 1.0)
    lo = np.clip(np.searchsorted(beliefs, pos, side="right") - 1, 0, nb - 2)
    frac = (pos - beliefs[lo]) / (beliefs[lo + 1] - beliefs[lo])
    qi = np.asarray(q, dtype=np.int64) + sol.qmax
    xi = np.asarray(x, dtype=np.int64) + 1
    va = sol.values[remaining, qi, xi, lo]
    vb = sol.values[remaining, qi, xi, lo + 1]
    return va + (vb - va) * frac


def _outcome_kernel(
    coordinates: np.ndarray,
    spec: JointSolverSpec,
    lm0: np.ndarray,
    lp0: np.ndarray,
    lm1: np.ndarray,
    lp1: np.ndarray,
    quadrature_weights: np.ndarray,
    mode: str,
    chunk_size: int = 2048,
) -> sparse.csr_matrix:
    """Build sparse belief-transition matrix for one visible fill outcome."""
    axes = grid_axes(spec)
    k0, k1 = spec.kappas
    n_grid = len(coordinates)
    data_parts, indices_parts, pointers = [], [], [0]
    for start in range(0, n_grid, chunk_size):
        c = coordinates[start : start + chunk_size]
        w = c[:, 0:1]
        b0 = c[:, 1:2]
        b1 = c[:, 2:3]
        m0 = (1.0 - b0) * lm0 + b0 * lp0
        m1 = (1.0 - b1) * lm1 + b1 * lp1
        mixture = w * m0 + (1.0 - w) * m1
        if mode == "no_feedback":
            mass = (mixture @ quadrature_weights)[:, None]
            target = np.concatenate(
                (w, k0 + (1.0 - 2.0 * k0) * b0, k1 + (1.0 - 2.0 * k1) * b1),
                axis=1,
            )[:, None, :]
        else:
            bp0 = np.divide(
                b0 * lp0,
                m0,
                out=np.broadcast_to(b0, m0.shape).copy(),
                where=m0 > 0.0,
            )
            bp1 = np.divide(
                b1 * lp1,
                m1,
                out=np.broadcast_to(b1, m1.shape).copy(),
                where=m1 > 0.0,
            )
            wp = np.divide(
                w * m0,
                mixture,
                out=np.broadcast_to(w, mixture.shape).copy(),
                where=mixture > 0.0,
            )
            if mode == "frozen_model":
                wp = np.broadcast_to(w, mixture.shape)
            target = np.stack(
                (wp, k0 + (1.0 - 2.0 * k0) * bp0, k1 + (1.0 - 2.0 * k1) * bp1),
                axis=-1,
            )
            mass = mixture * quadrature_weights
        rows = np.broadcast_to(np.arange(len(c))[:, None], mass.shape).ravel()
        row_parts, col_parts, wt_parts = [], [], []
        for cols, coeff in _corners(target, axes):
            wts = (mass * coeff).ravel()
            keep = wts != 0.0
            row_parts.append(rows[keep])
            col_parts.append(cols.ravel()[keep])
            wt_parts.append(wts[keep])
        block = sparse.coo_matrix(
            (
                np.concatenate(wt_parts),
                (np.concatenate(row_parts), np.concatenate(col_parts)),
            ),
            shape=(len(c), n_grid),
            dtype=np.float64,
        ).tocsr()
        block.eliminate_zeros()
        data_parts.append(block.data)
        indices_parts.append(block.indices)
        pointers.extend((block.indptr[1:] + pointers[-1]).tolist())
    return sparse.csr_matrix(
        (
            np.concatenate(data_parts),
            np.concatenate(indices_parts),
            np.asarray(pointers, dtype=np.int64),
        ),
        shape=(n_grid, n_grid),
    )


class BeliefOperator:
    """In-memory sparse outcome kernels on the 3D joint-belief grid."""

    def __init__(self, spec: JointSolverSpec, mode: str) -> None:
        if mode not in UPDATE_MODES:
            raise ValueError(f"unknown update mode {mode!r}")
        self.spec = spec
        self.mode = mode
        self.coordinates = grid_coordinates(spec)
        self.valid = admissible(np.arange(-spec.qmax, spec.qmax + 1), spec.qmax)
        self.kernels: dict[tuple[int, int, int], sparse.csr_matrix] = {}
        nodes, weights = roots_hermitenorm(spec.quadrature_points)
        weights = weights / np.sqrt(2.0 * np.pi)
        started = time.perf_counter()
        max_mass_err = 0.0
        for xi, x in enumerate((-1, 0, 1)):
            for action in range(11):
                grouped: dict[int, sparse.csr_matrix] = {}
                for dq, lm0, lp0, lm1, lp1 in _observation_outcomes(
                    x, action, spec.thetas, nodes, spec.regime_mode
                ):
                    ker = _outcome_kernel(
                        self.coordinates,
                        spec,
                        lm0,
                        lp0,
                        lm1,
                        lp1,
                        weights,
                        mode,
                    )
                    grouped[dq] = ker if dq not in grouped else (grouped[dq] + ker)
                total_mass = np.zeros(spec.grid_size, dtype=np.float64)
                for dq, ker in sorted(grouped.items()):
                    total_mass += np.asarray(ker.sum(axis=1)).ravel()
                    self.kernels[(xi, action, dq)] = ker
                err = float(np.max(np.abs(total_mass - 1.0)))
                max_mass_err = max(max_mass_err, err)
                if err > 2e-10:
                    raise ArithmeticError(
                        f"{mode} x={x} a={action} transition mass error {err:g}"
                    )
        self.build_seconds = time.perf_counter() - started
        self.max_transition_mass_error = max_mass_err
        self.total_bytes = sum(
            int(k.data.nbytes + k.indices.nbytes + k.indptr.nbytes)
            for k in self.kernels.values()
        )

    def apply(self, continuation: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        """Apply one common-action Bellman Q step (supports batched trailing axis)."""
        spec = self.spec
        v = np.asarray(continuation, dtype=np.float64)
        single = v.ndim == 3
        if single:
            v = v[..., None]
        expected_shape = (2 * spec.qmax + 1, 3, spec.grid_size)
        if v.shape[:3] != expected_shape:
            raise ValueError("continuation shape does not match operator")
        expected = np.einsum("xy,qybk->qxbk", K, v, optimize=True)
        result = np.broadcast_to(rewards[..., None], rewards.shape + (v.shape[-1],)).copy()
        for (xi, action, dq), kernel in self.kernels.items():
            qi = np.flatnonzero(self.valid[:, action])
            next_vals = expected[qi + dq, xi].transpose(1, 0, 2).reshape(spec.grid_size, -1)
            prod = (
                (kernel @ next_vals)
                .reshape(spec.grid_size, len(qi), v.shape[-1])
                .transpose(1, 0, 2)
            )
            result[qi, xi, :, action, :] += prod
        return result[..., 0] if single else result


@dataclass(frozen=True)
class CompactPolicyTable:
    """Lossless turnpike-compressed ``int8`` policy table (88x+ smaller than f64 Q).

    Stores slices for remaining horizons ``1..turnpike_horizon``. Every horizon
    ``n >= turnpike_horizon`` is verified identical to ``turnpike_horizon``.
    """

    horizon: int
    turnpike_horizon: int
    qmax: int
    actions: np.ndarray  # shape (turnpike_horizon, 2*qmax+1, 3, grid_size), dtype int8

    @classmethod
    def from_full_actions(
        cls,
        full_actions: np.ndarray,
        qmax: int,
        compress: bool = True,
    ) -> CompactPolicyTable:
        """Build from ``(horizon, 2*qmax+1, 3, grid_size)`` ``int8`` actions."""
        arr = np.asarray(full_actions, dtype=np.int8)
        horizon = int(arr.shape[0])
        if horizon == 0:
            return cls(horizon=0, turnpike_horizon=0, qmax=qmax, actions=arr.copy())
        turnpike = horizon
        if compress and horizon > 1:
            last = arr[-1]
            turnpike = horizon
            for idx in range(horizon - 2, -1, -1):
                if np.array_equal(arr[idx], last):
                    turnpike = idx + 1
                else:
                    break
        compressed = np.ascontiguousarray(arr[:turnpike], dtype=np.int8)
        compressed.setflags(write=False)
        return cls(
            horizon=horizon,
            turnpike_horizon=turnpike,
            qmax=qmax,
            actions=compressed,
        )

    @property
    def nbytes(self) -> int:
        return int(self.actions.nbytes)

    @property
    def dense_q_nbytes(self) -> int:
        """Equivalent dense float64 Q-table size including horizon 0."""
        nq, nx, ng = self.actions.shape[1:]
        return int((self.horizon + 1) * nq * nx * ng * 11 * 8)

    @property
    def compression_ratio(self) -> float:
        return float(self.dense_q_nbytes / max(self.nbytes, 1))

    def slice_at(self, remaining: int) -> np.ndarray:
        """Return ``(2*qmax+1, 3, grid_size)`` ``int8`` action slice for ``remaining``."""
        if not 1 <= remaining <= self.horizon:
            raise ValueError(f"remaining must be in [1, {self.horizon}]")
        idx = min(remaining, self.turnpike_horizon) - 1
        return self.actions[idx]


class BayesAdaptiveResult:
    """Solved generalized Bayes-adaptive DP family with compact ``int8`` policies."""

    def __init__(
        self,
        spec: JointSolverSpec,
        value_tables: dict[str, np.ndarray],
        eval_value_tables: dict[str, np.ndarray],
        policy_tables: dict[str, CompactPolicyTable],
        known_models: tuple[KnownModelSolution, KnownModelSolution],
        q_tables: dict[str, np.ndarray] | None,
        metadata: dict,
    ) -> None:
        self.spec = spec
        self.value_tables = value_tables
        self.eval_value_tables = eval_value_tables
        self.policy_tables = policy_tables
        self.known_models = known_models
        self.q_tables = q_tables or {}
        self.metadata = metadata
        self._axes = grid_axes(spec)

    def _check_inputs(
        self,
        remaining: int,
        inventory: np.ndarray | int,
        signal: np.ndarray | int,
        joint: np.ndarray,
        allow_zero: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        low = 0 if allow_zero else 1
        rem = _validate_int("remaining", remaining, low)
        if rem > self.spec.horizon:
            raise ValueError(f"remaining must be <= {self.spec.horizon}")
        p = _validated_joint(joint)
        q, x, _ = np.broadcast_arrays(
            np.asarray(inventory), np.asarray(signal), p[..., 0]
        )
        if not np.isfinite(q).all() or np.any(q != np.floor(q)) or np.any(abs(q) > self.spec.qmax):
            raise ValueError("inventory outside configured integer range")
        if not np.isin(x, (-1, 0, 1)).all():
            raise ValueError("signal must be -1, 0, or 1")
        p_b = np.broadcast_to(p, q.shape + (4,))
        return q.astype(np.int64), x.astype(np.int64), joint_to_coordinates(p_b)

    def values(
        self,
        kind: str,
        remaining: int,
        inventory: np.ndarray | int,
        signal: np.ndarray | int,
        joint: np.ndarray,
    ) -> np.ndarray:
        """Interpolate a planning value table (``bayes``, ``reveal1..3``, etc.)."""
        if kind in self.eval_value_tables:
            table = self.eval_value_tables[kind]
        elif kind in self.value_tables:
            table = self.value_tables[kind]
        else:
            raise ValueError(f"unknown value kind {kind!r}")
        q, x, c = self._check_inputs(remaining, inventory, signal, joint, allow_zero=True)
        res = np.zeros(q.shape, dtype=np.float64)
        for col, weight in _corners(c, self._axes):
            res += weight * table[remaining, q + self.spec.qmax, x + 1, col]
        return res

    def known_q_values(
        self,
        model_index: int,
        remaining: int,
        inventory: np.ndarray | int,
        signal: np.ndarray | int,
        joint: np.ndarray,
    ) -> np.ndarray:
        """Return known-model hidden-regime Q scores for ``model_index in {0, 1}``."""
        if model_index not in (0, 1):
            raise ValueError("model_index must be 0 or 1")
        q, x, c = self._check_inputs(remaining, inventory, signal, joint)
        return _interp_known_q(
            self.known_models[model_index], remaining, q, x, c[..., 1 + model_index]
        )

    def revelation_value(
        self,
        delay: int,
        remaining: int,
        inventory: np.ndarray | int,
        signal: np.ndarray | int,
        joint: np.ndarray,
    ) -> np.ndarray:
        """Return delayed-revelation value ``U^d`` for ``d in {0, 1, 2, 3}``."""
        if delay not in (0, 1, 2, 3):
            raise ValueError("delay must be 0, 1, 2, or 3")
        q, x, c = self._check_inputs(remaining, inventory, signal, joint, allow_zero=True)
        if remaining == 0:
            return -(H + CT) * np.abs(q.astype(np.float64))
        if delay == 0:
            v0 = _interp_known_v(self.known_models[0], remaining, q, x, c[..., 1])
            v1 = _interp_known_v(self.known_models[1], remaining, q, x, c[..., 2])
            return c[..., 0] * v0 + (1.0 - c[..., 0]) * v1
        if delay == 1:
            wq_q = self.q_values("weighted_q", remaining, q, x, joint)
            chosen = stable_argmax(wq_q, axis=-1)
            return np.take_along_axis(wq_q, chosen[..., None], axis=-1)[..., 0]
        return self.values(f"reveal{delay}", remaining, q, x, joint)

    def bellman_q(
        self,
        kind: str,
        remaining: int,
        inventory: np.ndarray | int,
        signal: np.ndarray | int,
        joint: np.ndarray,
        *,
        update_mode: str | None = None,
    ) -> np.ndarray:
        """Direct 1-step quadrature Bellman backup from stored ``value_tables``."""
        if kind == "weighted_q":
            kind = "reveal1"
        if kind not in VALUE_KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if kind == "reveal1" and update_mode is None:
            return self.q_values("weighted_q", remaining, inventory, signal, joint)
        q, x, c = self._check_inputs(remaining, inventory, signal, joint)
        orig_shape = q.shape
        qf, xf, cf = q.ravel(), x.ravel(), c.reshape(-1, 3)
        mode = update_mode or (kind if kind in ("frozen_model", "no_feedback") else "bayes")
        if mode not in UPDATE_MODES:
            raise ValueError(f"unknown update_mode {mode!r}")
        cont_kind = {"reveal2": "reveal1", "reveal3": "reveal2"}.get(kind, kind)
        nodes, weights = roots_hermitenorm(self.spec.quadrature_points)
        weights = weights / np.sqrt(2.0 * np.pi)
        valid = admissible(qf, self.spec.qmax)
        result = np.full((len(qf), 11), -np.inf, dtype=np.float64)
        k0, k1 = self.spec.kappas
        for xi, cur_x in enumerate((-1, 0, 1)):
            for action in range(11):
                sel = np.flatnonzero((xf == cur_x) & valid[:, action])
                if not len(sel):
                    continue
                cq, cc = qf[sel], cf[sel]
                rew = expected_rewards(self.spec, cc)[
                    cq + self.spec.qmax, xi, np.arange(len(sel)), action
                ]
                score = rew.copy()
                w, b0, b1 = cc[:, 0:1], cc[:, 1:2], cc[:, 2:3]
                for dq, lm0, lp0, lm1, lp1 in _observation_outcomes(
                    cur_x, action, self.spec.thetas, nodes, self.spec.regime_mode
                ):
                    m0 = (1.0 - b0) * lm0 + b0 * lp0
                    m1 = (1.0 - b1) * lm1 + b1 * lp1
                    mix = w * m0 + (1.0 - w) * m1
                    if mode == "no_feedback":
                        tgt = np.concatenate(
                            (w, k0 + (1.0 - 2.0 * k0) * b0, k1 + (1.0 - 2.0 * k1) * b1),
                            axis=1,
                        )[:, None, :]
                        tgt = np.broadcast_to(tgt, (len(sel), len(nodes), 3))
                    else:
                        bp0 = np.divide(
                            b0 * lp0,
                            m0,
                            out=np.broadcast_to(b0, m0.shape).copy(),
                            where=m0 > 0.0,
                        )
                        bp1 = np.divide(
                            b1 * lp1,
                            m1,
                            out=np.broadcast_to(b1, m1.shape).copy(),
                            where=m1 > 0.0,
                        )
                        wp = np.divide(
                            w * m0,
                            mix,
                            out=np.broadcast_to(w, mix.shape).copy(),
                            where=mix > 0.0,
                        )
                        if mode == "frozen_model":
                            wp = np.broadcast_to(w, mix.shape)
                        tgt = np.stack(
                            (wp, k0 + (1.0 - 2.0 * k0) * bp0, k1 + (1.0 - 2.0 * k1) * bp1),
                            axis=-1,
                        )
                    tgt_joint = coordinates_to_joint(tgt)
                    cont = np.zeros(mix.shape, dtype=np.float64)
                    for next_xi, next_x in enumerate((-1, 0, 1)):
                        cont += K[xi, next_xi] * self.values(
                            cont_kind, remaining - 1, cq[:, None] + dq, next_x, tgt_joint
                        )
                    score += (mix * cont) @ weights
                result[sel, action] = score
        return result.reshape(orig_shape + (11,))

    def q_values(
        self,
        kind: str,
        remaining: int,
        inventory: np.ndarray | int,
        signal: np.ndarray | int,
        joint: np.ndarray,
    ) -> np.ndarray:
        """Return legal action Q scores (interpolated if retained, else direct backup)."""
        if kind in ("weighted_q", "reveal1"):
            q, x, c = self._check_inputs(remaining, inventory, signal, joint)
            legal = admissible(q, self.spec.qmax)
            q0 = _interp_known_q(self.known_models[0], remaining, q, x, c[..., 1])
            q1 = _interp_known_q(self.known_models[1], remaining, q, x, c[..., 2])
            w = c[..., 0, None]
            mixed = w * np.where(legal, q0, 0.0) + (1.0 - w) * np.where(legal, q1, 0.0)
            return np.where(legal, mixed, -np.inf)
        if kind in self.q_tables:
            q, x, c = self._check_inputs(remaining, inventory, signal, joint)
            legal = admissible(q, self.spec.qmax)
            res = np.zeros(q.shape + (11,), dtype=np.float64)
            table = self.q_tables[kind]
            for col, weight in _corners(c, self._axes):
                blk = table[remaining, q + self.spec.qmax, x + 1, col]
                res += weight[..., None] * np.where(legal, blk, 0.0)
            return np.where(legal, res, -np.inf)
        return self.bellman_q(kind, remaining, inventory, signal, joint)

    def actions(
        self,
        kind: str,
        remaining: int,
        inventory: np.ndarray | int,
        signal: np.ndarray | int,
        joint: np.ndarray,
        *,
        use_compact_policy: bool = True,
    ) -> np.ndarray:
        """Select optimal admissible actions using compact ``int8`` tables or Q-scores."""
        if kind == "weighted_q":
            return stable_argmax(
                self.q_values("weighted_q", remaining, inventory, signal, joint), axis=-1
            ).astype(np.int8)
        if kind == "known_parameter":
            raise ValueError("Use known_q_values(model_index, ...) for known_parameter")
        if use_compact_policy and kind in self.policy_tables:
            q, x, c = self._check_inputs(remaining, inventory, signal, joint)
            node_idx = _nearest_grid_index(c, self._axes)
            pol_slice = self.policy_tables[kind].slice_at(remaining)
            return pol_slice[q + self.spec.qmax, x + 1, node_idx].astype(np.int8)
        return stable_argmax(
            self.q_values(kind, remaining, inventory, signal, joint), axis=-1
        ).astype(np.int8)

    def cold_start_summary(self, remaining: int | None = None) -> dict[str, float]:
        """Return cold-start (q=0, x=0, w=0.5, b0=0.5, b1=0.5) planning & eval values."""
        rem = self.spec.horizon if remaining is None else remaining
        cold = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        u0 = float(self.revelation_value(0, rem, 0, 0, cold))
        u1 = float(self.revelation_value(1, rem, 0, 0, cold))
        u2 = float(self.revelation_value(2, rem, 0, 0, cold))
        u3 = float(self.revelation_value(3, rem, 0, 0, cold))
        v_ba = float(self.values("bayes", rem, 0, 0, cold))
        v_fm_plan = float(self.values("frozen_model", rem, 0, 0, cold))
        v_nf_plan = float(self.values("no_feedback", rem, 0, 0, cold))
        out = {
            "horizon": int(rem),
            "U0": u0,
            "U1": u1,
            "U2": u2,
            "U3": u3,
            "V_BA": v_ba,
            "V_FM_plan": v_fm_plan,
            "V_NF_plan": v_nf_plan,
        }
        if "weighted_q_eval" in self.eval_value_tables:
            v_wq = float(self.values("weighted_q_eval", rem, 0, 0, cold))
            v_fm = float(self.values("frozen_model_eval", rem, 0, 0, cold))
            v_nf = float(self.values("no_feedback_eval", rem, 0, 0, cold))
            u0_wq = u0 - v_wq
            ba_wq = v_ba - v_wq
            ba_fm = v_ba - v_fm
            fm_wq = v_fm - v_wq
            out.update(
                {
                    "V_WQ_eval": v_wq,
                    "V_FM_eval": v_fm,
                    "V_NF_eval": v_nf,
                    "BA_minus_WQ": ba_wq,
                    "BA_minus_FM": ba_fm,
                    "FM_minus_WQ": fm_wq,
                    "BA_minus_NF": v_ba - v_nf,
                    "U0_minus_BA": u0 - v_ba,
                    "U0_minus_WQ": u0_wq,
                    "pct_uncertainty_recovered": (
                        100.0 * ba_wq / u0_wq if u0_wq > 1e-12 else 0.0
                    ),
                    "active_learning_share": (
                        ba_fm / ba_wq if abs(ba_wq) > 1e-12 else 0.0
                    ),
                }
            )
        return out


def _select_values(qvalues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chosen = stable_argmax(qvalues, axis=-1).astype(np.int8)
    vals = np.take_along_axis(qvalues, chosen[..., None], axis=-1)[..., 0]
    return vals, chosen


def solve_bayes_adaptive(
    spec: JointSolverSpec = JointSolverSpec(),
    *,
    retain_q: bool = False,
    eval_policies: bool = True,
    turnpike_compress: bool = True,
) -> BayesAdaptiveResult:
    """Solve generalized two-model joint-belief DP with compact ``int8`` policies."""
    started = time.perf_counter()
    nq = 2 * spec.qmax + 1
    shape = (spec.horizon + 1, nq, 3, spec.grid_size)
    terminal = -(H + CT) * np.abs(np.arange(-spec.qmax, spec.qmax + 1))[:, None, None]

    # 1. Solve high-resolution scalar known-model hidden-regime controls
    km0 = solve_known_model(
        spec.thetas[0],
        spec.kappas[0],
        spec.horizon,
        spec.qmax,
        spec.known_belief_points,
        spec.known_quadrature_points,
        spec.regime_mode,
    )
    km1 = solve_known_model(
        spec.thetas[1],
        spec.kappas[1],
        spec.horizon,
        spec.qmax,
        spec.known_belief_points,
        spec.known_quadrature_points,
        spec.regime_mode,
    )

    coordinates = grid_coordinates(spec)
    rewards = expected_rewards(spec, coordinates)
    inv = np.arange(-spec.qmax, spec.qmax + 1)
    valid = admissible(inv, spec.qmax)
    legal_grid = valid[:, None, None, :]
    w_col = coordinates[:, 0][None, None, :, None]

    # 2. Precompute weighted_q (U1) values and actions on every grid node
    values: dict[str, np.ndarray] = {
        kind: np.empty(shape, dtype=np.float64) for kind in VALUE_KINDS
    }
    for tbl in values.values():
        tbl[0] = terminal

    full_actions: dict[str, np.ndarray] = {
        kind: np.empty((spec.horizon, nq, 3, spec.grid_size), dtype=np.int8)
        for kind in POLICY_KINDS
    }
    q_tables: dict[str, np.ndarray] = {}
    if retain_q:
        for kind in ("bayes", "frozen_model", "no_feedback"):
            q_tables[kind] = np.full(shape + (11,), -np.inf, dtype=np.float64)

    # Precompute interpolation indices for b0 and b1 onto known_model belief grids
    b0_pos = np.clip(coordinates[:, 1], 0.0, 1.0)
    b1_pos = np.clip(coordinates[:, 2], 0.0, 1.0)
    lo0 = np.clip(np.searchsorted(km0.beliefs, b0_pos, side="right") - 1, 0, len(km0.beliefs) - 2)
    fr0 = (b0_pos - km0.beliefs[lo0]) / (km0.beliefs[lo0 + 1] - km0.beliefs[lo0])
    lo1 = np.clip(np.searchsorted(km1.beliefs, b1_pos, side="right") - 1, 0, len(km1.beliefs) - 2)
    fr1 = (b1_pos - km1.beliefs[lo1]) / (km1.beliefs[lo1 + 1] - km1.beliefs[lo1])

    for rem in range(1, spec.horizon + 1):
        sl0 = km0.q_values[rem]
        q0_a = np.where(legal_grid, np.take(sl0, lo0, axis=2), 0.0)
        q0_b = np.where(legal_grid, np.take(sl0, lo0 + 1, axis=2), 0.0)
        q0 = q0_a + (q0_b - q0_a) * fr0[None, None, :, None]

        sl1 = km1.q_values[rem]
        q1_a = np.where(legal_grid, np.take(sl1, lo1, axis=2), 0.0)
        q1_b = np.where(legal_grid, np.take(sl1, lo1 + 1, axis=2), 0.0)
        q1 = q1_a + (q1_b - q1_a) * fr1[None, None, :, None]

        q_wq = np.where(legal_grid, w_col * q0 + (1.0 - w_col) * q1, -np.inf)
        v_r1, a_wq = _select_values(q_wq)
        values["reveal1"][rem] = v_r1
        full_actions["weighted_q"][rem - 1] = a_wq

    # 3. Build operators and run backward induction
    op_meta: dict[str, dict] = {}
    for mode in ("frozen_model", "no_feedback"):
        op = BeliefOperator(spec, mode)
        op_meta[mode] = {
            "build_seconds": op.build_seconds,
            "bytes": op.total_bytes,
            "max_mass_error": op.max_transition_mass_error,
        }
        for rem in range(1, spec.horizon + 1):
            scores = op.apply(values[mode][rem - 1], rewards)
            v_slice, a_slice = _select_values(scores)
            values[mode][rem] = v_slice
            full_actions[mode][rem - 1] = a_slice
            if retain_q:
                q_tables[mode][rem] = scores
        del op

    # Bayes operator handles bayes + reveal2 + reveal3 AND exact policy evaluation
    op_bayes = BeliefOperator(spec, "bayes")
    op_meta["bayes"] = {
        "build_seconds": op_bayes.build_seconds,
        "bytes": op_bayes.total_bytes,
        "max_mass_error": op_bayes.max_transition_mass_error,
    }
    eval_tables: dict[str, np.ndarray] = {}
    if eval_policies:
        for name in ("weighted_q_eval", "frozen_model_eval", "no_feedback_eval"):
            eval_tables[name] = np.empty(shape, dtype=np.float64)
            eval_tables[name][0] = terminal

    for rem in range(1, spec.horizon + 1):
        cont_list = [
            values["bayes"][rem - 1],
            values["reveal1"][rem - 1],
            values["reveal2"][rem - 1],
        ]
        if eval_policies:
            cont_list.extend(
                [
                    eval_tables["weighted_q_eval"][rem - 1],
                    eval_tables["frozen_model_eval"][rem - 1],
                    eval_tables["no_feedback_eval"][rem - 1],
                ]
            )
        combined = op_bayes.apply(np.stack(cont_list, axis=-1), rewards)
        v_ba, a_ba = _select_values(combined[..., 0])
        values["bayes"][rem] = v_ba
        full_actions["bayes"][rem - 1] = a_ba
        if retain_q:
            q_tables["bayes"][rem] = combined[..., 0]
        values["reveal2"][rem], _ = _select_values(combined[..., 1])
        values["reveal3"][rem], _ = _select_values(combined[..., 2])
        if eval_policies:
            for offset, (eval_key, pol_key) in enumerate(
                (
                    ("weighted_q_eval", "weighted_q"),
                    ("frozen_model_eval", "frozen_model"),
                    ("no_feedback_eval", "no_feedback"),
                ),
                start=3,
            ):
                pol_a = full_actions[pol_key][rem - 1]
                eval_tables[eval_key][rem] = np.take_along_axis(
                    combined[..., offset], pol_a[..., None], axis=-1
                )[..., 0]
    del op_bayes

    # 4. Lossless turnpike-compressed int8 policy tables
    policy_tables = {
        kind: CompactPolicyTable.from_full_actions(
            full_actions[kind], spec.qmax, compress=turnpike_compress
        )
        for kind in POLICY_KINDS
    }
    solve_seconds = time.perf_counter() - started
    metadata = {
        "solve_seconds": solve_seconds,
        "operators": op_meta,
        "known_model_seconds": (km0.solve_seconds, km1.solve_seconds),
        "turnpike_horizons": {
            k: pt.turnpike_horizon for k, pt in policy_tables.items()
        },
        "policy_bytes_int8": {k: pt.nbytes for k, pt in policy_tables.items()},
        "dense_q_bytes_f64": {
            k: pt.dense_q_nbytes for k, pt in policy_tables.items()
        },
        "compression_ratios": {
            k: pt.compression_ratio for k, pt in policy_tables.items()
        },
        "value_table_bytes": sum(int(v.nbytes) for v in values.values()),
    }
    return BayesAdaptiveResult(
        spec=spec,
        value_tables=values,
        eval_value_tables=eval_tables,
        policy_tables=policy_tables,
        known_models=(km0, km1),
        q_tables=q_tables if retain_q else None,
        metadata=metadata,
    )
