"""Exact finite-grid HMM likelihood from selected public execution feedback.

All returned observation log scores condition on observed returns: the common
Gaussian return density is omitted because it carries no regime/model evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from collections.abc import Mapping
import numpy as np
from scipy.special import log_ndtr, ndtri, logsumexp

from .model import ACTIONS, MU, REGIME_MODES, SIGMA, fill_probability


def _candidate_vectors(candidate_theta, candidate_kappa=None):
    theta = np.atleast_1d(np.asarray(candidate_theta, dtype=float))
    if theta.ndim != 1 or theta.size < 1 or not np.isfinite(theta).all() or np.any(theta < 0) or np.any(theta >= 1):
        raise ValueError("candidate theta must be a nonempty vector in [0,1)")
    if candidate_kappa is None:
        return theta
    kappa = np.atleast_1d(np.asarray(candidate_kappa, dtype=float))
    if kappa.shape != theta.shape or not np.isfinite(kappa).all() or np.any(kappa < 0) or np.any(kappa > 1):
        raise ValueError("one candidate kappa in [0,1] is required per theta")
    return theta, kappa


def observation_log_likelihood(
    signal, return_, actions, fills, candidate_theta, *, regime_mode="symmetric", state_slope=0.0,
):
    """Log P(selected fills | observed return, current hidden sign, action).

    Output shape is (episodes,models,2), hidden signs ordered (-1,+1).
    Under regime_mode='benign_toxic', H=-1 maps to rho=0 and H=+1 maps to +theta.
    Optional state_slope scales rho by (1 + state_slope * signal), clipped inside (-1, 1).
    Side outcomes are independent *conditional on return and hidden sign*.
    They are mixed jointly, not separately, over the uncertain hidden sign.
    Unsubmitted sides must be encoded -1; a submitted non-fill is evidence 0.
    """
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"Unknown regime_mode {regime_mode!r}; expected one of {sorted(REGIME_MODES)}")
    theta = _candidate_vectors(candidate_theta)
    x = np.atleast_1d(np.asarray(signal))
    r = np.atleast_1d(np.asarray(return_, dtype=float))
    actions = np.atleast_1d(np.asarray(actions))
    fills = np.asarray(fills)
    if x.ndim != 1 or r.shape != x.shape or actions.shape != x.shape or fills.shape != x.shape + (2,):
        raise ValueError("public feedback dimensions do not match")
    if not np.isin(x, (-1, 0, 1)).all() or not np.isfinite(r).all():
        raise ValueError("invalid public signal or return")
    if not np.issubdtype(actions.dtype, np.integer) or np.any(actions < 0) or np.any(actions > 10):
        raise ValueError("invalid action IDs")
    depths = ACTIONS[actions]
    submitted = depths >= 0
    if not np.all(fills[~submitted] == -1) or not np.isin(fills[submitted], (0, 1)).all():
        raise ValueError("fill masks must distinguish unsubmitted -1 from observed 0/1")
    z = (r - MU * x) / SIGMA
    multipliers = np.array([-1., 1.]) if regime_mode == "symmetric" else np.array([0., 1.])
    base_rho = theta[:, None] * multipliers[None, :]
    slope = np.asarray(state_slope, dtype=float)
    if slope.ndim == 0:
        if not np.isfinite(slope):
            raise ValueError("state_slope must be finite")
        if float(slope) == 0.0:
            rho = base_rho[None, :, :]
        else:
            rho = np.clip(base_rho[None, :, :] * (1.0 + float(slope) * x[:, None, None]), -0.999999, 0.999999)
    elif slope.shape == x.shape and np.isfinite(slope).all():
        rho = np.clip(base_rho[None, :, :] * (1.0 + slope[:, None, None] * x[:, None, None]), -0.999999, 0.999999)
    else:
        raise ValueError("state_slope must be a finite scalar or match episode length")
    scale = np.sqrt(1.0 - rho**2)
    log_likelihood = np.zeros((len(x), len(theta), 2))
    for side_index, side in enumerate((1, -1)):
        threshold = ndtri(fill_probability(x, side, np.maximum(depths[:, side_index], 0)))
        standardized = (threshold[:, None, None] - z[:, None, None] * side * rho) / scale
        signed = np.where(fills[:, side_index, None, None] == 1, standardized, -standardized)
        contribution = log_ndtr(signed)
        log_likelihood += np.where(submitted[:, side_index, None, None], contribution, 0.)
    return log_likelihood


def _hidden_update(beliefs, log_likelihood, kappa):
    with np.errstate(divide="ignore", invalid="ignore"):
        log_prior = np.stack((np.log1p(-beliefs), np.log(beliefs)), axis=-1)
    log_joint = log_prior + log_likelihood
    log_evidence = logsumexp(log_joint, axis=-1)
    current_posterior = np.exp(log_joint[..., 1] - log_evidence)
    next_beliefs = kappa[None, :] + (1 - 2 * kappa[None, :]) * current_posterior
    return np.clip(next_beliefs, 0., 1.), log_evidence


def filter_step(beliefs, log_weights, signal, return_, actions, fills, candidate_theta, candidate_kappa,
                *, regime_mode="symmetric"):
    """Update model weights and predict each model's next-period regime belief.

    `beliefs[e,m]` is the pre-decision P(H_t=+1) conditional on model m.
    `log_weights[e,m]` can be extremely small finite values; retaining log
    weights between periods prevents irreversible floating-point model removal.
    Returned log score is log P(selected fills | observed return,past,action).
    No passive feedback makes this score zero and only predicts the regime.
    """
    theta, kappa = _candidate_vectors(candidate_theta, candidate_kappa)
    beliefs = np.asarray(beliefs, dtype=float)
    log_weights = np.asarray(log_weights, dtype=float)
    if beliefs.ndim != 2 or beliefs.shape[1] != theta.size or log_weights.shape != beliefs.shape:
        raise ValueError("beliefs and log weights must have shape (episodes,models)")
    if not np.isfinite(beliefs).all() or np.any(beliefs < 0) or np.any(beliefs > 1):
        raise ValueError("regime beliefs must be finite probabilities")
    if (np.isnan(log_weights).any() or np.isposinf(log_weights).any()
            or not np.isfinite(logsumexp(log_weights, axis=1)).all()):
        raise ValueError("each episode needs a finite, nonzero parameter prior")
    log_likelihood = observation_log_likelihood(signal, return_, actions, fills, theta, regime_mode=regime_mode)
    if log_likelihood.shape[:2] != beliefs.shape:
        raise ValueError("feedback episode count differs from filter state")
    next_beliefs, model_log_evidence = _hidden_update(beliefs, log_likelihood, kappa)
    prior = log_weights - logsumexp(log_weights, axis=1, keepdims=True)
    joint = prior + model_log_evidence
    predictive = logsumexp(joint, axis=1)
    return next_beliefs, joint - predictive[:, None], predictive


@dataclass(frozen=True, slots=True)
class GridFit:
    candidate_theta: np.ndarray
    candidate_kappa: np.ndarray
    log_weights: np.ndarray
    log_likelihood: np.ndarray
    episode_log_likelihood: np.ndarray

    def __post_init__(self):
        for field in fields(self):
            value = np.array(getattr(self, field.name), copy=True)
            value.setflags(write=False)
            object.__setattr__(self, field.name, value)

    @property
    def weights(self):
        result = np.exp(self.log_weights)
        result.setflags(write=False)
        return result

    def as_dict(self):
        return {field.name: np.array(getattr(self, field.name), copy=True) for field in fields(self)}

    to_dict = as_dict


def fit_grid_posterior(pilot, candidate_theta, candidate_kappa, prior_log_weights=None, *, regime_mode="symmetric"):
    """Fit all pilot episodes exactly within the declared finite model family.

    Takes a public PilotData object or mapping with signal, return_, actions,
    fills. Episodes reset hidden belief to one half; no evaluator labels enter.
    A uniform candidate prior is used unless an explicit log prior is given.
    Public signals can include T+1 endpoints or the T pre-decision values.
    """
    theta, kappa = _candidate_vectors(candidate_theta, candidate_kappa)
    take = pilot.__getitem__ if isinstance(pilot, Mapping) else lambda key: getattr(pilot, key)
    signal, returns, actions, fills = (np.asarray(take(key)) for key in ("signal", "return_", "actions", "fills"))
    if actions.ndim != 2 or returns.shape != actions.shape or fills.shape != actions.shape + (2,):
        raise ValueError("pilot actions, returns and fills must have episode/time dimensions")
    episodes, horizon = actions.shape
    if episodes < 1 or horizon < 1 or signal.shape not in ((episodes, horizon), (episodes, horizon + 1)):
        raise ValueError("invalid pilot signal endpoints or empty pilot")
    beliefs = np.full((episodes, len(theta)), .5)
    episode_ll = np.zeros_like(beliefs)
    for t in range(horizon):
        observation_ll = observation_log_likelihood(
            signal[:, t], returns[:, t], actions[:, t], fills[:, t], theta, regime_mode=regime_mode,
        )
        beliefs, evidence = _hidden_update(beliefs, observation_ll, kappa)
        episode_ll += evidence
    log_likelihood = episode_ll.sum(axis=0)
    prior = (
        np.full(len(theta), -np.log(len(theta)))
        if prior_log_weights is None
        else np.asarray(prior_log_weights, dtype=float)
    )
    if (prior.shape != theta.shape or np.isnan(prior).any() or np.isposinf(prior).any()
            or not np.isfinite(logsumexp(prior))):
        raise ValueError("invalid candidate model prior")
    joint = prior + log_likelihood
    log_weights = joint - logsumexp(joint)
    return GridFit(candidate_theta=theta, candidate_kappa=kappa, log_weights=log_weights,
                   log_likelihood=log_likelihood, episode_log_likelihood=episode_ll)


def temper_pilot_posterior(
    log_weights,
    *,
    floor_eps=0.0,
    temper_beta=1.0,
    reset_kappa=False,
    candidate_theta=None,
    candidate_kappa=None,
):
    """Regularize a pilot parameter posterior to prevent mis-specified prior lock-in.

    Supports three composable defenses against pilot over-confidence under
    distributional shift (e.g. non-Markov fixed-duration switching):
      1. `temper_beta` in (0, 1]: power-tempers log-weights before normalization.
      2. `reset_kappa=True`: preserves the pilot's marginal posterior over `theta`
         while resetting the conditional prior over `kappa` to uniform.
      3. `floor_eps` in [0, 1]: mixes a uniform floor `(1 - eps) * w + eps / M`
         in log-space so every candidate model remains reachable online.
    """
    lw = np.asarray(log_weights, dtype=float)
    if lw.ndim != 1 or lw.size < 1 or np.isnan(lw).any() or np.isposinf(lw).any():
        raise ValueError("log_weights must be a nonempty 1D array without NaN or +inf")
    if not np.isfinite(logsumexp(lw)):
        raise ValueError("log_weights must contain at least one finite entry")
    if isinstance(temper_beta, (bool, np.bool_)) or not np.isfinite(temper_beta) or temper_beta <= 0:
        raise ValueError("temper_beta must be a positive finite float")
    if isinstance(floor_eps, (bool, np.bool_)) or not np.isfinite(floor_eps) or not 0.0 <= floor_eps <= 1.0:
        raise ValueError("floor_eps must lie in [0, 1]")
    m_count = lw.size
    out = lw - logsumexp(lw)
    if temper_beta != 1.0:
        out = temper_beta * out
        out = out - logsumexp(out)
    if reset_kappa:
        if candidate_theta is None:
            raise ValueError("candidate_theta is required when reset_kappa=True")
        theta = _candidate_vectors(candidate_theta)
        if theta.size != m_count:
            raise ValueError("candidate_theta length must match log_weights")
        if candidate_kappa is not None:
            _candidate_vectors(candidate_theta, candidate_kappa)
        grouped = np.empty_like(out)
        for unique_theta in np.unique(theta):
            mask = theta == unique_theta
            group_mass = logsumexp(out[mask])
            grouped[mask] = group_mass - np.log(int(np.sum(mask)))
        out = grouped - logsumexp(grouped)
    if floor_eps > 0.0:
        uniform = np.full(m_count, -np.log(m_count), dtype=float)
        if floor_eps == 1.0:
            out = uniform
        else:
            out = np.logaddexp(np.log1p(-floor_eps) + out, np.log(floor_eps) + uniform)
            out = out - logsumexp(out)
    out.setflags(write=False)
    return out


def adaptive_filter_step(
    beliefs,
    log_weights,
    signal,
    return_,
    actions,
    fills,
    candidate_theta,
    candidate_kappa,
    *,
    regime_mode="symmetric",
    model_drift=0.0,
    state_slope=0.0,
):
    """Online Bayesian filter with optional Markov model drift and signal-slope likelihood.

    When `model_drift == 0.0` and `state_slope == 0.0`, reduces identically to `filter_step`.
    Positive `model_drift` mixes posterior model weights toward uniform after each
    observation, enabling continuous online adaptation under mid-episode regime-law shifts.
    """
    if isinstance(model_drift, (bool, np.bool_)) or not np.isfinite(model_drift) or not 0.0 <= model_drift <= 1.0:
        raise ValueError("model_drift must lie in [0, 1]")
    theta, kappa = _candidate_vectors(candidate_theta, candidate_kappa)
    beliefs = np.asarray(beliefs, dtype=float)
    log_weights = np.asarray(log_weights, dtype=float)
    if beliefs.ndim != 2 or beliefs.shape[1] != theta.size or log_weights.shape != beliefs.shape:
        raise ValueError("beliefs and log weights must have shape (episodes,models)")
    if not np.isfinite(beliefs).all() or np.any(beliefs < 0) or np.any(beliefs > 1):
        raise ValueError("regime beliefs must be finite probabilities")
    if (np.isnan(log_weights).any() or np.isposinf(log_weights).any()
            or not np.isfinite(logsumexp(log_weights, axis=1)).all()):
        raise ValueError("each episode needs a finite, nonzero parameter prior")
    log_likelihood = observation_log_likelihood(
        signal, return_, actions, fills, theta, regime_mode=regime_mode, state_slope=state_slope,
    )
    if log_likelihood.shape[:2] != beliefs.shape:
        raise ValueError("feedback episode count differs from filter state")
    next_beliefs, model_log_evidence = _hidden_update(beliefs, log_likelihood, kappa)
    prior = log_weights - logsumexp(log_weights, axis=1, keepdims=True)
    joint = prior + model_log_evidence
    predictive = logsumexp(joint, axis=1)
    next_log_weights = joint - predictive[:, None]
    if model_drift > 0.0:
        log_uniform = -np.log(theta.size)
        if model_drift == 1.0:
            next_log_weights = np.full_like(next_log_weights, log_uniform)
        else:
            next_log_weights = np.logaddexp(
                np.log1p(-model_drift) + next_log_weights,
                np.log(model_drift) + log_uniform,
            )
            next_log_weights -= logsumexp(next_log_weights, axis=1, keepdims=True)
    return next_beliefs, next_log_weights, predictive


def sign_weighted_residual(signal, return_, actions, fills, prediction_rho):
    """Causal execution-return martingale residual and state-dependence regression terms.

    Under rho(x) = rho_0 * (1 + gamma * x), the raw residual
      r_t = sum_s I_s * (F_s * s * Z_t + rho_hat_t * phi_s)
    has E[r_t | F_t, x] = -gamma * rho_0 * x * sum_s I_s * phi_s, which cancels when
    averaged over symmetric H in {-1, +1}. Weighting by -sign(rho_hat_t) or regressing
    `target = -r_t` on `regressor = rho_hat_t * x * sum_s I_s * phi_s` eliminates
    regime-sign cancellation while using strictly public pre-decision quantities.
    """
    x = np.atleast_1d(np.asarray(signal))
    r = np.atleast_1d(np.asarray(return_, dtype=float))
    actions = np.atleast_1d(np.asarray(actions))
    fills = np.asarray(fills)
    rho_hat = np.atleast_1d(np.asarray(prediction_rho, dtype=float))
    if (x.ndim != 1 or r.shape != x.shape or actions.shape != x.shape
            or fills.shape != x.shape + (2,) or rho_hat.shape != x.shape):
        raise ValueError("public residual inputs have mismatched dimensions")
    if not np.isin(x, (-1, 0, 1)).all() or not np.isfinite(r).all() or not np.isfinite(rho_hat).all():
        raise ValueError("invalid signal, return, or prediction_rho")
    depths = ACTIONS[actions]
    submitted = depths >= 0
    if not np.all(fills[~submitted] == -1) or not np.isin(fills[submitted], (0, 1)).all():
        raise ValueError("fill masks must distinguish unsubmitted -1 from observed 0/1")
    z = (r - MU * x) / SIGMA
    sign = np.array([1.0, -1.0])
    probs = fill_probability(x[:, None], sign[None, :], np.maximum(depths, 0))
    threshold = ndtri(probs)
    phi = np.exp(-0.5 * threshold**2) / np.sqrt(2.0 * np.pi)
    phi_sum = (phi * submitted).sum(axis=1)
    selected = np.where(submitted, fills, 0)
    raw_residual = (selected * sign[None, :]).sum(axis=1) * z + rho_hat * phi_sum
    signed_residual = -np.sign(rho_hat) * raw_residual
    regressor = rho_hat * x * phi_sum
    return {
        "raw_residual": raw_residual,
        "signed_residual": signed_residual,
        "regressor": regressor,
        "target": -raw_residual,
        "phi_sum": phi_sum,
        "submitted_sides": submitted.sum(axis=1),
    }
