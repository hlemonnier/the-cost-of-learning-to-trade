"""Public-data policies and a separately labelled privileged reference.

The nine model parameters are a declared public prior, never a hidden environment
label. Posterior-weighted control is an approximation: future parameter learning
is not optimized. Only the active/noinfo treatment of future regime feedback differs.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from .filtering import (
    adaptive_filter_step,
    filter_step,
    sign_weighted_residual,
    temper_pilot_posterior,
)
from .model import ACTIONS, REGIME_MODES, SIGMA, fill_probability, regime_mean_rho
from .numerics import stable_argmax, control_key, manifest_fingerprint


CANDIDATE_THETA = np.repeat(np.array([.15, .35, .65]), 3)
CANDIDATE_KAPPA = np.tile(np.array([.002, .02, .10]), 3)
POLICIES = ('abstain', 'taker', 'independent', 'myopic', 'noinfo',
            'active', 'full_information')
EXPLORATION_BASELINES = ('periodic_probe', 'belief_ucb', 'voi1')


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@dataclass
class Table:
    q_values: np.ndarray
    beliefs: np.ndarray
    metadata: dict
    horizon: int | None = None
    turnpike_horizon: int | None = None
    turnpike_gain: float = 0.0


class TableBank:
    """Disk-backed tables computed identically for every public support point."""

    def __init__(self, directory, horizon, qmax, belief_points, quadrature_points,
                 belief_overrides=None, *, belief_grid='chebyshev', turnpike_tol=1e-5,
                 regime_mode='symmetric'):
        if regime_mode not in REGIME_MODES:
            raise ValueError(f'Unknown regime_mode {regime_mode!r}')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.horizon, self.qmax = horizon, qmax
        self.belief_points, self.quadrature_points = belief_points, quadrature_points
        self.belief_overrides = dict(belief_overrides or {})
        self.belief_grid = belief_grid
        self.turnpike_tol = turnpike_tol
        self.regime_mode = regime_mode
        self.tables = {}
        self._fingerprints = {}
        self.computation = []

    def table(self, theta, kappa, mode):
        from .control import solve_control, save_control, load_control
        points = self.belief_points
        if mode in {'active', 'noinfo', 'voi1'}:
            points = self.belief_overrides.get(f'{theta:g},{kappa:g}', points)
        effective_grid = 'uniform' if mode == 'full' else self.belief_grid
        signature = dict(theta=float(theta), kappa=float(kappa), mode=mode,
                         horizon=self.horizon, qmax=self.qmax,
                         belief_points=points,
                         quadrature_points=self.quadrature_points,
                         belief_grid=effective_grid,
                         turnpike_tol=self.turnpike_tol,
                         regime_mode=self.regime_mode)
        key = control_key(signature)
        if key in self.tables:
            return self.tables[key]
        path = self.directory / key
        if not path.exists():
            solution = solve_control(**signature)
            save_control(path, solution, metadata_name='complete.json', specification=signature)
            del solution
        solution = load_control(path, metadata_name='complete.json', expected_specification=signature)
        metadata = {**signature, **deepcopy(solution.artifact)}
        result = Table(
            solution.q_values,
            solution.beliefs,
            metadata,
            horizon=solution.horizon,
            turnpike_horizon=solution.turnpike_horizon,
            turnpike_gain=solution.turnpike_gain,
        )
        self.tables[key] = result
        self._fingerprints[key] = manifest_fingerprint(solution.artifact)
        self.computation.append(metadata)
        return result

    def fingerprints(self):
        """Deterministic content/build/source identity for each evaluated table."""
        return deepcopy([self._fingerprints[key] for key in sorted(self._fingerprints)])

    def verify_loaded_tables(self):
        """Rehash and revalidate disk artifacts after evaluation, without repair."""
        from .control import load_control, CacheIntegrityError
        for key, before in self._fingerprints.items():
            solution = load_control(self.directory/key, metadata_name='complete.json',
                                    expected_specification=before['specification'])
            if manifest_fingerprint(solution.artifact) != before:
                raise CacheIntegrityError(f'Evaluated control artifact changed: {key}')
        return self.fingerprints()

    def learner_tables(self, mode):
        return [self.table(th, ka, mode) for th, ka in
                zip(CANDIDATE_THETA, CANDIDATE_KAPPA)]


def interpolate_scores(table, remaining, inventory, signal, beliefs, qmax):
    """Interpolates finite action values; legality is imposed by the public mask."""
    grid = table.beliefs
    stored = table.q_values.shape[0] - 1
    max_horizon = getattr(table, 'horizon', None)
    max_horizon = stored if max_horizon is None else int(max_horizon)
    if not isinstance(remaining, (int, np.integer)) or not 1 <= remaining <= max_horizon:
        raise ValueError('remaining must identify a positive solved horizon')
    eff_remaining = min(int(remaining), stored)
    shift = (int(remaining) - eff_remaining) * float(getattr(table, 'turnpike_gain', 0.0))
    beliefs = np.asarray(beliefs)
    if not np.all(np.isfinite(beliefs)):
        raise ValueError('Beliefs must be finite')
    beliefs = np.clip(beliefs, grid[0], grid[-1])
    upper = np.clip(np.searchsorted(grid, beliefs, side='right'), 1, len(grid) - 1)
    lower = upper - 1
    frac = (beliefs - grid[lower]) / (grid[upper] - grid[lower])
    low = table.q_values[eff_remaining, inventory + qmax, signal + 1, lower, :]
    high = table.q_values[eff_remaining, inventory + qmax, signal + 1, upper, :]
    # 0 * -inf is undefined at endpoints. Invalid actions will be masked below.
    if np.any(np.isnan(low) | np.isposinf(low) | np.isnan(high) | np.isposinf(high)):
        raise ValueError('Invalid nonfinite interpolation score')
    if not np.array_equal(np.isneginf(low), np.isneginf(high)):
        raise ValueError('Action admissibility changes across belief interpolation endpoints')
    low = np.where(np.isneginf(low), 0., low)
    high = np.where(np.isneginf(high), 0., high)
    return low + (high - low) * frac[:, None] + shift


class GridPolicy:
    def __init__(self, mode, fit, episodes, bank, *, regime_mode=None):
        if mode not in {'active', 'noinfo', 'myopic', 'voi1'}:
            raise ValueError(mode)
        resolved_regime = getattr(bank, 'regime_mode', 'symmetric') if regime_mode is None else regime_mode
        if resolved_regime not in REGIME_MODES:
            raise ValueError(f'Unknown regime_mode {resolved_regime!r}')
        self.mode, self.bank = mode, bank
        self.regime_mode = resolved_regime
        self.tables = bank.learner_tables('active' if mode == 'myopic' else mode)
        self.initial_log_weights = np.array(fit.log_weights, dtype=float, copy=True)
        self.log_weights = np.broadcast_to(self.initial_log_weights,
                                           (episodes, len(CANDIDATE_THETA))).copy()
        self.beliefs = np.full_like(self.log_weights, .5)
        self.starting_posterior_hash = array_hash(self.initial_log_weights)
        self.predictive_loglik = np.zeros(episodes)

    def predict_regime(self):
        return np.sum(np.exp(self.log_weights)*self.beliefs, axis=1)

    def predict_rho(self):
        mean_rho = regime_mean_rho(self.beliefs, CANDIDATE_THETA[None, :], self.regime_mode)
        return np.sum(np.exp(self.log_weights) * mean_rho, axis=1)

    def _effective_beliefs(self, observation):
        return self.beliefs

    def choose(self, observation):
        if not 0 <= observation.t < observation.horizon:
            raise ValueError('Cannot choose an action after the terminal horizon')
        remaining = 1 if self.mode == 'myopic' else observation.horizon-observation.t
        weights = np.exp(self.log_weights)
        beliefs = self._effective_beliefs(observation)
        scores = np.zeros((len(observation.inventory), 11))
        for m, table in enumerate(self.tables):
            scores += weights[:, m, None]*interpolate_scores(
                table, remaining, observation.inventory, observation.signal,
                beliefs[:, m], self.bank.qmax)
        scores[~observation.admissible_actions] = -np.inf
        return stable_argmax(scores, observation.admissible_actions, axis=1).astype(np.int8)

    def update(self, feedback):
        self.beliefs, self.log_weights, self.predictive_loglik = filter_step(
            self.beliefs, self.log_weights, feedback.signal, feedback.return_,
            feedback.action, feedback.fills, CANDIDATE_THETA, CANDIDATE_KAPPA,
            regime_mode=self.regime_mode)


class PeriodicProbePolicy(GridPolicy):
    """Intermediate baseline: noinfo DP augmented with deterministic periodic deep probes.

    Avoids absorbing abstention lockout without solving an active Bellman recursion:
    after `probe_gap` consecutive non-passive periods, submits the cheapest legal deep
    probe (default action 8; falls back to single-sided deep quote at inventory limits).
    """

    def __init__(self, fit, episodes, bank, *, probe_gap=12, probe_action=8, regime_mode=None):
        if isinstance(probe_gap, (bool, np.bool_)) or not isinstance(probe_gap, (int, np.integer)) or probe_gap < 1:
            raise ValueError('probe_gap must be a positive integer')
        if probe_action not in range(1, 9):
            raise ValueError('probe_action must be a passive quoting action in 1..8')
        super().__init__('noinfo', fit, episodes, bank, regime_mode=regime_mode)
        self.probe_gap = int(probe_gap)
        self.probe_action = int(probe_action)
        self.passive_gap = np.zeros(episodes, dtype=int)
        self._fallback_order = tuple(dict.fromkeys((self.probe_action, 8, 2, 6, 4, 1, 3)))

    def choose(self, observation):
        actions = super().choose(observation)
        if observation.t >= observation.horizon - 1:
            return actions
        needs_probe = ((actions == 0) | (actions >= 9)) & (self.passive_gap >= self.probe_gap)
        if np.any(needs_probe):
            actions = actions.copy()
            for ep in np.flatnonzero(needs_probe):
                mask = observation.admissible_actions[ep]
                for candidate in self._fallback_order:
                    if mask[candidate]:
                        actions[ep] = candidate
                        break
        return actions

    def update(self, feedback):
        is_passive = (feedback.action >= 1) & (feedback.action <= 8)
        self.passive_gap = np.where(is_passive, 0, self.passive_gap + 1)
        super().update(feedback)


class BeliefUCBPolicy(GridPolicy):
    """Intermediate baseline: noinfo DP evaluated at an optimistic belief lower bound.

    Replaces b by max(0, b - ucb_coef * sqrt(b * (1 - b))) when scoring actions with
    remaining > 1, encouraging quoting when regime uncertainty is high while keeping
    Bayesian filtering exact.
    """

    def __init__(self, fit, episodes, bank, *, ucb_coef=0.5, regime_mode=None):
        if isinstance(ucb_coef, (bool, np.bool_)) or not np.isfinite(ucb_coef) or ucb_coef < 0:
            raise ValueError('ucb_coef must be a finite nonnegative float')
        super().__init__('noinfo', fit, episodes, bank, regime_mode=regime_mode)
        self.ucb_coef = float(ucb_coef)

    def _effective_beliefs(self, observation):
        if observation.t >= observation.horizon - 1 or self.ucb_coef == 0.0:
            return self.beliefs
        std = np.sqrt(np.maximum(0.0, self.beliefs * (1.0 - self.beliefs)))
        return np.clip(self.beliefs - self.ucb_coef * std, 0.0, 1.0)


class OneStepVOIPolicy(GridPolicy):
    """Intermediate baseline: exact 1-step active VOI backup over noinfo continuation."""

    def __init__(self, fit, episodes, bank, *, regime_mode=None):
        super().__init__('voi1', fit, episodes, bank, regime_mode=regime_mode)


def _action_phi_sums():
    """Precompute sum_s I_s * phi(Phi^{-1}(p(x, s, depth))) for x in (-1,0,1), action 0..10."""
    table = np.zeros((3, 11), dtype=float)
    for xi, x in enumerate((-1, 0, 1)):
        for action in range(1, 9):
            total = 0.0
            for side, depth in zip((1, -1), ACTIONS[action]):
                if depth >= 0:
                    thr = float(ndtri(fill_probability(x, side, int(depth))))
                    total += float(np.exp(-0.5 * thr * thr) / np.sqrt(2.0 * np.pi))
            table[xi, action] = total
    table.setflags(write=False)
    return table


_ACTION_PHI_SUM = _action_phi_sums()


class AdaptiveGridPolicy(GridPolicy):
    """Stress-resilient Bayesian learner with tempered/adaptive prior and signal-slope filter.

    Addresses two structural failure modes of the frozen-pilot GridPolicy while
    preserving the strict public-data boundary:
      1. Pilot kappa lock-in under non-Markov/fixed-duration shifts: configurable
         prior regularization (`prior_mode='uniform_kappa' | 'floor' | 'tempered' | 'raw'`)
         plus optional per-step Markov `model_drift`.
      2. Signal-dependent adverse selection (`rho(x) = rho_0 * (1 + gamma * x)`):
         causal ridge estimator of `gamma` from sign-aligned public execution residuals,
         feeding both the immediate selection-cost adjustment and the online filter.
    """

    def __init__(
        self,
        mode,
        fit,
        episodes,
        bank,
        *,
        prior_mode='uniform_kappa',
        floor_eps=0.02,
        temper_beta=1.0,
        model_drift=0.0,
        adapt_signal_slope=False,
        slope_ridge=10.0,
        slope_clip=0.35,
        regime_mode=None,
    ):
        if prior_mode not in {'raw', 'floor', 'uniform_kappa', 'tempered'}:
            raise ValueError(f'Unknown prior_mode {prior_mode!r}')
        if isinstance(slope_ridge, (bool, np.bool_)) or not np.isfinite(slope_ridge) or slope_ridge <= 0:
            raise ValueError('slope_ridge must be positive and finite')
        if isinstance(slope_clip, (bool, np.bool_)) or not np.isfinite(slope_clip) or not 0.0 <= slope_clip < 0.9:
            raise ValueError('slope_clip must lie in [0, 0.9)')
        super().__init__(mode, fit, episodes, bank, regime_mode=regime_mode)
        self.prior_mode = prior_mode
        self.model_drift = float(model_drift)
        self.adapt_signal_slope = bool(adapt_signal_slope)
        self.slope_ridge = float(slope_ridge)
        self.slope_clip = float(slope_clip)
        if prior_mode == 'uniform_kappa':
            init_lw = temper_pilot_posterior(
                fit.log_weights,
                floor_eps=floor_eps,
                temper_beta=temper_beta,
                reset_kappa=True,
                candidate_theta=CANDIDATE_THETA,
                candidate_kappa=CANDIDATE_KAPPA,
            )
        elif prior_mode == 'floor':
            init_lw = temper_pilot_posterior(fit.log_weights, floor_eps=floor_eps, temper_beta=1.0)
        elif prior_mode == 'tempered':
            init_lw = temper_pilot_posterior(fit.log_weights, floor_eps=floor_eps, temper_beta=temper_beta)
        else:
            init_lw = np.array(fit.log_weights, dtype=float, copy=True)
        self.initial_log_weights = np.array(init_lw, dtype=float, copy=True)
        self.log_weights = np.broadcast_to(self.initial_log_weights, (episodes, len(CANDIDATE_THETA))).copy()
        self.starting_posterior_hash = array_hash(self.initial_log_weights)
        self._slope_num = np.zeros(episodes, dtype=float)
        self._slope_den = np.zeros(episodes, dtype=float)
        self.gamma_hat = np.zeros(episodes, dtype=float)

    def predict_rho_at(self, signal):
        """Signal-conditioned predicted adverse-selection correlation."""
        base = self.predict_rho()
        if not self.adapt_signal_slope:
            return base
        return np.clip(base * (1.0 + self.gamma_hat * np.asarray(signal, dtype=float)), -0.999999, 0.999999)

    def choose(self, observation):
        if not 0 <= observation.t < observation.horizon:
            raise ValueError('Cannot choose an action after the terminal horizon')
        remaining = 1 if self.mode == 'myopic' else observation.horizon - observation.t
        weights = np.exp(self.log_weights)
        beliefs = self._effective_beliefs(observation)
        scores = np.zeros((len(observation.inventory), 11))
        for m, table in enumerate(self.tables):
            scores += weights[:, m, None] * interpolate_scores(
                table, remaining, observation.inventory, observation.signal,
                beliefs[:, m], self.bank.qmax,
            )
        if self.adapt_signal_slope and np.any(self.gamma_hat != 0.0):
            base_rho = self.predict_rho()
            x = observation.signal.astype(float)
            phi_row = _ACTION_PHI_SUM[observation.signal + 1]
            # Exact immediate expected selection-cost shift for rho(x) = rho_0 * (1 + gamma * x).
            scores -= SIGMA * (self.gamma_hat * x * base_rho)[:, None] * phi_row
        scores[~observation.admissible_actions] = -np.inf
        return stable_argmax(scores, observation.admissible_actions, axis=1).astype(np.int8)

    def update(self, feedback):
        pre_rho = self.predict_rho()
        state_slope = self.gamma_hat if self.adapt_signal_slope else 0.0
        self.beliefs, self.log_weights, self.predictive_loglik = adaptive_filter_step(
            self.beliefs,
            self.log_weights,
            feedback.signal,
            feedback.return_,
            feedback.action,
            feedback.fills,
            CANDIDATE_THETA,
            CANDIDATE_KAPPA,
            regime_mode=self.regime_mode,
            model_drift=self.model_drift,
            state_slope=state_slope,
        )
        if self.adapt_signal_slope:
            res = sign_weighted_residual(
                feedback.signal, feedback.return_, feedback.action, feedback.fills, pre_rho,
            )
            self._slope_num += res['regressor'] * res['target']
            self._slope_den += res['regressor'] ** 2
            self.gamma_hat = np.clip(
                self._slope_num / (self.slope_ridge + self._slope_den),
                -self.slope_clip,
                self.slope_clip,
            )


class FixedPolicy:
    def __init__(self, mode, episodes, bank):
        if mode not in {'abstain', 'taker', 'independent'}:
            raise ValueError(mode)
        self.mode, self.bank, self.episodes = mode, bank, episodes
        self.table = None if mode == 'abstain' else bank.table(0., .02, mode)
        self.starting_posterior_hash = 'not_data_dependent'
        self.predictive_loglik = np.zeros(episodes)

    def choose(self, observation):
        if not 0 <= observation.t < observation.horizon:
            raise ValueError('Cannot choose an action after the terminal horizon')
        if self.mode == 'abstain':
            return np.zeros(self.episodes, dtype=np.int8)
        scores = interpolate_scores(self.table, observation.horizon-observation.t,
                                    observation.inventory, observation.signal,
                                    np.full(self.episodes, .5), self.bank.qmax)
        scores[~observation.admissible_actions] = -np.inf
        valid = observation.admissible_actions.copy()
        if self.mode == 'taker':
            scores[:, 1:9] = -np.inf
            valid[:, 1:9] = False
        return stable_argmax(scores, valid, axis=1).astype(np.int8)

    def update(self, feedback):
        pass

    def predict_rho(self):
        return np.zeros(self.episodes)


class FullInformationReference:
    """Evaluator-only benchmark: explicitly receives current H, never future H."""

    def __init__(self, theta, kappa, bank):
        self.table = bank.table(theta, kappa, 'full')
        self.bank = bank
        self.starting_posterior_hash = 'privileged_reference'

    def choose(self, observation, current_regime):
        remaining = observation.horizon - observation.t
        stored = self.table.q_values.shape[0] - 1
        max_horizon = getattr(self.table, 'horizon', None)
        max_horizon = stored if max_horizon is None else int(max_horizon)
        if not 1 <= remaining <= max_horizon:
            raise ValueError('remaining must identify a positive solved horizon')
        eff_remaining = min(int(remaining), stored)
        shift = (int(remaining) - eff_remaining) * float(getattr(self.table, 'turnpike_gain', 0.0))
        indices = (np.asarray(current_regime) > 0).astype(int)
        scores = np.array(
            self.table.q_values[
                eff_remaining,
                observation.inventory + self.bank.qmax,
                observation.signal + 1,
                indices,
                :,
            ],
            copy=True,
        )
        scores = np.where(np.isneginf(scores), -np.inf, scores + shift)
        scores[~observation.admissible_actions] = -np.inf
        return stable_argmax(scores, observation.admissible_actions, axis=1).astype(np.int8)

    def update(self, feedback):
        pass
