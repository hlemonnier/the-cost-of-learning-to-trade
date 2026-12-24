"""Train-only fit of the likelihood M2 applies to its own executions.

The depth-intensity curve in ``MarketCalibration`` counts every step in which a
trade reached a price. A resting order fills far less often than that, because
it waits in a queue and competes for a print's size. Reading M2's fills through
that curve therefore treats ordinary non-fills as evidence. This module fits the
fill and 1 s markout likelihoods on the fills M1 actually gets over Train days,
under the same fill model as the one being evaluated.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from .calibration import MarketCalibration
from .replay import (
    FillModel,
    MarketSnapshot,
    PrivateExecutionFeedback,
    QuoteAction,
    ReplayConfig,
    ReplayIndex,
    run_replay,
)
from .strategies import BayesianHMMCarteaJaimungalStrategy, StrategyParams

_MARKOUT_CLIP_BPS = 20.0  # same clip as OnlineToxicityFilter.update
_MIN_REGIME_WEIGHT = 5.0


class _PublicFeedbackRecorder:
    """Runs M1 unchanged and records its fills against its public belief."""

    name = "M1_PublicHMM_CJ"

    def __init__(self, strategy: BayesianHMMCarteaJaimungalStrategy) -> None:
        self.strategy = strategy
        self.sides: list[tuple[float, ...]] = []  # depth, filled, belief x3
        self.markouts: list[tuple[float, ...]] = []  # markout, belief x3

    def reset(self, symbol: str, tick_size: float) -> None:
        self.strategy.reset(symbol, tick_size)

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        belief = tuple(self.strategy.filter.belief.tolist())
        if feedback.submitted_bid:
            self.sides.append((feedback.bid_depth_bps, feedback.filled_bid, *belief))
        if feedback.submitted_ask:
            self.sides.append((feedback.ask_depth_bps, feedback.filled_ask, *belief))
        for m in feedback.matured_markouts:
            mk = min(max(m.markout_bps, -_MARKOUT_CLIP_BPS), _MARKOUT_CLIP_BPS)
            self.markouts.append((mk, *belief))
        return self.strategy.on_step(snapshot, feedback)


def _fit_fill_intensity(
    depth: np.ndarray, filled: np.ndarray, weight: np.ndarray, dt_s: float
) -> tuple[float, float]:
    """Weighted maximum likelihood of ``P(fill) = 1 - exp(-A exp(-kappa d) dt)``."""
    total = float(np.sum(weight))

    def nll(theta: np.ndarray) -> float:
        lam = np.exp(theta[0] - np.exp(theta[1]) * depth) * dt_s
        p = np.clip(-np.expm1(-lam), 1e-6, 1.0 - 1e-6)
        ll = np.where(filled, np.log(p), np.log1p(-p))
        return -float(np.sum(weight * ll)) / total

    fit = minimize(nll, np.log([0.03, 0.5]), method="Nelder-Mead")
    return float(np.exp(fit.x[0])), float(np.exp(fit.x[1]))


def fit_private_likelihood(
    train_indices: list[ReplayIndex],
    calibration: MarketCalibration,
    *,
    fill_model: FillModel,
    params: StrategyParams | None = None,
    latency_ms: int = 50,
) -> MarketCalibration:
    """Return ``calibration`` with M2's private likelihood fitted on Train fills.

    Regimes M1 hardly visits keep their previous values. Everything M1 and the
    baselines use is left untouched.
    """
    if not train_indices:
        raise ValueError("fit_private_likelihood requires >= 1 train index")
    dt_s = train_indices[0].decision_interval_ms / 1_000.0
    cfg = ReplayConfig(
        decision_interval_ms=train_indices[0].decision_interval_ms,
        latency_ms=latency_ms,
        fill_model=fill_model,
    )
    recorder = _PublicFeedbackRecorder(
        BayesianHMMCarteaJaimungalStrategy(
            calibration, use_private_feedback=False, params=params, dt_s=dt_s
        )
    )
    for index in train_indices:
        run_replay(index, recorder, cfg, backend="python", record_fills=False)

    hmm = calibration.hmm
    intensity = hmm.regime_A_per_s.copy()
    kappa = hmm.regime_kappa_per_bps.copy()
    mk_mean = hmm.regime_private_mk1s_mean_bps.copy()
    mk_std = hmm.regime_private_mk1s_std_bps.copy()
    sides = np.array(recorder.sides, dtype=np.float64).reshape(-1, 5)
    markouts = np.array(recorder.markouts, dtype=np.float64).reshape(-1, 4)
    for s in range(hmm.n_states):
        w = sides[:, 2 + s]
        filled = sides[:, 1] > 0.5
        if np.sum(w[filled]) > _MIN_REGIME_WEIGHT:
            intensity[s], kappa[s] = _fit_fill_intensity(sides[:, 0], filled, w, dt_s)
        w = markouts[:, 1 + s]
        if np.sum(w) > _MIN_REGIME_WEIGHT:
            mk_mean[s] = np.average(markouts[:, 0], weights=w)
            var = np.average((markouts[:, 0] - mk_mean[s]) ** 2, weights=w)
            mk_std[s] = np.sqrt(max(var, 0.25))
    return replace(
        calibration,
        hmm=replace(
            hmm,
            regime_A_per_s=intensity,
            regime_kappa_per_bps=kappa,
            regime_private_mk1s_mean_bps=mk_mean,
            regime_private_mk1s_std_bps=mk_std,
        ),
    )
