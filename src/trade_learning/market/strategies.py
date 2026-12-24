"""Industry-standard market-making baselines and Bayesian HMM controllers.

Implements a matched 6-strategy ladder for strict out-of-sample comparison:
  * ``B0_StaticTouch``: Naive symmetric BBO quoting with hard inventory cap.
  * ``B1_AvellanedaStoikov``: Train-calibrated static AS/GLFT optimal quoting.
  * ``B2_StaticCarteaJaimungal``: Adds train-calibrated L1/OFI short-horizon
    alpha skew and static adverse-selection spread widening.
  * ``B3_AdaptiveEWMA_CJ``: Strong desk baseline adding online EWMA volatility
    and vol-scaled intensity/adverse-selection adaptation (no regime HMM).
  * ``M1_PublicHMM_CJ``: Online exact Bayesian 3-state HMM filter over public
    microstructure flow -> regime-adaptive quoting & toxic-sweep defense.
  * ``M2_ExecFeedbackHMM_CJ``: Matched ablation of M1 adding strictly causal
    private execution feedback (selected fill/non-fill depth likelihoods,
    latency pick-off evidence, matured own-fill markouts, and defensive probing).
  * ``M3_LeadLagHMM_CJ``: Extends M1 with strictly causal cross-asset BTC
    lead-lag, multi-horizon Cont-Kukanov-Stoikov OFI, and Hawkes self-excitation
    alpha in the reservation price and directional sweep filter.
  * ``M4_AsymSkewLeadLagHMM_CJ``: Combines M3 with asymmetric one-sided toxic
    half-spread widening, one-sided directional pull-back (pulling only the
    exposed side while quoting passively on the safe side), Hawkes burst
    spread defense, and toxic-regime adaptive inventory skew.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .alpha import DayAlphaSignals
from .calibration import MarketCalibration, OnlineToxicityFilter
from .replay import (
    MarketSnapshot,
    PrivateExecutionFeedback,
    QuoteAction,
    round_price_to_tick,
)


@dataclass(frozen=True, slots=True)
class StrategyParams:
    """Shared frozen control parameters across the strategy ladder."""

    gamma: float = 0.05
    tau_eff_s: float = 10.0
    alpha_weight: float = 1.5
    as_weight: float = 0.75
    min_half_spread_bps: float = 0.25
    max_half_spread_bps: float = 12.0
    # Regime-adaptive defense parameters (used by M1 & M2)
    toxic_gamma_mult: float = 1.0
    toxic_pull_threshold: float = 0.50
    toxic_hard_threshold: float = 0.72
    l1_side_filter: float = 0.35
    # Matched private execution-feedback parameters (used ONLY by M2)
    private_toxicity_boost: float = 0.12
    private_pickoff_boost: float = 0.25
    probe_gap_steps: int = 30
    # Optional emergency inventory trim threshold (fraction of qmax; >1 disables)
    emergency_taker_frac: float = 1.1


def _glft_half_spread_bps(
    gamma: float, sigma_bps: float, kappa_per_bps: float, tau_eff_s: float
) -> float:
    """Stationary Avellaneda-Stoikov / GLFT optimal half-spread in bps."""
    g = max(gamma, 1e-6)
    k = max(kappa_per_bps, 1e-4)
    return (1.0 / g) * math.log1p(g / k) + 0.5 * g * (sigma_bps * sigma_bps) * tau_eff_s


def _build_quotes_from_reservation(
    snapshot: MarketSnapshot,
    res_shift_bps: float,
    half_spread_bid_bps: float,
    half_spread_ask_bps: float,
    *,
    allow_bid: bool = True,
    allow_ask: bool = True,
    taker_clips: int = 0,
) -> QuoteAction:
    """Convert bps reservation shift & half-spreads into valid tick-rounded quotes."""
    mid = snapshot.mid_px
    tick = snapshot.tick_size
    q = snapshot.inventory_clips
    qmax = snapshot.max_inventory_clips

    bid_px: float | None = None
    ask_px: float | None = None
    bid_clips = 0
    ask_clips = 0

    if allow_bid and q < qmax:
        raw_b = mid * (1.0 + (res_shift_bps - half_spread_bid_bps) * 1e-4)
        # Never knowingly cross the current ask (stay passive)
        capped_b = min(raw_b, snapshot.ask_px - tick)
        bid_px = round_price_to_tick(capped_b, tick, side=1)
        if bid_px < snapshot.ask_px - 1e-12:
            bid_clips = 1
        else:
            bid_px = None

    if allow_ask and q > -qmax:
        raw_a = mid * (1.0 + (res_shift_bps + half_spread_ask_bps) * 1e-4)
        floored_a = max(raw_a, snapshot.bid_px + tick)
        ask_px = round_price_to_tick(floored_a, tick, side=-1)
        if ask_px > snapshot.bid_px + 1e-12:
            ask_clips = 1
        else:
            ask_px = None

    return QuoteAction(
        bid_px=bid_px,
        ask_px=ask_px,
        bid_clips=bid_clips,
        ask_clips=ask_clips,
        taker_clips=taker_clips,
    )


class StaticTouchStrategy:
    """B0: Naive symmetric touch (or fixed-offset) quoting with inventory cap."""

    name = "B0_StaticTouch"

    def __init__(self, offset_bps: float = 0.0) -> None:
        self.offset_bps = float(offset_bps)

    def reset(self, symbol: str, tick_size: float) -> None:
        pass

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        q = snapshot.inventory_clips
        qmax = snapshot.max_inventory_clips
        tick = snapshot.tick_size
        bid_px: float | None = None
        ask_px: float | None = None
        bid_clips = 0
        ask_clips = 0
        if q < qmax:
            raw_b = snapshot.bid_px * (1.0 - self.offset_bps * 1e-4)
            bid_px = round_price_to_tick(raw_b, tick, side=1)
            bid_clips = 1
        if q > -qmax:
            raw_a = snapshot.ask_px * (1.0 + self.offset_bps * 1e-4)
            ask_px = round_price_to_tick(raw_a, tick, side=-1)
            ask_clips = 1
        return QuoteAction(
            bid_px=bid_px, ask_px=ask_px, bid_clips=bid_clips, ask_clips=ask_clips
        )


class AvellanedaStoikovStrategy:
    """B1: Train-calibrated static Avellaneda-Stoikov / GLFT market maker."""

    name = "B1_AvellanedaStoikov"

    def __init__(
        self, calibration: MarketCalibration, params: StrategyParams | None = None
    ) -> None:
        self.cal = calibration
        self.params = params or StrategyParams()
        self._half_spread = min(
            max(
                _glft_half_spread_bps(
                    self.params.gamma,
                    self.cal.sigma_bps_per_sqrt_s,
                    self.cal.kappa_per_bps,
                    self.params.tau_eff_s,
                ),
                self.params.min_half_spread_bps,
            ),
            self.params.max_half_spread_bps,
        )
        self._skew_per_clip = (
            self.params.gamma
            * (self.cal.sigma_bps_per_sqrt_s**2)
            * self.params.tau_eff_s
        )

    def reset(self, symbol: str, tick_size: float) -> None:
        pass

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        res_shift = -snapshot.inventory_clips * self._skew_per_clip
        return _build_quotes_from_reservation(
            snapshot, res_shift, self._half_spread, self._half_spread
        )


class StaticCarteaJaimungalStrategy:
    """B2: Static Cartea-Jaimungal with L1/OFI alpha skew and static AS widening."""

    name = "B2_StaticCarteaJaimungal"

    def __init__(
        self,
        calibration: MarketCalibration,
        params: StrategyParams | None = None,
        dt_s: float = 1.0,
    ) -> None:
        self.cal = calibration
        self.params = params or StrategyParams()
        self.dt_s = float(dt_s)
        self._a5 = 1.0 - math.exp(-math.log(2.0) / (5.0 / self.dt_s))
        self._a3 = 1.0 - math.exp(-math.log(2.0) / (3.0 / self.dt_s))
        base_hs = _glft_half_spread_bps(
            self.params.gamma,
            self.cal.sigma_bps_per_sqrt_s,
            self.cal.kappa_per_bps,
            self.params.tau_eff_s,
        )
        self._half_spread = min(
            max(
                base_hs + self.params.as_weight * self.cal.static_adverse_selection_bps,
                self.params.min_half_spread_bps,
            ),
            self.params.max_half_spread_bps,
        )
        self._skew_per_clip = (
            self.params.gamma
            * (self.cal.sigma_bps_per_sqrt_s**2)
            * self.params.tau_eff_s
        )
        self._ewma_ofi = 0.0
        self._ewma_ret = 0.0
        self._init = False

    def reset(self, symbol: str, tick_size: float) -> None:
        self._ewma_ofi = 0.0
        self._ewma_ret = 0.0
        self._init = False

    def _update_alpha_state(self, snapshot: MarketSnapshot) -> float:
        if not self._init:
            self._ewma_ofi = snapshot.vol_imbalance
            self._ewma_ret = snapshot.mid_ret_bps
            self._init = True
        else:
            self._ewma_ofi = (
                self._a5 * snapshot.vol_imbalance + (1.0 - self._a5) * self._ewma_ofi
            )
            self._ewma_ret = (
                self._a3 * snapshot.mid_ret_bps + (1.0 - self._a3) * self._ewma_ret
            )
        return self.cal.predict_alpha_bps(
            snapshot.l1_imbalance,
            snapshot.microprice_skew_bps,
            self._ewma_ofi,
            self._ewma_ret,
        )

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        alpha_bps = self._update_alpha_state(snapshot)
        res_shift = (
            self.params.alpha_weight * alpha_bps
            - snapshot.inventory_clips * self._skew_per_clip
        )
        return _build_quotes_from_reservation(
            snapshot, res_shift, self._half_spread, self._half_spread
        )


class AdaptiveEWMACarteaJaimungalStrategy:
    """B3: Online EWMA volatility + vol-scaled kappa/AS + OFI alpha (no HMM)."""

    name = "B3_AdaptiveEWMA_CJ"

    def __init__(
        self,
        calibration: MarketCalibration,
        params: StrategyParams | None = None,
        dt_s: float = 1.0,
    ) -> None:
        self.cal = calibration
        self.params = params or StrategyParams()
        self.dt_s = float(dt_s)
        self._a10 = 1.0 - math.exp(-math.log(2.0) / (10.0 / self.dt_s))
        self._a5 = 1.0 - math.exp(-math.log(2.0) / (5.0 / self.dt_s))
        self._a3 = 1.0 - math.exp(-math.log(2.0) / (3.0 / self.dt_s))
        self._ewma_var = float(calibration.sigma_bps_per_sqrt_s**2) * self.dt_s
        self._ewma_ofi = 0.0
        self._ewma_ret = 0.0
        self._init = False

    def reset(self, symbol: str, tick_size: float) -> None:
        self._ewma_var = float(self.cal.sigma_bps_per_sqrt_s**2) * self.dt_s
        self._ewma_ofi = 0.0
        self._ewma_ret = 0.0
        self._init = False

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        sq = snapshot.mid_ret_bps * snapshot.mid_ret_bps
        if not self._init:
            self._ewma_var = max(
                sq, float(self.cal.sigma_bps_per_sqrt_s**2) * self.dt_s
            )
            self._ewma_ofi = snapshot.vol_imbalance
            self._ewma_ret = snapshot.mid_ret_bps
            self._init = True
        else:
            self._ewma_var = self._a10 * sq + (1.0 - self._a10) * self._ewma_var
            self._ewma_ofi = (
                self._a5 * snapshot.vol_imbalance + (1.0 - self._a5) * self._ewma_ofi
            )
            self._ewma_ret = (
                self._a3 * snapshot.mid_ret_bps + (1.0 - self._a3) * self._ewma_ret
            )

        sig_g = self.cal.sigma_bps_per_sqrt_s
        sigma_raw = math.sqrt(max(self._ewma_var, 1e-6) / self.dt_s)
        sigma_t = min(max(sigma_raw, 0.25 * sig_g), 4.0 * sig_g)
        vol_ratio = sigma_t / max(sig_g, 1e-3)
        kappa_t = min(max(self.cal.kappa_per_bps / vol_ratio, 0.08), 3.0)
        as_t = self.cal.static_adverse_selection_bps * vol_ratio

        p = self.params
        base_hs = _glft_half_spread_bps(p.gamma, sigma_t, kappa_t, p.tau_eff_s)
        hs = min(
            max(base_hs + p.as_weight * as_t, p.min_half_spread_bps),
            p.max_half_spread_bps,
        )
        alpha_bps = self.cal.predict_alpha_bps(
            snapshot.l1_imbalance,
            snapshot.microprice_skew_bps,
            self._ewma_ofi,
            self._ewma_ret,
        )
        res_shift = (
            p.alpha_weight * alpha_bps
            - snapshot.inventory_clips * p.gamma * (sigma_t * sigma_t) * p.tau_eff_s
        )
        return _build_quotes_from_reservation(snapshot, res_shift, hs, hs)


class BayesianHMMCarteaJaimungalStrategy:
    """M1 (public-only) and M2 (public+private execution feedback) HMM controller.

    Both variants share identical quoting rules, alpha model, and pull-back
    thresholds. Only ``use_private_feedback`` differs between M1 and M2, giving
    an exact matched ablation of private execution feedback on real markets.
    """

    def __init__(
        self,
        calibration: MarketCalibration,
        *,
        use_private_feedback: bool = False,
        params: StrategyParams | None = None,
        dt_s: float = 1.0,
        record_beliefs: bool = False,
    ) -> None:
        self.cal = calibration
        self.use_private_feedback = bool(use_private_feedback)
        self.name = (
            "M2_ExecFeedbackHMM_CJ" if self.use_private_feedback else "M1_PublicHMM_CJ"
        )
        self.params = params or StrategyParams()
        self.dt_s = float(dt_s)
        self.record_beliefs = bool(record_beliefs)
        self.filter = OnlineToxicityFilter(
            calibration.hmm,
            dt_s=self.dt_s,
            use_private_feedback=self.use_private_feedback,
        )
        self.belief_history: list[np.ndarray] = []

    def reset(self, symbol: str, tick_size: float) -> None:
        self.filter.reset()
        self.belief_history = []

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        belief = self.filter.update(snapshot, feedback)
        if self.record_beliefs:
            self.belief_history.append(belief.copy())

        p = self.params
        flt = self.filter
        p_toxic = flt.toxic_prob

        # Conservative volatility envelope: never quote tighter than either
        # the HMM regime expectation or instantaneous 10s EWMA volatility.
        sig_g = self.cal.sigma_bps_per_sqrt_s
        sigma_hmm = flt.expected_sigma_bps
        sigma_loc = min(max(flt.sigma_10s_bps, 0.25 * sig_g), 4.0 * sig_g)
        sigma_t = max(sigma_hmm, sigma_loc)
        vol_ratio = sigma_t / max(sig_g, 1e-3)
        kappa_t = min(max(self.cal.kappa_per_bps / vol_ratio, 0.08), 3.0)
        as_t = max(
            flt.expected_adverse_selection_bps,
            self.cal.static_adverse_selection_bps * vol_ratio,
        )

        # Effective toxicity probability (M2 incorporates private excess toxicity)
        p_toxic_eff = p_toxic
        if self.use_private_feedback:
            realized_as = max(0.0, -flt.private_markout_ewma)
            excess_as = max(0.0, realized_as - as_t)
            p_toxic_eff = min(
                1.0,
                p_toxic
                + p.private_toxicity_boost * excess_as
                + p.private_pickoff_boost * flt.private_pickoff_ewma,
            )

        gamma_t = p.gamma * (1.0 + 0.35 * p.toxic_gamma_mult * p_toxic_eff)
        base_hs = _glft_half_spread_bps(gamma_t, sigma_t, kappa_t, p.tau_eff_s)
        hs_base = min(
            max(base_hs + p.as_weight * as_t, p.min_half_spread_bps),
            p.max_half_spread_bps,
        )

        alpha_bps = self.cal.predict_alpha_bps(
            snapshot.l1_imbalance,
            snapshot.microprice_skew_bps,
            flt.ewma_ofi_5s,
            flt.ewma_ret_3s,
        )
        # Predictive directional pressure: + = buy pressure (ask exposed), - = sell
        pred_dir = min(
            max(0.75 * snapshot.l1_imbalance + 0.25 * snapshot.vol_imbalance, -1.0),
            1.0,
        )
        hs_bid = hs_base
        hs_ask = hs_base

        q = snapshot.inventory_clips
        res_shift = (
            p.alpha_weight * alpha_bps - q * gamma_t * (sigma_t * sigma_t) * p.tau_eff_s
        )

        # Non-linear toxic-sweep pull-back (always allow inventory-reducing side!)
        allow_bid = True
        allow_ask = True
        if p_toxic_eff >= p.toxic_hard_threshold:
            allow_bid = q < 0
            allow_ask = q > 0
        elif p_toxic_eff >= p.toxic_pull_threshold:
            if pred_dir > p.l1_side_filter and q <= 0:
                allow_ask = False
            elif pred_dir < -p.l1_side_filter and q >= 0:
                allow_bid = False

        # M2 controlled probing after sustained flat periods in transition zone
        if (
            self.use_private_feedback
            and not allow_bid
            and not allow_ask
            and flt.steps_since_quote >= p.probe_gap_steps
            and p_toxic_eff < 0.88
        ):
            if pred_dir >= 0.0:
                allow_bid = True
            else:
                allow_ask = True

        # Optional emergency taker inventory trim
        taker_clips = 0
        if abs(q) >= math.ceil(p.emergency_taker_frac * snapshot.max_inventory_clips):
            taker_clips = -1 if q > 0 else 1

        return _build_quotes_from_reservation(
            snapshot,
            res_shift,
            hs_bid,
            hs_ask,
            allow_bid=allow_bid,
            allow_ask=allow_ask,
            taker_clips=taker_clips,
        )


def build_strategy_ladder(
    calibration: MarketCalibration,
    *,
    params: StrategyParams | None = None,
    dt_s: float = 1.0,
    record_hmm_beliefs: bool = False,
    m2_calibration: MarketCalibration | None = None,
) -> list[
    StaticTouchStrategy
    | AvellanedaStoikovStrategy
    | StaticCarteaJaimungalStrategy
    | AdaptiveEWMACarteaJaimungalStrategy
    | BayesianHMMCarteaJaimungalStrategy
]:
    """Instantiate the complete 6-strategy matched comparison ladder.

    ``m2_calibration`` differs from ``calibration`` only in the likelihood of
    private fills and markouts (see ``fit_private_likelihood``).
    """
    p = params or StrategyParams()
    return [
        StaticTouchStrategy(offset_bps=0.0),
        AvellanedaStoikovStrategy(calibration, params=p),
        StaticCarteaJaimungalStrategy(calibration, params=p, dt_s=dt_s),
        AdaptiveEWMACarteaJaimungalStrategy(calibration, params=p, dt_s=dt_s),
        BayesianHMMCarteaJaimungalStrategy(
            calibration,
            use_private_feedback=False,
            params=p,
            dt_s=dt_s,
            record_beliefs=record_hmm_beliefs,
        ),
        BayesianHMMCarteaJaimungalStrategy(
            m2_calibration or calibration,
            use_private_feedback=True,
            params=p,
            dt_s=dt_s,
            record_beliefs=record_hmm_beliefs,
        ),
    ]


@dataclass(frozen=True, slots=True)
class AlphaStrategyParams:
    """Frozen control parameters for M3 (lead-lag) and M4 (asymmetric skew)."""

    lead_lag_alpha_weight: float = 3.0
    asym_alpha_weight: float = 3.5
    vol_scale_min: float = 0.75
    vol_scale_max: float = 2.50
    exposed_skew_bps: float = 2.5
    burst_z_threshold: float = 1.25
    burst_widen_bps: float = 0.45
    burst_pull_excess: float = 0.75
    dir_pull_alpha_z: float = 0.75
    toxic_dir_side_filter: float = 0.22
    burst_dir_side_filter: float = 0.25
    inv_skew_toxic_bps: float = 0.20


class LeadLagHMMCarteaJaimungalStrategy:
    """M3: M1 public HMM upgraded with causal BTC lead-lag + OFI/Hawkes alpha."""

    name = "M3_LeadLagHMM_CJ"

    def __init__(
        self,
        calibration: MarketCalibration,
        signals: DayAlphaSignals,
        *,
        params: StrategyParams | None = None,
        alpha_params: AlphaStrategyParams | None = None,
        dt_s: float = 1.0,
        record_beliefs: bool = False,
    ) -> None:
        self.cal = calibration
        self.signals = signals
        self.params = params or StrategyParams()
        self.alpha_params = alpha_params or AlphaStrategyParams()
        self.dt_s = float(dt_s)
        self.record_beliefs = bool(record_beliefs)
        self.filter = OnlineToxicityFilter(
            calibration.hmm,
            dt_s=self.dt_s,
            use_private_feedback=False,
        )
        self.belief_history: list[np.ndarray] = []

    def reset(self, symbol: str, tick_size: float) -> None:
        self.filter.reset()
        self.belief_history = []

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        belief = self.filter.update(snapshot, feedback)
        if self.record_beliefs:
            self.belief_history.append(belief.copy())

        k = snapshot.step
        if k >= len(self.signals.decision_ts) or (
            int(self.signals.decision_ts[k]) != snapshot.ts_ms
        ):
            raise ValueError(
                f"DayAlphaSignals timestamp mismatch at step {k}: "
                f"snapshot={snapshot.ts_ms}"
            )

        p = self.params
        ap = self.alpha_params
        flt = self.filter
        p_toxic = flt.toxic_prob

        sig_g = self.cal.sigma_bps_per_sqrt_s
        sigma_hmm = flt.expected_sigma_bps
        sigma_loc = min(max(flt.sigma_10s_bps, 0.25 * sig_g), 4.0 * sig_g)
        sigma_t = max(sigma_hmm, sigma_loc)
        vol_ratio = sigma_t / max(sig_g, 1e-3)
        kappa_t = min(max(self.cal.kappa_per_bps / vol_ratio, 0.08), 3.0)
        as_t = max(
            flt.expected_adverse_selection_bps,
            self.cal.static_adverse_selection_bps * vol_ratio,
        )

        gamma_t = p.gamma * (1.0 + 0.35 * p.toxic_gamma_mult * p_toxic)
        base_hs = _glft_half_spread_bps(gamma_t, sigma_t, kappa_t, p.tau_eff_s)
        hs_base = min(
            max(base_hs + p.as_weight * as_t, p.min_half_spread_bps),
            p.max_half_spread_bps,
        )

        alpha_bps = float(self.signals.alpha_bps[k])
        vol_scale = min(max(vol_ratio, ap.vol_scale_min), ap.vol_scale_max)
        pred_dir = float(self.signals.directional_sweep_score[k])

        q = snapshot.inventory_clips
        res_shift = (
            ap.lead_lag_alpha_weight * alpha_bps * vol_scale
            - q * gamma_t * (sigma_t * sigma_t) * p.tau_eff_s
        )

        allow_bid = True
        allow_ask = True
        if p_toxic >= p.toxic_hard_threshold:
            allow_bid = q < 0
            allow_ask = q > 0
        elif p_toxic >= p.toxic_pull_threshold:
            if pred_dir > p.l1_side_filter and q <= 0:
                allow_ask = False
            elif pred_dir < -p.l1_side_filter and q >= 0:
                allow_bid = False

        taker_clips = 0
        if abs(q) >= math.ceil(p.emergency_taker_frac * snapshot.max_inventory_clips):
            taker_clips = -1 if q > 0 else 1

        return _build_quotes_from_reservation(
            snapshot,
            res_shift,
            hs_base,
            hs_base,
            allow_bid=allow_bid,
            allow_ask=allow_ask,
            taker_clips=taker_clips,
        )


class AsymSkewLeadLagHMMStrategy:
    """M4: M3 + asymmetric one-sided toxic skew, directional pull-back & burst defense."""

    name = "M4_AsymSkewLeadLagHMM_CJ"

    def __init__(
        self,
        calibration: MarketCalibration,
        signals: DayAlphaSignals,
        *,
        params: StrategyParams | None = None,
        alpha_params: AlphaStrategyParams | None = None,
        dt_s: float = 1.0,
        record_beliefs: bool = False,
    ) -> None:
        self.cal = calibration
        self.signals = signals
        self.params = params or StrategyParams()
        self.alpha_params = alpha_params or AlphaStrategyParams()
        self.dt_s = float(dt_s)
        self.record_beliefs = bool(record_beliefs)
        self.filter = OnlineToxicityFilter(
            calibration.hmm,
            dt_s=self.dt_s,
            use_private_feedback=False,
        )
        self.belief_history: list[np.ndarray] = []

    def reset(self, symbol: str, tick_size: float) -> None:
        self.filter.reset()
        self.belief_history = []

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        belief = self.filter.update(snapshot, feedback)
        if self.record_beliefs:
            self.belief_history.append(belief.copy())

        k = snapshot.step
        if k >= len(self.signals.decision_ts) or (
            int(self.signals.decision_ts[k]) != snapshot.ts_ms
        ):
            raise ValueError(
                f"DayAlphaSignals timestamp mismatch at step {k}: "
                f"snapshot={snapshot.ts_ms}"
            )

        p = self.params
        ap = self.alpha_params
        flt = self.filter
        p_toxic = flt.toxic_prob

        sig_g = self.cal.sigma_bps_per_sqrt_s
        sigma_hmm = flt.expected_sigma_bps
        sigma_loc = min(max(flt.sigma_10s_bps, 0.25 * sig_g), 4.0 * sig_g)
        sigma_t = max(sigma_hmm, sigma_loc)
        vol_ratio = sigma_t / max(sig_g, 1e-3)
        kappa_t = min(max(self.cal.kappa_per_bps / vol_ratio, 0.08), 3.0)
        as_t = max(
            flt.expected_adverse_selection_bps,
            self.cal.static_adverse_selection_bps * vol_ratio,
        )

        gamma_t = p.gamma * (1.0 + 0.35 * p.toxic_gamma_mult * p_toxic)
        base_hs = _glft_half_spread_bps(gamma_t, sigma_t, kappa_t, p.tau_eff_s)
        hs_base = min(
            max(base_hs + p.as_weight * as_t, p.min_half_spread_bps),
            p.max_half_spread_bps,
        )

        alpha_bps = float(self.signals.alpha_bps[k])
        alpha_z = float(self.signals.alpha_z[k])
        dir_score = float(self.signals.directional_sweep_score[k])
        burst_z = max(
            float(self.signals.hawkes_burst_z[k]),
            0.75 * float(self.signals.btc_burst_z[k]),
        )
        burst_excess = max(0.0, burst_z - ap.burst_z_threshold)
        vol_scale = min(max(vol_ratio, ap.vol_scale_min), ap.vol_scale_max)
        q = snapshot.inventory_clips

        # Asymmetric one-sided toxic widening: widen ONLY the exposed side while
        # preserving passive spread/alpha capture on the safe side.
        exposed_add = (
            ap.exposed_skew_bps * abs(dir_score) + ap.burst_widen_bps * burst_excess
        )
        if dir_score >= 0.0:
            hs_ask = min(hs_base + exposed_add, p.max_half_spread_bps)
            hs_bid = hs_base
        else:
            hs_bid = min(hs_base + exposed_add, p.max_half_spread_bps)
            hs_ask = hs_base

        # Adaptive inventory skew (intensified in toxic regimes) + lead-lag alpha
        inv_skew = q * (
            gamma_t * (sigma_t * sigma_t) * p.tau_eff_s
            + ap.inv_skew_toxic_bps * p_toxic
        )
        res_shift = ap.asym_alpha_weight * alpha_bps * vol_scale - inv_skew

        # Asymmetric one-sided directional pull-back (always allow inventory unwind)
        allow_bid = True
        allow_ask = True
        if p_toxic >= p.toxic_hard_threshold:
            allow_bid = q < 0
            allow_ask = q > 0
        else:
            if (
                alpha_z >= ap.dir_pull_alpha_z
                or (
                    p_toxic >= p.toxic_pull_threshold
                    and dir_score > ap.toxic_dir_side_filter
                )
                or (
                    burst_excess > ap.burst_pull_excess
                    and dir_score > ap.burst_dir_side_filter
                )
            ) and q <= 0:
                allow_ask = False
            if (
                alpha_z <= -ap.dir_pull_alpha_z
                or (
                    p_toxic >= p.toxic_pull_threshold
                    and dir_score < -ap.toxic_dir_side_filter
                )
                or (
                    burst_excess > ap.burst_pull_excess
                    and dir_score < -ap.burst_dir_side_filter
                )
            ) and q >= 0:
                allow_bid = False

        taker_clips = 0
        if abs(q) >= math.ceil(p.emergency_taker_frac * snapshot.max_inventory_clips):
            taker_clips = -1 if q > 0 else 1

        return _build_quotes_from_reservation(
            snapshot,
            res_shift,
            hs_bid,
            hs_ask,
            allow_bid=allow_bid,
            allow_ask=allow_ask,
            taker_clips=taker_clips,
        )


def build_extended_strategy_ladder(
    calibration: MarketCalibration,
    signals: DayAlphaSignals,
    *,
    params: StrategyParams | None = None,
    alpha_params: AlphaStrategyParams | None = None,
    dt_s: float = 1.0,
    record_hmm_beliefs: bool = False,
    m2_calibration: MarketCalibration | None = None,
) -> list[
    StaticTouchStrategy
    | AvellanedaStoikovStrategy
    | StaticCarteaJaimungalStrategy
    | AdaptiveEWMACarteaJaimungalStrategy
    | BayesianHMMCarteaJaimungalStrategy
    | LeadLagHMMCarteaJaimungalStrategy
    | AsymSkewLeadLagHMMStrategy
]:
    """Instantiate the full 8-strategy ladder (B0..M2 plus M3 and M4)."""
    p = params or StrategyParams()
    ap = alpha_params or AlphaStrategyParams()
    base = list(
        build_strategy_ladder(
            calibration,
            params=p,
            dt_s=dt_s,
            record_hmm_beliefs=record_hmm_beliefs,
            m2_calibration=m2_calibration,
        )
    )
    return [
        *base,
        LeadLagHMMCarteaJaimungalStrategy(
            calibration,
            signals,
            params=p,
            alpha_params=ap,
            dt_s=dt_s,
            record_beliefs=record_hmm_beliefs,
        ),
        AsymSkewLeadLagHMMStrategy(
            calibration,
            signals,
            params=p,
            alpha_params=ap,
            dt_s=dt_s,
            record_beliefs=record_hmm_beliefs,
        ),
    ]
