"""Loader and typed NumPy wrappers for the optional C++20 replay extension.

Exposes:
  * ``HAS_CPP_EXT`` (``bool``) and ``BACKEND`` (``"cpp"`` or ``"python"``).
  * ``build_replay_index_cpp``: single-pass C++20 causal feature & pointer scan.
  * ``replay_strategy_cpp``: full C++20 hot loop for built-in ``B0..M2``
    strategies plus optional causal ``extra_alpha_bps``, ``dir_signal``,
    ``asym_toxic_skew``, and ``one_sided_toxic_pull`` hooks.
  * ``replay_precomputed_quotes_cpp``: C++20 event-driven LOB fill / latency /
    queue-depletion / L2 / waterfall kernel for arbitrary precomputed quotes.
  * ``replay_reservation_schedule_cpp``: C++20 dynamic inventory-skewed
    reservation & half-spread schedule kernel for arbitrary public-signal
    strategies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

try:
    from . import _fast_replay
except ImportError:  # pragma: no cover - pure-Python fallback path
    _fast_replay = None

if TYPE_CHECKING:
    from .calibration import MarketCalibration
    from .data import DayTape
    from .replay import ReplayConfig, ReplayIndex, ReplayResult
    from .strategies import StrategyParams

HAS_CPP_EXT: bool = _fast_replay is not None
BACKEND: Literal["cpp", "python"] = "cpp" if HAS_CPP_EXT else "python"

STRATEGY_CODES: dict[str, int] = {
    "B0_StaticTouch": 0,
    "B1_AvellanedaStoikov": 1,
    "B2_StaticCarteaJaimungal": 2,
    "B3_AdaptiveEWMA_CJ": 3,
    "M1_PublicHMM_CJ": 4,
    "M2_ExecFeedbackHMM_CJ": 5,
}

# Exact class-name mapping for zero-import-overhead built-in dispatch
_BUILTIN_CLASS_TO_CODE: dict[str, int] = {
    "StaticTouchStrategy": 0,
    "AvellanedaStoikovStrategy": 1,
    "StaticCarteaJaimungalStrategy": 2,
    "AdaptiveEWMACarteaJaimungalStrategy": 3,
    "BayesianHMMCarteaJaimungalStrategy": 4,  # 5 when use_private_feedback=True
}


def _require_ext() -> object:
    if not HAS_CPP_EXT or _fast_replay is None:
        raise RuntimeError(
            "C++20 replay extension 'trade_learning.market._fast_replay' is not "
            "built or unavailable; install with a C++20 compiler or use backend='python'."
        )
    return _fast_replay


def _pack_tape(tape: DayTape) -> tuple[object, ...]:
    if tape.has_l2:
        l2_bp = np.ascontiguousarray(tape.l2_bid_px, dtype=np.float64)
        l2_bq = np.ascontiguousarray(tape.l2_bid_qty, dtype=np.float64)
        l2_ap = np.ascontiguousarray(tape.l2_ask_px, dtype=np.float64)
        l2_aq = np.ascontiguousarray(tape.l2_ask_qty, dtype=np.float64)
    else:
        l2_bp = l2_bq = l2_ap = l2_aq = None
    return (
        np.ascontiguousarray(tape.quote_ts_ms, dtype=np.int64),
        np.ascontiguousarray(tape.bid_px, dtype=np.float64),
        np.ascontiguousarray(tape.bid_qty, dtype=np.float64),
        np.ascontiguousarray(tape.ask_px, dtype=np.float64),
        np.ascontiguousarray(tape.ask_qty, dtype=np.float64),
        np.ascontiguousarray(tape.trade_ts_ms, dtype=np.int64),
        np.ascontiguousarray(tape.trade_px, dtype=np.float64),
        np.ascontiguousarray(tape.trade_qty, dtype=np.float64),
        np.ascontiguousarray(tape.trade_side, dtype=np.int8),
        float(tape.tick_size),
        l2_bp,
        l2_bq,
        l2_ap,
        l2_aq,
    )


def _pack_index(index: ReplayIndex) -> tuple[object, ...]:
    return (
        np.ascontiguousarray(index.decision_ts, dtype=np.int64),
        np.ascontiguousarray(index.bid_px, dtype=np.float64),
        np.ascontiguousarray(index.bid_qty, dtype=np.float64),
        np.ascontiguousarray(index.ask_px, dtype=np.float64),
        np.ascontiguousarray(index.ask_qty, dtype=np.float64),
        np.ascontiguousarray(index.mid_px, dtype=np.float64),
        np.ascontiguousarray(index.l1_imbalance, dtype=np.float64),
        np.ascontiguousarray(index.microprice_skew_bps, dtype=np.float64),
        np.ascontiguousarray(index.mid_ret_bps, dtype=np.float64),
        np.ascontiguousarray(index.vol_imbalance, dtype=np.float64),
        np.ascontiguousarray(index.sweep_intensity_ticks, dtype=np.float64),
        np.ascontiguousarray(index.public_1s_impact_bps, dtype=np.float64),
        np.ascontiguousarray(index._fwd_min_sell_px, dtype=np.float64),
        np.ascontiguousarray(index._fwd_max_buy_px, dtype=np.float64),
        np.ascontiguousarray(index._fwd_tr_start, dtype=np.int64),
        np.ascontiguousarray(index._fwd_tr_end, dtype=np.int64),
    )


def _pack_config(cfg: ReplayConfig, record_fills: bool) -> tuple[object, ...]:
    horizons_arr = np.ascontiguousarray(cfg.markout_horizons_ms, dtype=np.int64)
    return (
        int(cfg.decision_interval_ms),
        int(cfg.latency_ms),
        cfg.fill_model == "conservative",
        float(cfg.maker_fee_bps),
        float(cfg.taker_fee_bps),
        float(cfg.order_notional_usd),
        int(cfg.max_inventory_clips),
        horizons_arr,
        int(cfg.primary_markout_ms),
        int(cfg.feedback_markout_ms),
        bool(cfg.gtx_post_only),
        float(cfg.queue_cancel_fraction),
        bool(cfg.record_trace),
        bool(record_fills),
    )


def _pack_calibration_and_params(
    code: int,
    calibration: MarketCalibration | None,
    params: StrategyParams | None,
) -> tuple[object, object, object, object]:
    if code == 0:
        return None, None, None, None
    if calibration is None:
        raise ValueError(f"calibration is required for strategy code {code}")
    if params is None:
        from .strategies import StrategyParams as _StrategyParams

        params = _StrategyParams()

    cal_scalars = (
        float(calibration.sigma_bps_per_sqrt_s),
        float(calibration.kappa_per_bps),
        float(calibration.static_adverse_selection_bps),
        float(calibration.alpha_cap_bps),
    )
    cal_alpha = (
        np.ascontiguousarray(calibration.alpha_x_mean, dtype=np.float64),
        np.ascontiguousarray(calibration.alpha_x_std, dtype=np.float64),
        np.ascontiguousarray(calibration.alpha_beta, dtype=np.float64),
    )
    params_tuple = (
        float(params.gamma),
        float(params.tau_eff_s),
        float(params.alpha_weight),
        float(params.as_weight),
        float(params.min_half_spread_bps),
        float(params.max_half_spread_bps),
        float(params.toxic_gamma_mult),
        float(params.toxic_pull_threshold),
        float(params.toxic_hard_threshold),
        float(params.l1_side_filter),
        float(params.private_toxicity_boost),
        float(params.private_pickoff_boost),
        int(params.probe_gap_steps),
        float(params.emergency_taker_frac),
    )
    hmm_tuple: object = None
    if code >= 4:
        h = calibration.hmm
        hmm_tuple = (
            np.ascontiguousarray(h.obs_mean, dtype=np.float64),
            np.ascontiguousarray(h.obs_std, dtype=np.float64),
            np.ascontiguousarray(h.pi, dtype=np.float64),
            np.ascontiguousarray(h.trans, dtype=np.float64).ravel(),
            np.ascontiguousarray(h.emit_mean, dtype=np.float64).ravel(),
            np.ascontiguousarray(h.emit_var, dtype=np.float64).ravel(),
            np.ascontiguousarray(h.regime_sigma_bps, dtype=np.float64),
            np.ascontiguousarray(h.regime_A_per_s, dtype=np.float64),
            np.ascontiguousarray(h.regime_kappa_per_bps, dtype=np.float64),
            np.ascontiguousarray(h.regime_adverse_selection_bps, dtype=np.float64),
            np.ascontiguousarray(h.regime_private_mk1s_mean_bps, dtype=np.float64),
            np.ascontiguousarray(h.regime_private_mk1s_std_bps, dtype=np.float64),
            float(h.public_obs_weight),
            float(h.private_fill_weight),
            float(h.private_markout_weight),
        )
    return cal_scalars, cal_alpha, hmm_tuple, params_tuple


def _raw_dict_to_result(
    raw: dict[str, object],
    index: ReplayIndex,
    strategy_name: str,
    cfg: ReplayConfig,
    trace_inv: np.ndarray | None,
    trace_mtm: np.ndarray | None,
) -> ReplayResult:
    from .replay import ReplayResult

    trace_dict = None
    if trace_inv is not None and trace_mtm is not None:
        trace_dict = {
            "ts_ms": index.decision_ts.copy(),
            "inventory_clips": trace_inv,
            "mtm_pnl_usd": trace_mtm,
        }

    return ReplayResult(
        symbol=index.tape.symbol,
        date=index.tape.date,
        strategy=strategy_name,
        config=cfg,
        n_steps=int(raw["n_steps"]),
        clip_qty=float(raw["clip_qty"]),
        capital_usd=float(raw["capital_usd"]),
        traded_notional_usd=float(raw["traded_notional_usd"]),
        net_pnl_usd=float(raw["net_pnl_usd"]),
        reconciled_pnl_usd=float(raw["reconciled_pnl_usd"]),
        reconciliation_error_usd=float(raw["reconciliation_error_usd"]),
        spread_capture_usd=float(raw["spread_capture_usd"]),
        markout_pnl_usd=float(raw["markout_pnl_usd"]),
        residual_inventory_pnl_usd=float(raw["residual_inventory_pnl_usd"]),
        fees_usd=float(raw["fees_usd"]),
        liquidation_cost_usd=float(raw["liquidation_cost_usd"]),
        net_pnl_bps_day=float(raw["net_pnl_bps_day"]),
        net_pnl_bps_notional=float(raw["net_pnl_bps_notional"]),
        spread_capture_bps_notional=float(raw["spread_capture_bps_notional"]),
        markout_bps_notional=float(raw["markout_bps_notional"]),
        residual_inventory_bps_notional=float(raw["residual_inventory_bps_notional"]),
        fees_bps_notional=float(raw["fees_bps_notional"]),
        liquidation_bps_notional=float(raw["liquidation_bps_notional"]),
        reconciliation_error_bps_day=float(raw["reconciliation_error_bps_day"]),
        maker_fills=int(raw["maker_fills"]),
        maker_clips=float(raw["maker_clips"]),
        taker_fills=int(raw["taker_fills"]),
        latency_pickoff_fills=int(raw["latency_pickoff_fills"]),
        submitted_sides=int(raw["submitted_sides"]),
        fill_rate=float(raw["fill_rate"]),
        gtx_rejects=int(raw["gtx_rejects"]),
        terminal_inventory_clips=float(raw["terminal_inventory_clips"]),
        mean_abs_inventory_clips=float(raw["mean_abs_inventory_clips"]),
        max_abs_inventory_clips=float(raw["max_abs_inventory_clips"]),
        avg_holding_time_s=float(raw["avg_holding_time_s"]),
        markout_curve_bps=raw["markout_curve_bps"],
        markout_by_depth_bps=raw["markout_by_depth_bps"],
        fills=raw["fills"],
        trace=trace_dict,
    )


def _sync_strategy_state(
    strategy: object,
    final_state: dict[str, object] | None,
    beliefs_arr: np.ndarray | None,
) -> None:
    if final_state is None:
        return
    if final_state.get("is_hmm"):
        flt = getattr(strategy, "filter", None)
        if flt is not None:
            b0, b1, b2 = final_state["belief"]
            lb0, lb1, lb2 = final_state["log_belief"]
            flt._b0 = float(b0)
            flt._b1 = float(b1)
            flt._b2 = float(b2)
            flt.belief[0] = flt._b0
            flt.belief[1] = flt._b1
            flt.belief[2] = flt._b2
            flt.log_belief[0] = float(lb0)
            flt.log_belief[1] = float(lb1)
            flt.log_belief[2] = float(lb2)
            flt._initialized = bool(final_state["initialized"])
            flt.ewma_var_10s = float(final_state["ewma_var"])
            flt.ewma_ofi_5s = float(final_state["ewma_ofi"])
            flt.ewma_ret_3s = float(final_state["ewma_ret"])
            flt.ewma_sweep_5s = float(final_state["ewma_sweep"])
            flt.ewma_impact_5s = float(final_state["ewma_impact"])
            flt.private_markout_ewma = float(final_state["private_markout_ewma"])
            flt.private_pickoff_ewma = float(final_state["private_pickoff_ewma"])
            flt.steps_since_quote = int(final_state["steps_since_quote"])
        if beliefs_arr is not None and hasattr(strategy, "belief_history"):
            strategy.belief_history = list(beliefs_arr)
    else:
        if hasattr(strategy, "_ewma_ofi"):
            strategy._ewma_ofi = float(final_state["ewma_ofi"])
        if hasattr(strategy, "_ewma_ret"):
            strategy._ewma_ret = float(final_state["ewma_ret"])
        if hasattr(strategy, "_ewma_var"):
            strategy._ewma_var = float(final_state["ewma_var"])
        if hasattr(strategy, "_init"):
            strategy._init = bool(final_state["initialized"])


def build_replay_index_cpp(
    tape: DayTape, decision_interval_ms: int = 1_000
) -> ReplayIndex:
    """Build a strictly causal ``ReplayIndex`` in a single C++20 pass."""
    ext = _require_ext()
    from .replay import ReplayIndex

    t_start = int(tape.quote_ts_ms[0])
    t_end = int(tape.quote_ts_ms[-1])
    if t_end <= t_start + decision_interval_ms:
        raise ValueError("DayTape duration must exceed decision_interval_ms")

    n_steps = (t_end - t_start + decision_interval_ms - 1) // decision_interval_ms

    out_decision_ts = np.empty(n_steps, dtype=np.int64)
    out_q_idx = np.empty(n_steps, dtype=np.int64)
    out_tr_start = np.empty(n_steps, dtype=np.int64)
    out_tr_end = np.empty(n_steps, dtype=np.int64)
    out_bp = np.empty(n_steps, dtype=np.float64)
    out_bq = np.empty(n_steps, dtype=np.float64)
    out_ap = np.empty(n_steps, dtype=np.float64)
    out_aq = np.empty(n_steps, dtype=np.float64)
    out_mid = np.empty(n_steps, dtype=np.float64)
    out_spread_px = np.empty(n_steps, dtype=np.float64)
    out_spread_bps = np.empty(n_steps, dtype=np.float64)
    out_l1 = np.empty(n_steps, dtype=np.float64)
    out_micro = np.empty(n_steps, dtype=np.float64)
    out_ret = np.empty(n_steps, dtype=np.float64)
    out_bv = np.empty(n_steps, dtype=np.float64)
    out_sv = np.empty(n_steps, dtype=np.float64)
    out_tc = np.empty(n_steps, dtype=np.int32)
    out_vi = np.empty(n_steps, dtype=np.float64)
    out_sw = np.empty(n_steps, dtype=np.float64)
    out_imp = np.empty(n_steps, dtype=np.float64)
    out_fms = np.empty(n_steps, dtype=np.float64)
    out_fmb = np.empty(n_steps, dtype=np.float64)
    out_fts = np.empty(n_steps, dtype=np.int64)
    out_fte = np.empty(n_steps, dtype=np.int64)

    in_tuple = (
        np.ascontiguousarray(tape.quote_ts_ms, dtype=np.int64),
        np.ascontiguousarray(tape.bid_px, dtype=np.float64),
        np.ascontiguousarray(tape.bid_qty, dtype=np.float64),
        np.ascontiguousarray(tape.ask_px, dtype=np.float64),
        np.ascontiguousarray(tape.ask_qty, dtype=np.float64),
        np.ascontiguousarray(tape.trade_ts_ms, dtype=np.int64),
        np.ascontiguousarray(tape.trade_px, dtype=np.float64),
        np.ascontiguousarray(tape.trade_qty, dtype=np.float64),
        np.ascontiguousarray(tape.trade_side, dtype=np.int8),
        float(tape.tick_size),
        int(decision_interval_ms),
    )
    out_tuple = (
        out_decision_ts,
        out_q_idx,
        out_tr_start,
        out_tr_end,
        out_bp,
        out_bq,
        out_ap,
        out_aq,
        out_mid,
        out_spread_px,
        out_spread_bps,
        out_l1,
        out_micro,
        out_ret,
        out_bv,
        out_sv,
        out_tc,
        out_vi,
        out_sw,
        out_imp,
        out_fms,
        out_fmb,
        out_fts,
        out_fte,
    )
    ext.build_replay_index_raw(in_tuple, out_tuple)

    return ReplayIndex(
        tape=tape,
        decision_interval_ms=decision_interval_ms,
        decision_ts=out_decision_ts,
        q_idx=out_q_idx,
        tr_start=out_tr_start,
        tr_end=out_tr_end,
        bid_px=out_bp,
        bid_qty=out_bq,
        ask_px=out_ap,
        ask_qty=out_aq,
        mid_px=out_mid,
        spread_px=out_spread_px,
        spread_bps=out_spread_bps,
        l1_imbalance=out_l1,
        microprice_skew_bps=out_micro,
        mid_ret_bps=out_ret,
        buy_vol=out_bv,
        sell_vol=out_sv,
        trade_count=out_tc,
        vol_imbalance=out_vi,
        sweep_intensity_ticks=out_sw,
        public_1s_impact_bps=out_imp,
        _fwd_min_sell_px=out_fms,
        _fwd_max_buy_px=out_fmb,
        _fwd_tr_start=out_fts,
        _fwd_tr_end=out_fte,
    )


def replay_strategy_cpp(
    index: ReplayIndex,
    strategy_name: str,
    *,
    calibration: MarketCalibration | None = None,
    params: StrategyParams | None = None,
    config: ReplayConfig | None = None,
    dt_s: float | None = None,
    offset_bps: float = 0.0,
    extra_alpha_bps: np.ndarray | None = None,
    extra_alpha_weight: float = 1.0,
    dir_signal: np.ndarray | None = None,
    asym_toxic_skew: float = 0.0,
    one_sided_toxic_pull: bool = False,
    record_beliefs: bool = False,
    record_fills: bool = True,
    result_strategy_name: str | None = None,
    beliefs_out: list[np.ndarray] | None = None,
    _strategy_obj: object | None = None,
) -> ReplayResult:
    """Run an entire built-in strategy (``B0..M2``) + optional alpha/skew hooks in C++20.

    Parameters
    ----------
    index:
        Precomputed ``ReplayIndex`` for a single day.
    strategy_name:
        Built-in strategy code in ``STRATEGY_CODES`` (``B0_StaticTouch``,
        ``B1_AvellanedaStoikov``, ``B2_StaticCarteaJaimungal``,
        ``B3_AdaptiveEWMA_CJ``, ``M1_PublicHMM_CJ``, ``M2_ExecFeedbackHMM_CJ``).
    extra_alpha_bps:
        Optional causal 1D float64 array (length ``n_steps``) of additional
        short-horizon drift alpha (e.g. BTC lead-lag / multi-horizon OFI /
        Hawkes intensity) added as ``extra_alpha_weight * extra_alpha_bps[k]``
        to the reservation price shift.
    dir_signal:
        Optional causal 1D float64 array (length ``n_steps``) overriding
        ``pred_dir`` in ``[-1, 1]`` for HMM directional skew and pull-back.
    asym_toxic_skew:
        Optional non-negative asymmetric toxic spread widening/tightening gain
        (0.0 disables, preserving exact symmetric M1/M2 spreads).
    one_sided_toxic_pull:
        When ``True``, keeps the safe (non-exposed) side open above
        ``toxic_hard_threshold`` whenever ``|pred_dir| > l1_side_filter``.
    """
    ext = _require_ext()
    from .replay import FillRecord, ReplayConfig

    if strategy_name not in STRATEGY_CODES:
        raise ValueError(
            f"Unsupported strategy_name {strategy_name!r}; expected one of "
            f"{sorted(STRATEGY_CODES)}"
        )
    code = STRATEGY_CODES[strategy_name]
    cfg = config or ReplayConfig()
    n_steps = len(index.decision_ts)
    if n_steps < 2:
        raise ValueError("ReplayIndex must contain at least 2 decision steps")

    step_dt_s = float(
        dt_s if dt_s is not None else (cfg.decision_interval_ms / 1_000.0)
    )
    cal_scalars, cal_alpha, hmm_tuple, params_tuple = _pack_calibration_and_params(
        code, calibration, params
    )

    ea_arr = (
        np.ascontiguousarray(extra_alpha_bps, dtype=np.float64)
        if extra_alpha_bps is not None
        else None
    )
    dir_arr = (
        np.ascontiguousarray(dir_signal, dtype=np.float64)
        if dir_signal is not None
        else None
    )

    trace_inv = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None
    trace_mtm = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None
    beliefs_arr = (
        np.empty((n_steps, 3), dtype=np.float64)
        if (record_beliefs and code >= 4)
        else None
    )

    raw = ext.replay_strategy_raw(
        _pack_tape(index.tape),
        _pack_index(index),
        _pack_config(cfg, record_fills),
        (code, step_dt_s, float(offset_bps), cal_scalars, cal_alpha, hmm_tuple, params_tuple),
        (
            ea_arr,
            float(extra_alpha_weight),
            dir_arr,
            float(asym_toxic_skew),
            bool(one_sided_toxic_pull),
        ),
        (trace_inv, trace_mtm, beliefs_arr, FillRecord if record_fills else None),
    )

    if beliefs_out is not None and beliefs_arr is not None:
        beliefs_out.clear()
        beliefs_out.extend(list(beliefs_arr))
    if _strategy_obj is not None:
        _sync_strategy_state(_strategy_obj, raw.get("final_state"), beliefs_arr)

    return _raw_dict_to_result(
        raw,
        index,
        result_strategy_name or strategy_name,
        cfg,
        trace_inv,
        trace_mtm,
    )


def replay_precomputed_quotes_cpp(
    index: ReplayIndex,
    bid_px: np.ndarray,
    ask_px: np.ndarray,
    quote_bid: np.ndarray | None = None,
    quote_ask: np.ndarray | None = None,
    cancel_flag: np.ndarray | None = None,
    *,
    taker_clips: np.ndarray | None = None,
    config: ReplayConfig | None = None,
    strategy_name: str = "PrecomputedQuotes",
    record_fills: bool = True,
) -> ReplayResult:
    """Run C++20 LOB fill / latency / queue / waterfall replay on precomputed quotes."""
    ext = _require_ext()
    from .replay import FillRecord, ReplayConfig

    cfg = config or ReplayConfig()
    n_steps = len(index.decision_ts)
    if n_steps < 2:
        raise ValueError("ReplayIndex must contain at least 2 decision steps")

    bpx_arr = np.ascontiguousarray(bid_px, dtype=np.float64)
    apx_arr = np.ascontiguousarray(ask_px, dtype=np.float64)
    qb_arr = (
        np.ascontiguousarray(quote_bid, dtype=np.int8)
        if quote_bid is not None
        else None
    )
    qa_arr = (
        np.ascontiguousarray(quote_ask, dtype=np.int8)
        if quote_ask is not None
        else None
    )
    can_arr = (
        np.ascontiguousarray(cancel_flag, dtype=np.int8)
        if cancel_flag is not None
        else None
    )
    tk_arr = (
        np.ascontiguousarray(taker_clips, dtype=np.int32)
        if taker_clips is not None
        else None
    )

    trace_inv = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None
    trace_mtm = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None

    raw = ext.replay_precomputed_quotes_raw(
        _pack_tape(index.tape),
        _pack_index(index),
        _pack_config(cfg, record_fills),
        (bpx_arr, apx_arr, qb_arr, qa_arr, can_arr, tk_arr),
        (trace_inv, trace_mtm, FillRecord if record_fills else None),
    )
    return _raw_dict_to_result(raw, index, strategy_name, cfg, trace_inv, trace_mtm)


def replay_reservation_schedule_cpp(
    index: ReplayIndex,
    base_res_shift_bps: np.ndarray,
    inv_skew_bps_per_clip: np.ndarray,
    half_spread_bid_bps: np.ndarray,
    half_spread_ask_bps: np.ndarray,
    allow_bid_mode: np.ndarray | None = None,
    allow_ask_mode: np.ndarray | None = None,
    *,
    emergency_taker_frac: float = 1.1,
    config: ReplayConfig | None = None,
    strategy_name: str = "ReservationSchedule",
    record_fills: bool = True,
) -> ReplayResult:
    """Run C++20 LOB replay on a dynamic reservation-price & half-spread schedule.

    At step ``k`` with dynamic inventory ``q``:
      * ``res_shift = base_res_shift_bps[k] - q * inv_skew_bps_per_clip[k]``
      * ``allow_bid_mode[k]``: ``0`` = disabled, ``1`` = enabled, ``2`` = only if ``q < 0``
      * ``allow_ask_mode[k]``: ``0`` = disabled, ``1`` = enabled, ``2`` = only if ``q > 0``
    """
    ext = _require_ext()
    from .replay import FillRecord, ReplayConfig

    cfg = config or ReplayConfig()
    n_steps = len(index.decision_ts)
    if n_steps < 2:
        raise ValueError("ReplayIndex must contain at least 2 decision steps")

    base_res_arr = np.ascontiguousarray(base_res_shift_bps, dtype=np.float64)
    inv_skew_arr = np.ascontiguousarray(inv_skew_bps_per_clip, dtype=np.float64)
    hs_bid_arr = np.ascontiguousarray(half_spread_bid_bps, dtype=np.float64)
    hs_ask_arr = np.ascontiguousarray(half_spread_ask_bps, dtype=np.float64)
    ab_arr = (
        np.ascontiguousarray(allow_bid_mode, dtype=np.int8)
        if allow_bid_mode is not None
        else None
    )
    aa_arr = (
        np.ascontiguousarray(allow_ask_mode, dtype=np.int8)
        if allow_ask_mode is not None
        else None
    )

    trace_inv = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None
    trace_mtm = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None

    raw = ext.replay_reservation_schedule_raw(
        _pack_tape(index.tape),
        _pack_index(index),
        _pack_config(cfg, record_fills),
        (
            base_res_arr,
            inv_skew_arr,
            hs_bid_arr,
            hs_ask_arr,
            ab_arr,
            aa_arr,
            float(emergency_taker_frac),
        ),
        (trace_inv, trace_mtm, FillRecord if record_fills else None),
    )
    return _raw_dict_to_result(raw, index, strategy_name, cfg, trace_inv, trace_mtm)


def can_accelerate_strategy(strategy: object) -> bool:
    """Return True if ``strategy`` is an exact built-in ``B0..M2`` strategy."""
    cls = type(strategy)
    if cls.__module__ != "trade_learning.market.strategies":
        return False
    return cls.__name__ in _BUILTIN_CLASS_TO_CODE


def run_strategy_object_cpp(
    index: ReplayIndex,
    strategy: object,
    config: ReplayConfig | None = None,
    *,
    record_fills: bool = True,
) -> ReplayResult:
    """Dispatch a built-in ``B0..M2`` strategy instance directly to C++20."""
    if not can_accelerate_strategy(strategy):
        raise TypeError(
            f"Strategy {type(strategy).__name__!r} is not a built-in C++20 "
            "strategy; use backend='python', replay_precomputed_quotes_cpp, or "
            "replay_reservation_schedule_cpp."
        )
    cls_name = type(strategy).__name__
    strategy.reset(index.tape.symbol, index.tape.tick_size)

    if cls_name == "StaticTouchStrategy":
        return replay_strategy_cpp(
            index,
            "B0_StaticTouch",
            config=config,
            offset_bps=float(strategy.offset_bps),
            record_fills=record_fills,
            result_strategy_name=strategy.name,
            _strategy_obj=strategy,
        )
    if cls_name == "AvellanedaStoikovStrategy":
        return replay_strategy_cpp(
            index,
            "B1_AvellanedaStoikov",
            calibration=strategy.cal,
            params=strategy.params,
            config=config,
            record_fills=record_fills,
            result_strategy_name=strategy.name,
            _strategy_obj=strategy,
        )
    if cls_name == "StaticCarteaJaimungalStrategy":
        return replay_strategy_cpp(
            index,
            "B2_StaticCarteaJaimungal",
            calibration=strategy.cal,
            params=strategy.params,
            config=config,
            dt_s=float(strategy.dt_s),
            record_fills=record_fills,
            result_strategy_name=strategy.name,
            _strategy_obj=strategy,
        )
    if cls_name == "AdaptiveEWMACarteaJaimungalStrategy":
        return replay_strategy_cpp(
            index,
            "B3_AdaptiveEWMA_CJ",
            calibration=strategy.cal,
            params=strategy.params,
            config=config,
            dt_s=float(strategy.dt_s),
            record_fills=record_fills,
            result_strategy_name=strategy.name,
            _strategy_obj=strategy,
        )

    # BayesianHMMCarteaJaimungalStrategy (M1 or M2)
    sname = (
        "M2_ExecFeedbackHMM_CJ"
        if bool(strategy.use_private_feedback)
        else "M1_PublicHMM_CJ"
    )
    return replay_strategy_cpp(
        index,
        sname,
        calibration=strategy.cal,
        params=strategy.params,
        config=config,
        dt_s=float(strategy.dt_s),
        record_beliefs=bool(strategy.record_beliefs),
        record_fills=record_fills,
        result_strategy_name=strategy.name,
        _strategy_obj=strategy,
    )


__all__ = [
    "BACKEND",
    "HAS_CPP_EXT",
    "STRATEGY_CODES",
    "build_replay_index_cpp",
    "can_accelerate_strategy",
    "replay_precomputed_quotes_cpp",
    "replay_reservation_schedule_cpp",
    "replay_strategy_cpp",
    "run_strategy_object_cpp",
]
