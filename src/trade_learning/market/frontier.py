"""Multi-regime 40-day walk-forward study and exact breakeven frontier analyzer.

Implements:
  1. Contiguous 40-day multi-asset chronological split
     (``2023-08-08..2023-09-16`` x ``BTCUSDT/ETHUSDT/SOLUSDT`` = 120 asset-days):
       * Train (6d): ``2023-08-08..2023-08-13`` (strictly in-sample HMM + alpha fit)
       * Val   (2d): ``2023-08-14..2023-08-15`` (freeze shared ``gamma`` & M3/M4
         asymmetric-skew parameters strictly before touching OOS)
       * OOS  (32d): ``2023-08-16..2023-09-16`` (96 OOS asset-days spanning crash,
         squeeze/trend, and calm range-bound regimes)
  2. Strictly exogenous market-regime stratification (Crash vs Trend/Squeeze vs
     Calm) computed solely from BTC price paths, with Newey-West HAC Sharpe,
     Sortino, max drawdown, daily win-rate, and paired contrasts.
  3. Standalone OOS predictive Information Coefficient (IC) evaluation for
     legacy L1/OFI, own multi-horizon OFI+Hawkes, pure cross-asset BTC lead-lag,
     and combined alpha across 1s, 5s, and 15s forward horizons.
  4. Exact breakeven frontier across
     ``latency_ms in {0, 5, 10, 20, 50, 100}`` x
     ``maker_fee_bps in {-1.0, -0.5, 0.0, +1.0}`` x
     ``fill_model in {conservative, optimistic}`` x
     ``strategy in {B3, M1, M3, M4, M5}``, plus component attribution bridge and
     publication figures ``fig5_multi_regime_alpha.png`` and
     ``fig6_breakeven_frontier.png``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .alpha import (
    IC_EVAL_HORIZONS_MS,
    AlphaICReport,
    DayAlphaSignals,
    MicrostructureAlphaModel,
    alpha_model_to_dict,
    compute_day_forward_returns_bps,
    fit_microstructure_alpha_model,
)
from .backtest import (
    _breakeven_maker_fee_from_rows,
    _calibration_to_dict,
    _compact_rows_to_results,
    _private_likelihoods_to_dict,
)
from .calibration import (
    MarketCalibration,
    OnlineToxicityFilter,
    calibrate_on_training_days,
)
from .data import DayTape, load_binance_um_day
from .fill_edge import (
    M5_NAME,
    MIN_EDGE_GRID_BPS,
    FillEdgeModel,
    build_fill_edge_design,
    build_m5_reservation_schedule,
    fill_edge_model_to_dict,
    fit_fill_edge_model,
)
from .metrics import (
    PairedContrast,
    StrategySummary,
    compute_max_drawdown_bps,
    compute_sortino,
    newey_west_mean_var,
    newey_west_sharpe_se,
    paired_strategy_contrast,
    summarize_strategy_results,
    turnover_edge_split,
)
from .native import HAS_CPP_EXT
from .private_feedback import fit_private_likelihood
from .replay import (
    FillModel,
    MarketMakingStrategy,
    MarketSnapshot,
    PrivateExecutionFeedback,
    ReplayConfig,
    ReplayIndex,
    ReplayResult,
    build_replay_index,
    run_replay,
)
from .schedule import ReservationSchedule, run_reservation_schedule
from .strategies import (
    AlphaStrategyParams,
    StrategyParams,
    _glft_half_spread_bps,
    build_extended_strategy_ladder,
)

EXTENDED_STRATEGY_ORDER: tuple[str, ...] = (
    "B0_StaticTouch",
    "B1_AvellanedaStoikov",
    "B2_StaticCarteaJaimungal",
    "B3_AdaptiveEWMA_CJ",
    "M1_PublicHMM_CJ",
    "M2_ExecFeedbackHMM_CJ",
    "M3_LeadLagHMM_CJ",
    "M4_AsymSkewLeadLagHMM_CJ",
    M5_NAME,
)
FRONTIER_STRATEGIES: tuple[str, ...] = (
    "B3_AdaptiveEWMA_CJ",
    "M1_PublicHMM_CJ",
    "M3_LeadLagHMM_CJ",
    "M4_AsymSkewLeadLagHMM_CJ",
    M5_NAME,
)
FRONTIER_LATENCIES_MS: tuple[int, ...] = (0, 5, 10, 20, 50, 100)
FRONTIER_MAKER_FEES_BPS: tuple[float, ...] = (-1.0, -0.5, 0.0, 1.0)
FRONTIER_FILL_MODELS: tuple[FillModel, ...] = ("conservative", "optimistic")
REGIME_ORDER: tuple[str, ...] = ("crash", "trend_squeeze", "calm")


def build_m3_m4_reservation_schedules(
    index: ReplayIndex,
    calibration: MarketCalibration,
    signals: DayAlphaSignals,
    *,
    params: StrategyParams | None = None,
    alpha_params: AlphaStrategyParams | None = None,
    dt_s: float | None = None,
) -> tuple[ReservationSchedule, ReservationSchedule]:
    """Compute exact public-signal reservation schedules for M3 and M4 in one O(N) pass.

    Matches ``LeadLagHMMCarteaJaimungalStrategy`` (M3) and
    ``AsymSkewLeadLagHMMStrategy`` (M4) operation-for-operation so
    ``replay_reservation_schedule_cpp`` achieves bit-level parity with Python
    at C++20 speed across all latencies and fill models.
    """
    p = params or StrategyParams()
    ap = alpha_params or AlphaStrategyParams()
    step_dt = float(dt_s) if dt_s is not None else index.decision_interval_ms / 1_000.0
    n_steps = len(index.decision_ts)
    if len(signals.decision_ts) != n_steps or not np.array_equal(
        signals.decision_ts, index.decision_ts
    ):
        raise ValueError("DayAlphaSignals decision_ts must match ReplayIndex exactly")

    flt = OnlineToxicityFilter(
        calibration.hmm, dt_s=step_dt, use_private_feedback=False
    )
    empty_fb = PrivateExecutionFeedback(
        submitted_bid=False,
        submitted_ask=False,
        bid_depth_bps=0.0,
        ask_depth_bps=0.0,
        filled_bid=False,
        filled_ask=False,
        bid_pickoff=False,
        ask_pickoff=False,
        matured_markouts=(),
    )

    m3_base_res = np.empty(n_steps, dtype=np.float64)
    m3_inv_skew = np.empty(n_steps, dtype=np.float64)
    m3_hs = np.empty(n_steps, dtype=np.float64)
    m3_ab = np.empty(n_steps, dtype=np.int8)
    m3_aa = np.empty(n_steps, dtype=np.int8)

    m4_base_res = np.empty(n_steps, dtype=np.float64)
    m4_inv_skew = np.empty(n_steps, dtype=np.float64)
    m4_hs_bid = np.empty(n_steps, dtype=np.float64)
    m4_hs_ask = np.empty(n_steps, dtype=np.float64)
    m4_ab = np.empty(n_steps, dtype=np.int8)
    m4_aa = np.empty(n_steps, dtype=np.int8)

    sig_g = calibration.sigma_bps_per_sqrt_s
    inv_sig_g = 1.0 / max(sig_g, 1e-3)
    cal_kappa = calibration.kappa_per_bps
    cal_as = calibration.static_adverse_selection_bps
    tick = index.tape.tick_size

    dec_ts_l = index.decision_ts.tolist()
    bp_l = index.bid_px.tolist()
    bq_l = index.bid_qty.tolist()
    ap_l = index.ask_px.tolist()
    aq_l = index.ask_qty.tolist()
    mid_l = index.mid_px.tolist()
    spr_px_l = index.spread_px.tolist()
    spr_bps_l = index.spread_bps.tolist()
    l1_l = index.l1_imbalance.tolist()
    micro_l = index.microprice_skew_bps.tolist()
    ret_l = index.mid_ret_bps.tolist()
    bv_l = index.buy_vol.tolist()
    sv_l = index.sell_vol.tolist()
    tc_l = index.trade_count.tolist()
    vi_l = index.vol_imbalance.tolist()
    sw_l = index.sweep_intensity_ticks.tolist()
    imp_l = index.public_1s_impact_bps.tolist()

    alpha_bps_l = signals.alpha_bps.tolist()
    alpha_z_l = signals.alpha_z.tolist()
    dir_l = signals.directional_sweep_score.tolist()
    hbz_l = signals.hawkes_burst_z.tolist()
    bbz_l = signals.btc_burst_z.tolist()

    for k in range(n_steps):
        snap = MarketSnapshot(
            step=k,
            ts_ms=dec_ts_l[k],
            bid_px=bp_l[k],
            bid_qty=bq_l[k],
            ask_px=ap_l[k],
            ask_qty=aq_l[k],
            mid_px=mid_l[k],
            spread_px=spr_px_l[k],
            spread_bps=spr_bps_l[k],
            tick_size=tick,
            l1_imbalance=l1_l[k],
            microprice_skew_bps=micro_l[k],
            mid_ret_bps=ret_l[k],
            buy_vol=bv_l[k],
            sell_vol=sv_l[k],
            trade_count=tc_l[k],
            vol_imbalance=vi_l[k],
            sweep_intensity_ticks=sw_l[k],
            public_1s_impact_bps=imp_l[k],
            inventory_clips=0,
            max_inventory_clips=10,
            clip_qty=1.0,
            time_remaining_frac=0.0,
        )
        flt.update(snap, empty_fb)

        p_toxic = flt.toxic_prob
        sigma_hmm = flt.expected_sigma_bps
        sigma_loc = min(max(flt.sigma_10s_bps, 0.25 * sig_g), 4.0 * sig_g)
        sigma_t = max(sigma_hmm, sigma_loc)
        vol_ratio = sigma_t * inv_sig_g
        kappa_t = min(max(cal_kappa / vol_ratio, 0.08), 3.0)
        as_t = max(flt.expected_adverse_selection_bps, cal_as * vol_ratio)

        gamma_t = p.gamma * (1.0 + 0.35 * p.toxic_gamma_mult * p_toxic)
        base_hs = _glft_half_spread_bps(gamma_t, sigma_t, kappa_t, p.tau_eff_s)
        hs_base = min(
            max(base_hs + p.as_weight * as_t, p.min_half_spread_bps),
            p.max_half_spread_bps,
        )

        alpha_bps = alpha_bps_l[k]
        alpha_z = alpha_z_l[k]
        dir_score = dir_l[k]
        vol_scale = min(max(vol_ratio, ap.vol_scale_min), ap.vol_scale_max)
        base_inv = gamma_t * (sigma_t * sigma_t) * p.tau_eff_s

        # ---- M3 schedule ----
        m3_base_res[k] = ap.lead_lag_alpha_weight * alpha_bps * vol_scale
        m3_inv_skew[k] = base_inv
        m3_hs[k] = hs_base
        if p_toxic >= p.toxic_hard_threshold:
            m3_ab[k] = 2
            m3_aa[k] = 2
        elif p_toxic >= p.toxic_pull_threshold:
            m3_aa[k] = 2 if dir_score > p.l1_side_filter else 1
            m3_ab[k] = 2 if dir_score < -p.l1_side_filter else 1
        else:
            m3_ab[k] = 1
            m3_aa[k] = 1

        # ---- M4 schedule ----
        burst_z = max(hbz_l[k], 0.75 * bbz_l[k])
        burst_excess = max(0.0, burst_z - ap.burst_z_threshold)
        exposed_add = (
            ap.exposed_skew_bps * abs(dir_score) + ap.burst_widen_bps * burst_excess
        )
        if dir_score >= 0.0:
            hs_a = min(hs_base + exposed_add, p.max_half_spread_bps)
            hs_b = hs_base
        else:
            hs_b = min(hs_base + exposed_add, p.max_half_spread_bps)
            hs_a = hs_base

        m4_base_res[k] = ap.asym_alpha_weight * alpha_bps * vol_scale
        m4_inv_skew[k] = base_inv + ap.inv_skew_toxic_bps * p_toxic
        m4_hs_bid[k] = hs_b
        m4_hs_ask[k] = hs_a

        if p_toxic >= p.toxic_hard_threshold:
            m4_ab[k] = 2
            m4_aa[k] = 2
        else:
            pull_ask = (
                alpha_z >= ap.dir_pull_alpha_z
                or (
                    p_toxic >= p.toxic_pull_threshold
                    and dir_score > ap.toxic_dir_side_filter
                )
                or (
                    burst_excess > ap.burst_pull_excess
                    and dir_score > ap.burst_dir_side_filter
                )
            )
            pull_bid = (
                alpha_z <= -ap.dir_pull_alpha_z
                or (
                    p_toxic >= p.toxic_pull_threshold
                    and dir_score < -ap.toxic_dir_side_filter
                )
                or (
                    burst_excess > ap.burst_pull_excess
                    and dir_score < -ap.burst_dir_side_filter
                )
            )
            m4_aa[k] = 2 if pull_ask else 1
            m4_ab[k] = 2 if pull_bid else 1

    sched_m3 = ReservationSchedule(
        strategy_name="M3_LeadLagHMM_CJ",
        base_res_shift_bps=m3_base_res,
        inv_skew_bps_per_clip=m3_inv_skew,
        half_spread_bid_bps=m3_hs,
        half_spread_ask_bps=m3_hs,
        allow_bid_mode=m3_ab,
        allow_ask_mode=m3_aa,
        emergency_taker_frac=p.emergency_taker_frac,
    )
    sched_m4 = ReservationSchedule(
        strategy_name="M4_AsymSkewLeadLagHMM_CJ",
        base_res_shift_bps=m4_base_res,
        inv_skew_bps_per_clip=m4_inv_skew,
        half_spread_bid_bps=m4_hs_bid,
        half_spread_ask_bps=m4_hs_ask,
        allow_bid_mode=m4_ab,
        allow_ask_mode=m4_aa,
        emergency_taker_frac=p.emergency_taker_frac,
    )
    return sched_m3, sched_m4


def _result_to_frontier_row(res: ReplayResult) -> dict[str, object]:
    """Serialize ReplayResult for frontier analysis, supporting ``record_fills=False``."""
    if res.fills:
        maker_not = 0.0
        maker_fees = 0.0
        for f in res.fills:
            if f.is_maker:
                maker_not += f.qty * f.price
                maker_fees += f.fee_usd
    else:
        if res.taker_fills > 0:
            raise ValueError(
                "Cannot infer maker_notional_usd with taker_fills > 0 when record_fills=False"
            )
        maker_not = res.traded_notional_usd
        maker_fees = res.fees_usd

    return {
        "symbol": res.symbol,
        "date": res.date,
        "strategy": res.strategy,
        "latency_ms": res.config.latency_ms,
        "fill_model": res.config.fill_model,
        "maker_fee_bps": res.config.maker_fee_bps,
        "taker_fee_bps": res.config.taker_fee_bps,
        "n_steps": res.n_steps,
        "capital_usd": res.capital_usd,
        "traded_notional_usd": res.traded_notional_usd,
        "maker_notional_usd": maker_not,
        "maker_fees_usd": maker_fees,
        "net_pnl_usd": res.net_pnl_usd,
        "reconciled_pnl_usd": res.reconciled_pnl_usd,
        "reconciliation_error_usd": res.reconciliation_error_usd,
        "reconciliation_error_bps_day": res.reconciliation_error_bps_day,
        "spread_capture_usd": res.spread_capture_usd,
        "markout_pnl_usd": res.markout_pnl_usd,
        "residual_inventory_pnl_usd": res.residual_inventory_pnl_usd,
        "fees_usd": res.fees_usd,
        "liquidation_cost_usd": res.liquidation_cost_usd,
        "net_pnl_bps_day": res.net_pnl_bps_day,
        "net_pnl_bps_notional": res.net_pnl_bps_notional,
        "spread_capture_bps_notional": res.spread_capture_bps_notional,
        "markout_bps_notional": res.markout_bps_notional,
        "residual_inventory_bps_notional": res.residual_inventory_bps_notional,
        "fees_bps_notional": res.fees_bps_notional,
        "liquidation_bps_notional": res.liquidation_bps_notional,
        "maker_fills": res.maker_fills,
        "maker_clips": res.maker_clips,
        "taker_fills": res.taker_fills,
        "latency_pickoff_fills": res.latency_pickoff_fills,
        "submitted_sides": res.submitted_sides,
        "fill_rate": res.fill_rate,
        "gtx_rejects": res.gtx_rejects,
        "terminal_inventory_clips": res.terminal_inventory_clips,
        "mean_abs_inventory_clips": res.mean_abs_inventory_clips,
        "max_abs_inventory_clips": res.max_abs_inventory_clips,
        "avg_holding_time_s": res.avg_holding_time_s,
        **{
            f"markout_{h}ms_bps": res.markout_curve_bps[h]
            for h in res.config.markout_horizons_ms
        },
    }


def _sanitize_json_payload(obj: object) -> object:
    """Recursively replace non-finite floats with None and compact finite floats.

    Ensures strict RFC 8259 JSON compliance (zero ``NaN``/``Infinity`` literals,
    safe for Typst / ``serde_json`` parsers) while preserving ``< 1e-10``
    reconciliation precision.
    """
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        if obj == 0.0 or abs(obj) < 1e-6:
            return obj
        return float(f"{obj:.11g}")
    if isinstance(obj, dict):
        return {k: _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_payload(v) for v in obj]
    return obj


def multi_regime_study_dates() -> dict[str, list[str]]:
    """Return contiguous 40-day Train/Val/OOS split (``2023-08-08..2023-09-16``)."""
    start = dt.date(2023, 8, 8)
    days = [(start + dt.timedelta(days=i)).isoformat() for i in range(40)]
    return {
        "train": days[:6],  # 2023-08-08 .. 2023-08-13 (6d)
        "val": days[6:8],  # 2023-08-14 .. 2023-08-15 (2d)
        "oos": days[8:],  # 2023-08-16 .. 2023-09-16 (32d)
    }


def holdout_dates() -> list[str]:
    """Return 32 days after the study, every 6th from 2023-09-17 to 2024-03-21.

    Nothing is fitted or selected on them: they check the frozen strategies on
    days no result of this repository had been computed on before.
    """
    start = dt.date(2023, 9, 17)
    return [(start + dt.timedelta(days=6 * i)).isoformat() for i in range(32)]


def _run_replay_auto(
    index: ReplayIndex,
    strategy: MarketMakingStrategy,
    cfg: ReplayConfig,
    *,
    record_fills: bool = False,
) -> ReplayResult:
    """Invoke ``run_replay`` with automatic C++20 backend dispatch."""
    return run_replay(index, strategy, cfg, backend="auto", record_fills=record_fills)


def classify_market_day_regime(
    btc_daily_ret_pct: float, btc_ann_vol_pct: float
) -> str:
    """Strictly exogenous market-only regime label from BTC price statistics.

    * ``crash``: sharp drawdown day (``btc_daily_ret_pct <= -2.0%``).
    * ``trend_squeeze``: directional rally/squeeze or high-vol breakout day
      (``|btc_daily_ret_pct| >= 1.25%`` or ``btc_ann_vol_pct >= 40%``, non-crash).
    * ``calm``: normal range-bound trading day.
    """
    if btc_daily_ret_pct <= -2.0:
        return "crash"
    if abs(btc_daily_ret_pct) >= 1.25 or btc_ann_vol_pct >= 40.0:
        return "trend_squeeze"
    return "calm"


def compute_day_regime_metadata(
    dates: list[str],
    symbols: tuple[str, ...],
    cache_dir: str | Path,
    quote_grid_ms: int = 100,
) -> dict[str, dict[str, object]]:
    """Compute exogenous daily returns, 1m annualized BTC vol, and regime labels."""
    meta: dict[str, dict[str, object]] = {}
    for d in dates:
        rets_pct: dict[str, float] = {}
        btc_ann_vol_pct = 0.0
        for sym in symbols:
            tape = load_binance_um_day(
                sym, d, cache_dir=cache_dir, quote_grid_ms=quote_grid_ms
            )
            mid = tape.mid_px
            rets_pct[sym] = float(100.0 * (mid[-1] - mid[0]) / mid[0])
            if sym == "BTCUSDT":
                ts = tape.quote_ts_ms
                grid = np.arange(ts[0], ts[-1], 60_000, dtype=np.int64)
                if len(grid) > 2:
                    pos = np.clip(
                        np.searchsorted(ts, grid, side="right") - 1, 0, len(mid) - 1
                    )
                    gm = mid[pos]
                    r1m = np.diff(np.log(gm))
                    btc_ann_vol_pct = float(np.std(r1m) * np.sqrt(1440.0 * 365.0) * 100.0)
        btc_ret = rets_pct.get("BTCUSDT", next(iter(rets_pct.values())))
        regime = classify_market_day_regime(btc_ret, btc_ann_vol_pct)
        meta[d] = {
            "date": d,
            "regime": regime,
            "btc_daily_ret_pct": btc_ret,
            "btc_ann_vol_pct": btc_ann_vol_pct,
            "asset_returns_pct": rets_pct,
        }
    return meta


@dataclass(frozen=True)
class FrontierCell:
    """One exact evaluated point on the (strategy, fill_model, latency, fee) frontier."""

    strategy: str
    fill_model: str
    latency_ms: int
    maker_fee_bps: float
    n_days: int
    mean_net_pnl_bps_day: float
    hac_se_bps_day: float
    ci95_low_bps_day: float
    ci95_high_bps_day: float
    t_stat_hac: float
    p_value_two_sided: float
    daily_win_rate: float
    total_net_pnl_bps: float
    net_pnl_bps_notional: float
    spread_capture_bps_notional: float
    markout_bps_notional: float
    residual_inventory_bps_notional: float
    fees_bps_notional: float
    liquidation_bps_notional: float
    breakeven_maker_fee_bps: float
    annualized_sharpe: float
    sharpe_hac_se: float
    annualized_sortino: float
    max_drawdown_bps: float
    total_maker_fills: int
    total_taker_fills: int
    total_pickoff_fills: int
    pickoff_share: float
    mean_abs_inventory_clips: float
    max_reconciliation_err_bps_day: float
    crosses_breakeven: bool


def evaluate_frontier_cell_from_rows(
    rows: list[dict[str, object]],
    *,
    strategy: str,
    fill_model: str,
    latency_ms: int,
    maker_fee_bps: float,
) -> FrontierCell:
    """Compute exact frontier metrics at ``maker_fee_bps`` from fixed-path rows.

    Because no strategy's quoting decision observes ``maker_fee_bps``, adjusting
    the realized maker fee on a fixed execution path is algebraically exact to
    floating-point precision while avoiding redundant replays across fee tiers.
    """
    if not rows:
        raise ValueError("evaluate_frontier_cell_from_rows requires non-empty rows")

    by_date: dict[str, list[float]] = defaultdict(list)
    tot_net = 0.0
    tot_not = 0.0
    tot_spr = 0.0
    tot_mk = 0.0
    tot_inv = 0.0
    tot_fee = 0.0
    tot_liq = 0.0
    tot_mk_not = 0.0
    tot_mk_fills = 0
    tot_tk_fills = 0
    tot_pk_fills = 0
    max_recon = 0.0
    inv_abs_list: list[float] = []

    for r in rows:
        mk_not = float(r["maker_notional_usd"])
        orig_mk_fee = float(r["maker_fees_usd"])
        orig_tot_fee = float(r["fees_usd"])
        taker_fees = orig_tot_fee - orig_mk_fee
        new_mk_fee = mk_not * maker_fee_bps * 1e-4
        new_tot_fee = taker_fees + new_mk_fee

        # Exact algebraic fee shift on identical fill path
        net_ex_mk = float(r["net_pnl_usd"]) + orig_mk_fee
        adj_net = net_ex_mk - new_mk_fee

        spr = float(r["spread_capture_usd"])
        mk = float(r["markout_pnl_usd"])
        inv = float(r["residual_inventory_pnl_usd"])
        liq = float(r["liquidation_cost_usd"])
        cap = float(r["capital_usd"])
        recon_usd = adj_net - (spr + mk + inv - new_tot_fee - liq)
        recon_bps = abs(1e4 * recon_usd / cap) if cap > 0.0 else 0.0
        if recon_bps > max_recon:
            max_recon = recon_bps

        tot_net += adj_net
        tot_not += float(r["traded_notional_usd"])
        tot_spr += spr
        tot_mk += mk
        tot_inv += inv
        tot_fee += new_tot_fee
        tot_liq += liq
        tot_mk_not += mk_not
        tot_mk_fills += int(r["maker_fills"])
        tot_tk_fills += int(r["taker_fills"])
        tot_pk_fills += int(r["latency_pickoff_fills"])
        inv_abs_list.append(float(r["mean_abs_inventory_clips"]))

        adj_bps_day = 1e4 * adj_net / cap
        by_date[str(r["date"])].append(adj_bps_day)

    dates = sorted(by_date)
    daily_bps = np.array([np.mean(by_date[d]) for d in dates], dtype=np.float64)
    n_days = len(daily_bps)
    mean_day = float(np.mean(daily_bps))
    se_day = float(np.sqrt(newey_west_mean_var(daily_bps))) if n_days > 1 else 0.0
    df = max(n_days - 1, 1)
    crit = float(student_t.ppf(0.975, df=df)) if n_days > 1 else 0.0
    t_stat = mean_day / se_day if se_day > 1e-12 else 0.0
    pval = float(2.0 * student_t.sf(abs(t_stat), df=df)) if n_days > 1 else 1.0

    sharpe, sharpe_se = newey_west_sharpe_se(daily_bps)
    sortino = compute_sortino(daily_bps)
    max_dd = compute_max_drawdown_bps(daily_bps)
    not_scale = 1e4 / tot_not if tot_not > 0.0 else 0.0

    # Breakeven maker fee (bps) = fee tier where total net USD PnL equals zero
    tot_pnl_ex_mk = tot_net + (tot_mk_not * maker_fee_bps * 1e-4)
    be_fee = 1e4 * tot_pnl_ex_mk / tot_mk_not if tot_mk_not > 0.0 else 0.0

    return FrontierCell(
        strategy=strategy,
        fill_model=fill_model,
        latency_ms=int(latency_ms),
        maker_fee_bps=float(maker_fee_bps),
        n_days=n_days,
        mean_net_pnl_bps_day=mean_day,
        hac_se_bps_day=se_day,
        ci95_low_bps_day=mean_day - crit * se_day,
        ci95_high_bps_day=mean_day + crit * se_day,
        t_stat_hac=t_stat,
        p_value_two_sided=pval,
        daily_win_rate=float(np.mean(daily_bps > 0.0)),
        total_net_pnl_bps=float(np.sum(daily_bps)),
        net_pnl_bps_notional=tot_net * not_scale,
        spread_capture_bps_notional=tot_spr * not_scale,
        markout_bps_notional=tot_mk * not_scale,
        residual_inventory_bps_notional=tot_inv * not_scale,
        fees_bps_notional=tot_fee * not_scale,
        liquidation_bps_notional=tot_liq * not_scale,
        breakeven_maker_fee_bps=be_fee,
        annualized_sharpe=float(sharpe) if np.isfinite(sharpe) else 0.0,
        sharpe_hac_se=float(sharpe_se) if np.isfinite(sharpe_se) else 0.0,
        annualized_sortino=float(sortino) if np.isfinite(sortino) else 0.0,
        max_drawdown_bps=max_dd,
        total_maker_fills=tot_mk_fills,
        total_taker_fills=tot_tk_fills,
        total_pickoff_fills=tot_pk_fills,
        pickoff_share=(tot_pk_fills / tot_mk_fills) if tot_mk_fills > 0 else 0.0,
        mean_abs_inventory_clips=float(np.mean(inv_abs_list)),
        max_reconciliation_err_bps_day=max_recon,
        crosses_breakeven=bool(mean_day > 0.0 and tot_net > 0.0),
    )


def _download_worker(args: tuple[str, str, str, int]) -> tuple[str, str, dict]:
    sym, d, cache_dir, grid_ms = args
    tape = load_binance_um_day(
        sym, d, cache_dir=cache_dir, quote_grid_ms=grid_ms, verify_checksum=True
    )
    return sym, d, dict(tape.provenance)


def _select_validation_hyperparameters(
    val_indices_by_sym: dict[str, list[ReplayIndex]],
    val_signals_by_sym: dict[str, list[DayAlphaSignals]],
    calibrations: dict[str, MarketCalibration],
    base_cfg: ReplayConfig,
    gamma_grid: tuple[float, ...] = (0.03, 0.05, 0.08),
    dir_pull_z_grid: tuple[float, ...] = (0.75, 1.0, 1.25),
) -> tuple[StrategyParams, AlphaStrategyParams, dict[str, object]]:
    """Freeze shared ``gamma`` and M4 ``dir_pull_alpha_z`` strictly on Val days."""
    gamma_records: list[dict[str, object]] = []
    best_gamma = gamma_grid[0]
    best_gamma_score = -np.inf

    for g in gamma_grid:
        p = StrategyParams(gamma=g)
        daily_pnls: list[float] = []
        for sym, indices in val_indices_by_sym.items():
            cal = calibrations[sym]
            sigs_list = val_signals_by_sym[sym]
            for idx, sigs in zip(indices, sigs_list):
                strat = build_extended_strategy_ladder(cal, sigs, params=p)[3]  # B3
                res = _run_replay_auto(idx, strat, base_cfg)
                daily_pnls.append(res.net_pnl_bps_day)
        score = float(np.mean(daily_pnls))
        gamma_records.append({"gamma": g, "val_b3_mean_bps_day": score})
        if score > best_gamma_score:
            best_gamma_score = score
            best_gamma = g

    frozen_params = StrategyParams(gamma=best_gamma)

    # Select M4 directional pull-back threshold strictly on Val (combining
    # conservative and optimistic validation performance via balanced criterion)
    opt_val_cfg = ReplayConfig(
        decision_interval_ms=base_cfg.decision_interval_ms,
        latency_ms=base_cfg.latency_ms,
        fill_model="optimistic",
        maker_fee_bps=base_cfg.maker_fee_bps,
        taker_fee_bps=base_cfg.taker_fee_bps,
    )
    m4_records: list[dict[str, object]] = []
    best_dz = dir_pull_z_grid[0]
    best_m4_score = -np.inf
    for dz in dir_pull_z_grid:
        ap = AlphaStrategyParams(dir_pull_alpha_z=dz)
        cons_pnls: list[float] = []
        opt_pnls: list[float] = []
        for sym, indices in val_indices_by_sym.items():
            cal = calibrations[sym]
            sigs_list = val_signals_by_sym[sym]
            for idx, sigs in zip(indices, sigs_list):
                if HAS_CPP_EXT:
                    _, sched_m4 = build_m3_m4_reservation_schedules(
                        idx, cal, sigs, params=frozen_params, alpha_params=ap
                    )
                    cons_pnls.append(
                        run_reservation_schedule(idx, sched_m4, base_cfg).net_pnl_bps_day
                    )
                    opt_pnls.append(
                        run_reservation_schedule(idx, sched_m4, opt_val_cfg).net_pnl_bps_day
                    )
                else:
                    m4_c = build_extended_strategy_ladder(
                        cal, sigs, params=frozen_params, alpha_params=ap
                    )[7]
                    m4_o = build_extended_strategy_ladder(
                        cal, sigs, params=frozen_params, alpha_params=ap
                    )[7]
                    cons_pnls.append(_run_replay_auto(idx, m4_c, base_cfg).net_pnl_bps_day)
                    opt_pnls.append(_run_replay_auto(idx, m4_o, opt_val_cfg).net_pnl_bps_day)
        c_mean = float(np.mean(cons_pnls))
        o_mean = float(np.mean(opt_pnls))
        # Equal-weight Val composite across conservative & optimistic fill bounds
        comp = 0.5 * c_mean + 0.5 * o_mean
        m4_records.append(
            {
                "dir_pull_alpha_z": dz,
                "val_m4_cons_bps_day": c_mean,
                "val_m4_opt_bps_day": o_mean,
                "val_composite_score": comp,
            }
        )
        if comp > best_m4_score:
            best_m4_score = comp
            best_dz = dz

    frozen_alpha_params = AlphaStrategyParams(dir_pull_alpha_z=best_dz)
    return (
        frozen_params,
        frozen_alpha_params,
        {
            "gamma_selection": gamma_records,
            "m4_dir_pull_selection": m4_records,
            "frozen_gamma": best_gamma,
            "frozen_dir_pull_alpha_z": best_dz,
        },
    )


def _select_m5_min_edge(
    val_indices_by_sym: dict[str, list[ReplayIndex]],
    val_designs_by_sym: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    fill_edge_models: dict[tuple[str, FillModel], FillEdgeModel],
    cfgs: tuple[ReplayConfig, ...],
    grid: tuple[float, ...] = MIN_EDGE_GRID_BPS,
) -> tuple[float, list[dict[str, float]]]:
    """Freeze M5's quoting threshold on Val days, averaging both fill bounds."""
    records: list[dict[str, float]] = []
    for min_edge in grid:
        rec = {"min_edge_bps": min_edge}
        for cfg in cfgs:
            rec[f"val_m5_{cfg.fill_model}_bps_day"] = float(
                np.mean(
                    [
                        run_reservation_schedule(
                            idx,
                            build_m5_reservation_schedule(
                                idx,
                                fill_edge_models[sym, cfg.fill_model].with_min_edge(
                                    min_edge
                                ),
                                design,
                            ),
                            cfg,
                        ).net_pnl_bps_day
                        for sym, indices in val_indices_by_sym.items()
                        for idx, design in zip(indices, val_designs_by_sym[sym])
                    ]
                )
            )
        rec["val_composite_score"] = float(
            np.mean([rec[f"val_m5_{cfg.fill_model}_bps_day"] for cfg in cfgs])
        )
        records.append(rec)
    best = max(records, key=lambda r: r["val_composite_score"])
    return best["min_edge_bps"], records


def _execution_models_worker(
    args: tuple[
        str,
        FillModel,
        tuple[str, ...],
        str,
        int,
        MarketCalibration,
        MicrostructureAlphaModel,
        StrategyParams,
        int,
    ],
) -> tuple[tuple[str, FillModel], MarketCalibration, FillEdgeModel]:
    """Fit what depends on own fills (M2's likelihood, M5's edge) on Train days."""
    symbol, fill_model, dates, cache_dir, grid_ms, cal, amod, params, lat = args

    def tape(sym: str, date: str) -> DayTape:
        return load_binance_um_day(
            sym, date, cache_dir=cache_dir, quote_grid_ms=grid_ms
        )

    indices = [build_replay_index(tape(symbol, d), 1_000) for d in dates]
    btc_tapes = (
        [tape("BTCUSDT", d) for d in dates] if amod.use_cross_asset_btc else None
    )
    m2_cal = fit_private_likelihood(
        indices, cal, fill_model=fill_model, params=params, latency_ms=lat
    )
    edge_model = fit_fill_edge_model(
        indices,
        amod,
        fill_model=fill_model,
        btc_train_tapes=btc_tapes,
        latency_ms=lat,
    )
    return (symbol, fill_model), m2_cal, edge_model


def _oos_day_full_worker(
    args: tuple[
        str,
        str,
        str,
        MarketCalibration,
        MicrostructureAlphaModel,
        dict[FillModel, MarketCalibration],
        dict[FillModel, FillEdgeModel],
        StrategyParams,
        AlphaStrategyParams,
        tuple[int, ...],
        int,
        int,
        float,
    ],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Run all strategies, latencies, fill bounds, and IC arrays for one OOS asset-day.

    Loads the tape and builds ``ReplayIndex`` + ``DayAlphaSignals`` ONCE per
    ``(symbol, date)`` and reuses them across all execution configurations.
    """
    (
        symbol,
        date,
        cache_dir,
        cal,
        alpha_model,
        m2_cals,
        fill_edge_models,
        strat_params,
        alpha_params,
        latencies_ms,
        base_latency_ms,
        quote_grid_ms,
        taker_fee_bps,
    ) = args

    tape = load_binance_um_day(
        symbol, date, cache_dir=cache_dir, quote_grid_ms=quote_grid_ms
    )
    btc_tape: DayTape | None = None
    if alpha_model.use_cross_asset_btc:
        btc_tape = load_binance_um_day(
            "BTCUSDT", date, cache_dir=cache_dir, quote_grid_ms=quote_grid_ms
        )

    idx = build_replay_index(tape, 1_000, backend="auto")
    bundle = alpha_model.build_features(idx, btc_tape=btc_tape)
    signals = alpha_model.build_day_signals(idx, base_calibration=cal, bundle=bundle)
    design = build_fill_edge_design(idx, bundle)

    # Compact per-day IC statistics (never returning giant 86k arrays across IPC)
    fwd_rets = compute_day_forward_returns_bps(idx, IC_EVAL_HORIZONS_MS)
    sub_signals: dict[str, np.ndarray] = {
        "legacy_l1_ofi": alpha_model.legacy_head.predict_matrix(bundle.legacy_alpha_x),
        "own_ofi_hawkes": signals.own_alpha_bps,
        "combined_alpha": signals.alpha_bps,
    }
    if alpha_model.use_cross_asset_btc:
        sub_signals["btc_lead_lag_only"] = signals.btc_lead_bps

    ic_day_records: dict[str, dict[int, dict[str, float]]] = {}
    for sig_name, arr in sub_signals.items():
        ic_day_records[sig_name] = {}
        for h in IC_EVAL_HORIZONS_MS:
            fwd = fwd_rets[h]
            valid = np.isfinite(arr) & np.isfinite(fwd)
            x = arr[valid]
            y = fwd[valid]
            if len(x) >= 20 and float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
                ic_v = float(np.corrcoef(x, y)[0, 1])
                q10, q90 = np.quantile(x, [0.10, 0.90])
                top_m = float(np.mean(y[x >= q90]))
                bot_m = float(np.mean(y[x <= q10]))
                nz = (np.abs(x) > 1e-12) & (np.abs(y) > 1e-12)
                hit = (
                    float(np.mean(np.sign(x[nz]) == np.sign(y[nz])))
                    if np.any(nz)
                    else 0.5
                )
                ic_day_records[sig_name][h] = {
                    "n_obs": float(len(x)),
                    "ic": ic_v,
                    "d10_minus_d1_bps": top_m - bot_m,
                    "hit_rate": hit,
                    "sum_x": float(np.sum(x)),
                    "sum_y": float(np.sum(y)),
                    "sum_xx": float(np.sum(x * x)),
                    "sum_yy": float(np.sum(y * y)),
                    "sum_xy": float(np.sum(x * y)),
                }

    rows: list[dict[str, object]] = []
    frontier_set = set(FRONTIER_STRATEGIES)
    sched_m3: ReservationSchedule | None = None
    sched_m4: ReservationSchedule | None = None
    if HAS_CPP_EXT:
        sched_m3, sched_m4 = build_m3_m4_reservation_schedules(
            idx,
            cal,
            signals,
            params=strat_params,
            alpha_params=alpha_params,
            dt_s=1.0,
        )

    for fill_model in FRONTIER_FILL_MODELS:
        sched_m5 = build_m5_reservation_schedule(
            idx, fill_edge_models[fill_model], design
        )
        for lat in latencies_ms:
            cfg = ReplayConfig(
                decision_interval_ms=1_000,
                latency_ms=int(lat),
                fill_model=fill_model,
                maker_fee_bps=0.0,
                taker_fee_bps=taker_fee_bps,
            )
            ladder = build_extended_strategy_ladder(
                cal,
                signals,
                params=strat_params,
                alpha_params=alpha_params,
                dt_s=1.0,
                m2_calibration=m2_cals[fill_model],
            )
            want_all = int(lat) == int(base_latency_ms)
            for strat in ladder:
                if not want_all and strat.name not in frontier_set:
                    continue
                if HAS_CPP_EXT and strat.name == "M3_LeadLagHMM_CJ" and sched_m3 is not None:
                    res = run_reservation_schedule(idx, sched_m3, cfg, record_fills=False)
                elif (
                    HAS_CPP_EXT
                    and strat.name == "M4_AsymSkewLeadLagHMM_CJ"
                    and sched_m4 is not None
                ):
                    res = run_reservation_schedule(idx, sched_m4, cfg, record_fills=False)
                else:
                    res = _run_replay_auto(idx, strat, cfg, record_fills=False)
                rows.append(_result_to_frontier_row(res))
            rows.append(
                _result_to_frontier_row(run_reservation_schedule(idx, sched_m5, cfg))
            )

    return rows, {"symbol": symbol, "date": date, "ic": ic_day_records}


def _aggregate_ic_day_records(
    day_ic_list: list[dict[str, object]],
    symbols: tuple[str, ...],
) -> list[AlphaICReport]:
    """Aggregate exact daily-clustered and pooled IC reports from compact records."""
    reports: list[AlphaICReport] = []
    for sym in symbols:
        sym_recs = [r for r in day_ic_list if r["symbol"] == sym]
        if not sym_recs:
            continue
        sig_names = sorted(sym_recs[0]["ic"].keys())  # type: ignore[union-attr]
        for sig_name in sig_names:
            for h in IC_EVAL_HORIZONS_MS:
                ics: list[float] = []
                spreads: list[float] = []
                hits: list[float] = []
                tot_n = 0.0
                sx = sy = sxx = syy = sxy = 0.0
                for rec in sorted(sym_recs, key=lambda x: str(x["date"])):
                    ic_map = rec["ic"]  # type: ignore[index]
                    if sig_name in ic_map and h in ic_map[sig_name]:
                        st = ic_map[sig_name][h]
                        ics.append(float(st["ic"]))
                        spreads.append(float(st["d10_minus_d1_bps"]))
                        hits.append(float(st["hit_rate"]))
                        tot_n += float(st["n_obs"])
                        sx += float(st["sum_x"])
                        sy += float(st["sum_y"])
                        sxx += float(st["sum_xx"])
                        syy += float(st["sum_yy"])
                        sxy += float(st["sum_xy"])
                if not ics:
                    continue
                arr = np.asarray(ics, dtype=np.float64)
                n_days = len(arr)
                mean_ic = float(np.mean(arr))
                std_ic = float(np.std(arr, ddof=1)) if n_days > 1 else 0.0
                se_ic = float(np.sqrt(newey_west_mean_var(arr))) if n_days > 1 else 0.0
                t_stat = mean_ic / se_ic if se_ic > 1e-12 else 0.0
                pval = (
                    float(2.0 * student_t.sf(abs(t_stat), df=max(n_days - 1, 1)))
                    if n_days > 1
                    else 1.0
                )
                num = tot_n * sxy - sx * sy
                den = np.sqrt(
                    max(tot_n * sxx - sx * sx, 0.0) * max(tot_n * syy - sy * sy, 0.0)
                )
                pooled_ic = float(num / den) if den > 1e-12 else 0.0
                reports.append(
                    AlphaICReport(
                        symbol=sym,
                        signal_name=sig_name,
                        horizon_ms=int(h),
                        n_days=n_days,
                        n_obs=int(round(tot_n)),
                        mean_daily_ic=mean_ic,
                        std_daily_ic=std_ic,
                        hac_se_daily_ic=se_ic,
                        t_stat_daily_hac=t_stat,
                        p_value_two_sided=pval,
                        daily_ic_positive_rate=float(np.mean(arr > 0.0)),
                        pooled_ic=pooled_ic,
                        top_minus_bottom_decile_bps=float(np.mean(spreads)),
                        directional_hit_rate=float(np.mean(hits)),
                    )
                )
    return reports


def _summarize_rows_group(
    raw_rows: list[dict[str, object]],
    cfg: ReplayConfig,
    scope: str,
    *,
    strategy_order: tuple[str, ...] = EXTENDED_STRATEGY_ORDER,
    cluster_by_date: bool = True,
) -> list[StrategySummary]:
    res_list = _compact_rows_to_results(raw_rows, cfg)
    summaries: list[StrategySummary] = []
    for st in strategy_order:
        sub_r = [r for r in res_list if r.strategy == st]
        sub_raw = [r for r in raw_rows if r["strategy"] == st]
        if not sub_r:
            continue
        s_obj = summarize_strategy_results(
            sub_r, scope=scope, cluster_by_date=cluster_by_date
        )
        be_fee = _breakeven_maker_fee_from_rows(sub_raw)
        d = asdict(s_obj)
        d["breakeven_maker_fee_bps"] = be_fee
        summaries.append(StrategySummary(**d))
    return summaries


def _summarize_holdout(
    rows: list[dict[str, object]],
    symbols: tuple[str, ...],
    cfgs: tuple[ReplayConfig, ...],
    contrast_pairs: tuple[tuple[str, str], ...],
) -> dict[str, object]:
    """Summaries, contrasts and turnover splits on the holdout days."""
    out: dict[str, object] = {}
    for cfg in cfgs:
        sub = [r for r in rows if r["fill_model"] == cfg.fill_model]
        if not sub:
            continue
        scope = f"holdout_{cfg.fill_model}"
        by_strategy: dict[str, list[ReplayResult]] = defaultdict(list)
        for r in _compact_rows_to_results(sub, cfg):
            by_strategy[r.strategy].append(r)
        out[cfg.fill_model] = {
            "portfolio": [
                asdict(s) for s in _summarize_rows_group(sub, cfg, scope)
            ],
            "by_symbol": {
                sym: [
                    asdict(s)
                    for s in _summarize_rows_group(
                        [r for r in sub if r["symbol"] == sym],
                        cfg,
                        f"{sym}_{scope}",
                        cluster_by_date=False,
                    )
                ]
                for sym in symbols
            },
            "paired_contrasts": [
                {
                    **asdict(
                        paired_strategy_contrast(
                            by_strategy[sa],
                            by_strategy[sb],
                            scope=scope,
                            cluster_by_date=True,
                        )
                    ),
                    **turnover_edge_split(by_strategy[sa], by_strategy[sb]),
                }
                for sa, sb in contrast_pairs
            ],
        }
    return out


def build_component_attribution_bridge(
    frontier_cells: list[FrontierCell],
    *,
    base_latency_ms: int = 50,
    low_latency_ms: int = 5,
) -> list[dict[str, object]]:
    """Quantify sequential bps/notional & bps/day contributions across breakeven."""
    lookup = {
        (c.strategy, c.fill_model, c.latency_ms, c.maker_fee_bps): c
        for c in frontier_cells
    }
    steps = [
        ("B3 (50ms, Cons, 0bp)", ("B3_AdaptiveEWMA_CJ", "conservative", base_latency_ms, 0.0)),
        ("+ HMM Defense (M1)", ("M1_PublicHMM_CJ", "conservative", base_latency_ms, 0.0)),
        ("+ Lead-Lag & Hawkes (M3)", ("M3_LeadLagHMM_CJ", "conservative", base_latency_ms, 0.0)),
        ("+ Asym Skew & Pull (M4)", ("M4_AsymSkewLeadLagHMM_CJ", "conservative", base_latency_ms, 0.0)),
        (f"+ Low Latency ({low_latency_ms}ms)", ("M4_AsymSkewLeadLagHMM_CJ", "conservative", low_latency_ms, 0.0)),
        ("+ Queue Priority (Opt)", ("M4_AsymSkewLeadLagHMM_CJ", "optimistic", low_latency_ms, 0.0)),
        ("+ Fill-Edge Rule (M5)", (M5_NAME, "optimistic", low_latency_ms, 0.0)),
        ("+ VIP Rebate (-0.5bp)", (M5_NAME, "optimistic", low_latency_ms, -0.5)),
    ]
    bridge: list[dict[str, object]] = []
    prev_not: float | None = None
    prev_day: float | None = None
    for label, key in steps:
        cell = lookup.get(key)
        if cell is None:
            continue
        d_not = cell.net_pnl_bps_notional - prev_not if prev_not is not None else 0.0
        d_day = cell.mean_net_pnl_bps_day - prev_day if prev_day is not None else 0.0
        bridge.append(
            {
                "stage": label,
                "strategy": cell.strategy,
                "fill_model": cell.fill_model,
                "latency_ms": cell.latency_ms,
                "maker_fee_bps": cell.maker_fee_bps,
                "net_pnl_bps_notional": cell.net_pnl_bps_notional,
                "delta_bps_notional": d_not,
                "mean_net_pnl_bps_day": cell.mean_net_pnl_bps_day,
                "delta_bps_day": d_day,
                "annualized_sharpe": cell.annualized_sharpe,
                "crosses_breakeven": cell.crosses_breakeven,
            }
        )
        prev_not = cell.net_pnl_bps_notional
        prev_day = cell.mean_net_pnl_bps_day
    return bridge


def generate_multi_regime_figures(
    *,
    out_fig_dir: Path,
    oos_cons_rows: list[dict[str, object]],
    oos_opt_rows: list[dict[str, object]],
    regime_meta: dict[str, dict[str, object]],
    ic_reports: list[AlphaICReport],
    frontier_cells: list[FrontierCell],
    bridge: list[dict[str, object]],
) -> list[str]:
    """Render publication-grade ``fig5_multi_regime_alpha.png`` and ``fig6_breakeven_frontier.png``."""
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.0,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
        }
    )

    colors = {
        "B3_AdaptiveEWMA_CJ": "#f59e0b",
        "M1_PublicHMM_CJ": "#0f766e",
        "M2_ExecFeedbackHMM_CJ": "#dc2626",
        "M3_LeadLagHMM_CJ": "#2563eb",
        "M4_AsymSkewLeadLagHMM_CJ": "#7c3aed",
        M5_NAME: "#111827",
    }
    labels = {
        "B3_AdaptiveEWMA_CJ": "B3 EWMA-CJ",
        "M1_PublicHMM_CJ": "M1 Public HMM",
        "M2_ExecFeedbackHMM_CJ": "M2 Pub+Priv HMM",
        "M3_LeadLagHMM_CJ": "M3 Lead-Lag HMM",
        "M4_AsymSkewLeadLagHMM_CJ": "M4 Asym-Skew HMM",
        M5_NAME: "M5 Fill Edge",
    }
    saved: list[str] = []

    # ---- Figure 5: 32-Day Multi-Regime Alpha & Regime Stratification ----
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    ax_tl, ax_tr, ax_bl, ax_br = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    df_cons = pd.DataFrame(oos_cons_rows)
    df_opt = pd.DataFrame(oos_opt_rows)
    dates_sorted = sorted(df_cons["date"].unique())
    x_d = np.arange(len(dates_sorted))

    def _shade_regimes(ax: plt.Axes) -> None:
        for di, d in enumerate(dates_sorted):
            reg = str(regime_meta.get(d, {}).get("regime", "calm"))
            if reg == "crash":
                ax.axvspan(di - 0.45, di + 0.45, color="#fecaca", alpha=0.45, zorder=0)
            elif reg == "trend_squeeze":
                ax.axvspan(di - 0.45, di + 0.45, color="#fef3c7", alpha=0.35, zorder=0)

    # Panel A: Conservative 50ms 0-bps 32-day Cumulative Portfolio PnL
    _shade_regimes(ax_tl)
    for st in FRONTIER_STRATEGIES:
        sub = df_cons[df_cons["strategy"] == st]
        if sub.empty:
            continue
        day_m = sub.groupby("date")["net_pnl_bps_day"].mean().reindex(dates_sorted)
        ax_tl.plot(
            x_d,
            np.cumsum(day_m.to_numpy(dtype=float)),
            linewidth=2.0,
            marker="o",
            markersize=2.6,
            color=colors[st],
            label=labels[st],
        )
    ax_tl.axhline(0.0, color="#111827", linestyle="--", linewidth=0.8)
    step_t = max(1, len(dates_sorted) // 6)
    ax_tl.set_xticks(x_d[::step_t])
    ax_tl.set_xticklabels([dates_sorted[i][5:] for i in x_d[::step_t]], rotation=20)
    ax_tl.set_ylabel("Cumulative PnL (bps of capital)")
    ax_tl.set_title("A. 32-Day OOS Cumulative PnL (Conservative, 50 ms, 0 bps)")
    ax_tl.legend(frameon=False, fontsize=8.0, loc="lower left")

    # Panel B: Optimistic 50ms 0-bps 32-day Cumulative Portfolio PnL (Zero-Fee Profitability!)
    _shade_regimes(ax_tr)
    for st in FRONTIER_STRATEGIES:
        sub = df_opt[df_opt["strategy"] == st]
        if sub.empty:
            continue
        day_m = sub.groupby("date")["net_pnl_bps_day"].mean().reindex(dates_sorted)
        ax_tr.plot(
            x_d,
            np.cumsum(day_m.to_numpy(dtype=float)),
            linewidth=2.0,
            marker="o",
            markersize=2.6,
            color=colors[st],
            label=labels[st],
        )
    ax_tr.axhline(0.0, color="#111827", linestyle="--", linewidth=0.8)
    ax_tr.set_xticks(x_d[::step_t])
    ax_tr.set_xticklabels([dates_sorted[i][5:] for i in x_d[::step_t]], rotation=20)
    ax_tr.set_ylabel("Cumulative PnL (bps of capital)")
    ax_tr.set_title("B. OOS Cumulative PnL (Queue-Priority, 50 ms, 0 bps)")
    ax_tr.legend(frameon=False, fontsize=8.0, loc="lower left")

    # Panel C: Regime-Stratified OOS Daily PnL (Conservative 50ms 0bp)
    n_crash = sum(
        1 for d in dates_sorted if regime_meta.get(d, {}).get("regime") == "crash"
    )
    n_trend = sum(
        1
        for d in dates_sorted
        if regime_meta.get(d, {}).get("regime") == "trend_squeeze"
    )
    n_calm = sum(
        1 for d in dates_sorted if regime_meta.get(d, {}).get("regime") == "calm"
    )
    reg_buckets = [
        ("crash", f"Crash\n({n_crash}d)"),
        ("trend_squeeze", f"Trend/Squeeze\n({n_trend}d)"),
        ("calm", f"Calm\n({n_calm}d)"),
        ("all", f"All OOS\n({len(dates_sorted)}d)"),
    ]
    x_r = np.arange(len(reg_buckets))
    w = 0.16
    for si, st in enumerate(FRONTIER_STRATEGIES):
        sub = df_cons[df_cons["strategy"] == st]
        day_s = sub.groupby("date")["net_pnl_bps_day"].mean()
        means: list[float] = []
        errs: list[float] = []
        for rk, _ in reg_buckets:
            if rk == "all":
                vals = day_s.to_numpy(dtype=float)
            else:
                r_dates = [
                    d for d in dates_sorted if regime_meta.get(d, {}).get("regime") == rk
                ]
                vals = day_s.reindex(r_dates).dropna().to_numpy(dtype=float)
            means.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)
            se = float(np.sqrt(newey_west_mean_var(vals))) if len(vals) > 1 else 0.0
            errs.append(1.96 * se)
        ax_bl.bar(
            x_r + (si - 0.5 * (len(FRONTIER_STRATEGIES) - 1)) * w,
            means,
            width=w,
            yerr=errs,
            capsize=2.5,
            color=colors[st],
            alpha=0.88,
            label=labels[st],
            error_kw={"elinewidth": 0.9, "ecolor": "#374151"},
        )
    ax_bl.axhline(0.0, color="#111827", linewidth=0.9)
    ax_bl.set_xticks(x_r)
    ax_bl.set_xticklabels([lbl for _, lbl in reg_buckets])
    ax_bl.set_ylabel("Mean OOS Daily PnL (bps/day, 95% HAC CI)")
    ax_bl.set_title("C. Regime-Stratified OOS Daily PnL (Conservative 50 ms)")
    ax_bl.legend(frameon=False, fontsize=7.6, loc="lower right")

    # Panel D: Standalone OOS 5s Predictive Alpha IC by Asset & Signal Family
    ic_5s = [r for r in ic_reports if r.horizon_ms == 5_000]
    syms_ic = sorted({r.symbol for r in ic_5s})
    sig_order = [
        ("legacy_l1_ofi", "Legacy L1/OFI", "#94a3b8"),
        ("btc_lead_lag_only", "BTC Lead-Lag Only", "#f59e0b"),
        ("own_ofi_hawkes", "Own OFI+Hawkes", "#0f766e"),
        ("combined_alpha", "Combined (M3/M4)", "#2563eb"),
    ]
    x_s = np.arange(len(syms_ic))
    w_ic = 0.19
    for gi, (sname, slbl, scol) in enumerate(sig_order):
        vals_ic = []
        errs_ic = []
        for sym in syms_ic:
            match = [r for r in ic_5s if r.symbol == sym and r.signal_name == sname]
            if match:
                vals_ic.append(match[0].mean_daily_ic)
                errs_ic.append(1.96 * match[0].hac_se_daily_ic)
            else:
                vals_ic.append(0.0)
                errs_ic.append(0.0)
        bars = ax_br.bar(
            x_s + (gi - 1.5) * w_ic,
            vals_ic,
            width=w_ic,
            yerr=errs_ic,
            capsize=2.5,
            color=scol,
            alpha=0.90,
            label=slbl,
            error_kw={"elinewidth": 0.9, "ecolor": "#374151"},
        )
        for bi, b in enumerate(bars):
            v = vals_ic[bi]
            if v > 0.005:
                ax_br.text(
                    b.get_x() + b.get_width() * 0.5,
                    v + errs_ic[bi] + 0.004,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#1f2937",
                )
    ax_br.set_xticks(x_s)
    ax_br.set_xticklabels(syms_ic)
    ax_br.set_ylabel("OOS Daily Mean 5s Predictive IC")
    ax_br.set_title("D. Strictly Causal OOS 5s Alpha Quality (Before Execution)")
    ax_br.legend(frameon=False, fontsize=7.6, loc="upper right", ncol=2)
    y_top = max((r.mean_daily_ic + 2.0 * r.hac_se_daily_ic for r in ic_5s), default=0.2)
    ax_br.set_ylim(0.0, max(0.28, y_top * 1.32))

    fig.tight_layout()
    p5 = out_fig_dir / "fig5_multi_regime_alpha.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(str(p5))

    # ---- Figure 6: Exact Breakeven Frontier & Component Attribution Bridge ----
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    ax_h1, ax_h2, ax_lat, ax_brg = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    lats = sorted({c.latency_ms for c in frontier_cells})
    fees = sorted({c.maker_fee_bps for c in frontier_cells})

    def _plot_heatmap(ax: plt.Axes, strategy: str, title: str) -> None:
        grid_not = np.full((len(lats), len(fees)), np.nan, dtype=np.float64)
        grid_sr = np.full((len(lats), len(fees)), np.nan, dtype=np.float64)
        for c in frontier_cells:
            if c.strategy == strategy and c.fill_model == "optimistic":
                li = lats.index(c.latency_ms)
                fi = fees.index(c.maker_fee_bps)
                grid_not[li, fi] = c.net_pnl_bps_notional
                grid_sr[li, fi] = c.annualized_sharpe
        vmax = max(1.0, float(np.nanmax(np.abs(grid_not))))
        im = ax.imshow(
            grid_not, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto", origin="upper"
        )
        ax.set_xticks(np.arange(len(fees)))
        ax.set_xticklabels([f"{f:+.1f}" for f in fees])
        ax.set_yticks(np.arange(len(lats)))
        ax.set_yticklabels([f"{lat} ms" for lat in lats])
        ax.set_xlabel("Maker fee tier (bps; negative = VIP/MM rebate)")
        ax.set_ylabel("Order / cancel latency")
        ax.set_title(title)
        ax.grid(False)
        for i in range(len(lats)):
            for j in range(len(fees)):
                v = grid_not[i, j]
                sr = grid_sr[i, j]
                if np.isfinite(v):
                    txt_col = "#111827" if abs(v) < 0.65 * vmax else "#ffffff"
                    ax.text(
                        j,
                        i,
                        f"{v:+.2f}bp\nSR {sr:+.1f}",
                        ha="center",
                        va="center",
                        fontsize=7.3,
                        fontweight="bold" if v > 0 else "normal",
                        color=txt_col,
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Net PnL (bps/notional)")

    _plot_heatmap(
        ax_h1,
        "M4_AsymSkewLeadLagHMM_CJ",
        "A. M4 Breakeven Frontier, Front of Queue",
    )
    _plot_heatmap(
        ax_h2,
        M5_NAME,
        "B. M5 Breakeven Frontier, Front of Queue",
    )

    # Panel C: Strategy comparison across latency at two key operating points
    for st in FRONTIER_STRATEGIES:
        xs_c, ys_c = [], []
        xs_o, ys_o = [], []
        for lat in lats:
            mc = [
                c
                for c in frontier_cells
                if c.strategy == st
                and c.fill_model == "conservative"
                and c.latency_ms == lat
                and abs(c.maker_fee_bps - (-1.0)) < 1e-9
            ]
            mo = [
                c
                for c in frontier_cells
                if c.strategy == st
                and c.fill_model == "optimistic"
                and c.latency_ms == lat
                and abs(c.maker_fee_bps - 0.0) < 1e-9
            ]
            if mc:
                xs_c.append(lat)
                ys_c.append(mc[0].net_pnl_bps_notional)
            if mo:
                xs_o.append(lat)
                ys_o.append(mo[0].net_pnl_bps_notional)
        if xs_o:
            ax_lat.plot(
                xs_o,
                ys_o,
                marker="o",
                linewidth=2.0,
                color=colors[st],
                label=f"{labels[st]} (Opt, 0bp)",
            )
        if xs_c:
            ax_lat.plot(
                xs_c,
                ys_c,
                marker="s",
                linewidth=1.5,
                linestyle="--",
                alpha=0.80,
                color=colors[st],
                label=f"{labels[st]} (Cons, -1bp)",
            )
    ax_lat.axhline(0.0, color="#111827", linestyle=":", linewidth=1.0)
    ax_lat.set_xlabel("Order / cancel latency (ms)")
    ax_lat.set_ylabel("OOS Net PnL (bps per traded notional)")
    ax_lat.set_title("C. Breakeven Crossing Across Latency & Fill Bounds")
    ax_lat.legend(
        frameon=False,
        fontsize=7.0,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
    )

    # Panel D: Component Attribution Bridge (bps/notional + bps/day annotation)
    if bridge:
        b_labels = [str(b["stage"]) for b in bridge]
        b_vals = [float(b["net_pnl_bps_notional"]) for b in bridge]
        b_days = [float(b["mean_net_pnl_bps_day"]) for b in bridge]
        y_b = np.arange(len(b_labels))
        bar_cols = ["#10b981" if v > 0.0 else "#ef4444" for v in b_vals]
        ax_brg.barh(y_b, b_vals, color=bar_cols, alpha=0.86, height=0.62)
        ax_brg.axvline(0.0, color="#111827", linewidth=1.0)
        for yi, (v, d_bps) in enumerate(zip(b_vals, b_days)):
            offset = 0.03 if v >= 0 else -0.03
            ax_brg.text(
                v + offset,
                yi,
                f"{v:+.2f}bp ({d_bps:+.0f}/d)",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=7.3,
                fontweight="bold" if v > 0 else "normal",
            )
        ax_brg.set_yticks(y_b)
        ax_brg.set_yticklabels(b_labels, fontsize=8.0)
        ax_brg.invert_yaxis()
        lim = max(1.55, max(abs(v) for v in b_vals) * 1.65)
        ax_brg.set_xlim(-lim, lim)
        ax_brg.set_xlabel("OOS Net PnL (bps/notional; bps/day in parentheses)")
        ax_brg.set_title("D. Component Attribution Bridge to Positive Edge")

    fig.tight_layout()
    p6 = out_fig_dir / "fig6_breakeven_frontier.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def run_multi_regime_frontier_study(
    *,
    mode: str = "full",
    cache_dir: str | Path = "/tmp/tclt_market_cache",
    out_dir: str | Path | None = None,
    max_download_workers: int = 6,
    max_replay_workers: int = 8,
    quote_grid_ms: int = 100,
    base_latency_ms: int = 50,
    taker_fee_bps: float = 2.5,
    run_figures: bool = True,
) -> dict[str, object]:
    """Execute the 40-day multi-regime alpha study and exact breakeven frontier.

    Results default to ``outputs/reproduction/``. Replacing the curated evidence
    in ``results/market`` requires naming that directory explicitly.
    """
    t_start = time.perf_counter()
    out_path = Path(out_dir or f"outputs/reproduction/frontier_{mode}")
    out_path.mkdir(parents=True, exist_ok=True)
    cache_str = str(cache_dir)

    if mode == "smoke":
        symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
        splits = {
            "train": ["2023-08-12", "2023-08-13"],
            "val": ["2023-08-14"],
            "oos": ["2023-08-16", "2023-08-17"],
            "holdout": [],
        }
        latencies_ms: tuple[int, ...] = (0, 5, 50)
    elif mode == "full":
        symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
        splits = {**multi_regime_study_dates(), "holdout": holdout_dates()}
        latencies_ms = FRONTIER_LATENCIES_MS
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'smoke' or 'full'")

    # 1. Verify / download all Binance UM days (SHA-256 verified)
    all_dates = sorted({d for dates in splits.values() for d in dates})
    dl_jobs = [(sym, d, cache_str, quote_grid_ms) for d in all_dates for sym in symbols]
    provenance: dict[str, dict[str, object]] = {}
    print(
        f"[frontier] Phase 1/5: verifying {len(dl_jobs)} Binance UM asset-days...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max_download_workers) as pool:
        for i_dl, (sym, d, prov) in enumerate(pool.map(_download_worker, dl_jobs), 1):
            provenance[f"{sym}_{d}"] = prov
            if i_dl % 30 == 0 or i_dl == len(dl_jobs):
                print(
                    f"[frontier]   {i_dl}/{len(dl_jobs)} verified "
                    f"({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    # 2. Exogenous market regime metadata (from BTC price paths only)
    regime_meta = compute_day_regime_metadata(
        splits["oos"], symbols, cache_dir=cache_str, quote_grid_ms=quote_grid_ms
    )

    # 3. Strictly Train-only calibration (HMM + microstructure + cross-asset alpha)
    print(
        f"[frontier] Phase 2/5: Train-only calibration ({len(splits['train'])}d) "
        f"& Val hyperparameter freeze ({len(splits['val'])}d)...",
        flush=True,
    )
    btc_train_tapes = [
        load_binance_um_day("BTCUSDT", d, cache_dir=cache_str, quote_grid_ms=quote_grid_ms)
        for d in splits["train"]
    ]
    btc_val_tapes = [
        load_binance_um_day("BTCUSDT", d, cache_dir=cache_str, quote_grid_ms=quote_grid_ms)
        for d in splits["val"]
    ]

    calibrations: dict[str, MarketCalibration] = {}
    alpha_models: dict[str, MicrostructureAlphaModel] = {}
    val_indices: dict[str, list[ReplayIndex]] = {}
    val_signals: dict[str, list[DayAlphaSignals]] = {}
    val_designs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    for sym in symbols:
        tr_idx = [
            build_replay_index(
                load_binance_um_day(
                    sym, d, cache_dir=cache_str, quote_grid_ms=quote_grid_ms
                ),
                1_000,
                backend="auto",
            )
            for d in splits["train"]
        ]
        cal = calibrate_on_training_days(tr_idx)
        amod = fit_microstructure_alpha_model(
            tr_idx,
            btc_train_tapes=btc_train_tapes if sym != "BTCUSDT" else None,
        )
        calibrations[sym] = cal
        alpha_models[sym] = amod

        va_idx = [
            build_replay_index(
                load_binance_um_day(
                    sym, d, cache_dir=cache_str, quote_grid_ms=quote_grid_ms
                ),
                1_000,
                backend="auto",
            )
            for d in splits["val"]
        ]
        val_indices[sym] = va_idx
        bundles = [
            amod.build_features(idx, btc_tape=bt)
            for idx, bt in zip(va_idx, btc_val_tapes)
        ]
        val_signals[sym] = [
            amod.build_day_signals(idx, base_calibration=cal, bundle=b)
            for idx, b in zip(va_idx, bundles)
        ]
        val_designs[sym] = [
            build_fill_edge_design(idx, b) for idx, b in zip(va_idx, bundles)
        ]

    base_cons_cfg = ReplayConfig(
        decision_interval_ms=1_000,
        latency_ms=base_latency_ms,
        fill_model="conservative",
        maker_fee_bps=0.0,
        taker_fee_bps=taker_fee_bps,
    )
    base_opt_cfg = ReplayConfig(
        decision_interval_ms=1_000,
        latency_ms=base_latency_ms,
        fill_model="optimistic",
        maker_fee_bps=0.0,
        taker_fee_bps=taker_fee_bps,
    )

    if mode == "full":
        frozen_params, frozen_alpha_params, val_selection = (
            _select_validation_hyperparameters(
                val_indices, val_signals, calibrations, base_cons_cfg
            )
        )
    else:
        frozen_params = StrategyParams(gamma=0.03)
        frozen_alpha_params = AlphaStrategyParams()
        val_selection = {
            "mode": "smoke_default",
            "frozen_gamma": frozen_params.gamma,
            "frozen_dir_pull_alpha_z": frozen_alpha_params.dir_pull_alpha_z,
        }

    print(
        f"[frontier]   Frozen on Val: gamma={frozen_params.gamma}, "
        f"dir_pull_alpha_z={frozen_alpha_params.dir_pull_alpha_z} "
        f"({time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )

    # Models of the strategies' own fills: M2's likelihood and M5's edge
    m2_cals: dict[tuple[str, FillModel], MarketCalibration] = {}
    fill_edge_models: dict[tuple[str, FillModel], FillEdgeModel] = {}
    exec_jobs = [
        (
            sym,
            fm,
            tuple(splits["train"]),
            cache_str,
            quote_grid_ms,
            calibrations[sym],
            alpha_models[sym],
            frozen_params,
            base_latency_ms,
        )
        for sym in symbols
        for fm in FRONTIER_FILL_MODELS
    ]
    with ProcessPoolExecutor(max_workers=max_replay_workers) as pool:
        for key, m2_cal, edge_model in pool.map(_execution_models_worker, exec_jobs):
            m2_cals[key] = m2_cal
            fill_edge_models[key] = edge_model
    if mode == "full":
        min_edge_bps, m5_records = _select_m5_min_edge(
            val_indices, val_designs, fill_edge_models, (base_cons_cfg, base_opt_cfg)
        )
        fill_edge_models = {
            k: m.with_min_edge(min_edge_bps) for k, m in fill_edge_models.items()
        }
        val_selection["m5_min_edge_selection"] = m5_records
        val_selection["frozen_min_edge_bps"] = min_edge_bps
    print(
        f"[frontier]   Own-fill models fitted on Train; M5 min edge="
        f"{fill_edge_models[symbols[0], 'conservative'].min_edge_bps} bps "
        f"({time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )

    # 4. Full parallel OOS walk-forward + latency/fill-model frontier sweep, then
    #    the holdout days at the base latency only
    oos_jobs = [
        (
            sym,
            d,
            cache_str,
            calibrations[sym],
            alpha_models[sym],
            {fm: m2_cals[sym, fm] for fm in FRONTIER_FILL_MODELS},
            {fm: fill_edge_models[sym, fm] for fm in FRONTIER_FILL_MODELS},
            frozen_params,
            frozen_alpha_params,
            latencies_ms if split == "oos" else (base_latency_ms,),
            base_latency_ms,
            quote_grid_ms,
            taker_fee_bps,
        )
        for split in ("oos", "holdout")
        for d in splits[split]
        for sym in symbols
    ]
    n_oos_jobs = len(splits["oos"]) * len(symbols)
    print(
        f"[frontier] Phase 3/5: running {n_oos_jobs} OOS asset-days across "
        f"{len(latencies_ms)} latencies x 2 fill bounds, then "
        f"{len(oos_jobs) - n_oos_jobs} holdout asset-days...",
        flush=True,
    )

    all_rows: list[dict[str, object]] = []
    holdout_rows: list[dict[str, object]] = []
    day_ic_list: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max_replay_workers) as pool:
        for i_done, (rows_day, ic_rec) in enumerate(
            pool.map(_oos_day_full_worker, oos_jobs), 1
        ):
            if i_done <= n_oos_jobs:
                all_rows.extend(rows_day)
                day_ic_list.append(ic_rec)
            else:
                holdout_rows.extend(rows_day)
            if i_done % 12 == 0 or i_done == len(oos_jobs):
                print(
                    f"[frontier]   {i_done}/{len(oos_jobs)} OOS asset-days done "
                    f"({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    # 5. Aggregate overall, per-symbol, regime-stratified, IC, and breakeven frontier
    print(
        "[frontier] Phase 4/5: aggregating multi-regime metrics, contrasts, and frontier...",
        flush=True,
    )
    oos_cons_base = [
        r
        for r in all_rows
        if r["fill_model"] == "conservative" and int(r["latency_ms"]) == base_latency_ms
    ]
    oos_opt_base = [
        r
        for r in all_rows
        if r["fill_model"] == "optimistic" and int(r["latency_ms"]) == base_latency_ms
    ]

    # Add exogenous regime label to base daily rows
    for r in oos_cons_base:
        r["regime"] = regime_meta[str(r["date"])]["regime"]
    for r in oos_opt_base:
        r["regime"] = regime_meta[str(r["date"])]["regime"]

    port_cons_summaries = _summarize_rows_group(
        oos_cons_base, base_cons_cfg, "portfolio_oos_32d_conservative"
    )
    port_opt_summaries = _summarize_rows_group(
        oos_opt_base, base_opt_cfg, "portfolio_oos_32d_optimistic"
    )
    by_sym_cons = {
        sym: _summarize_rows_group(
            [r for r in oos_cons_base if r["symbol"] == sym],
            base_cons_cfg,
            f"{sym}_oos_32d_conservative",
            cluster_by_date=False,
        )
        for sym in symbols
    }
    by_sym_opt = {
        sym: _summarize_rows_group(
            [r for r in oos_opt_base if r["symbol"] == sym],
            base_opt_cfg,
            f"{sym}_oos_32d_optimistic",
            cluster_by_date=False,
        )
        for sym in symbols
    }

    by_regime_cons: dict[str, list[StrategySummary]] = {}
    by_regime_opt: dict[str, list[StrategySummary]] = {}
    for reg in REGIME_ORDER:
        sub_c = [r for r in oos_cons_base if r["regime"] == reg]
        sub_o = [r for r in oos_opt_base if r["regime"] == reg]
        if sub_c:
            by_regime_cons[reg] = _summarize_rows_group(
                sub_c, base_cons_cfg, f"regime_{reg}_conservative"
            )
        if sub_o:
            by_regime_opt[reg] = _summarize_rows_group(
                sub_o, base_opt_cfg, f"regime_{reg}_optimistic"
            )

    # Paired HAC contrasts across all key pairs (overall, per-symbol, per-regime, both fill bounds)
    contrast_pairs = (
        (M5_NAME, "M4_AsymSkewLeadLagHMM_CJ"),
        ("M4_AsymSkewLeadLagHMM_CJ", "M3_LeadLagHMM_CJ"),
        ("M3_LeadLagHMM_CJ", "M1_PublicHMM_CJ"),
        ("M1_PublicHMM_CJ", "B3_AdaptiveEWMA_CJ"),
        ("M4_AsymSkewLeadLagHMM_CJ", "B3_AdaptiveEWMA_CJ"),
        ("M4_AsymSkewLeadLagHMM_CJ", "M1_PublicHMM_CJ"),
        ("M2_ExecFeedbackHMM_CJ", "M1_PublicHMM_CJ"),
    )
    contrasts: list[PairedContrast] = []
    turnover_splits: list[dict[str, object]] = []
    for fill_lbl, rows_base, cfg_ref in (
        ("conservative", oos_cons_base, base_cons_cfg),
        ("optimistic", oos_opt_base, base_opt_cfg),
    ):
        res_all = _compact_rows_to_results(rows_base, cfg_ref)
        for sa, sb in contrast_pairs:
            ra = [r for r in res_all if r.strategy == sa]
            rb = [r for r in res_all if r.strategy == sb]
            if not ra or not rb:
                continue
            contrasts.append(
                paired_strategy_contrast(
                    ra, rb, scope=f"portfolio_all_{fill_lbl}", cluster_by_date=True
                )
            )
            turnover_splits.append(
                {
                    "scope": f"portfolio_all_{fill_lbl}",
                    "strategy_a": sa,
                    "strategy_b": sb,
                    **turnover_edge_split(ra, rb),
                }
            )
            for sym in symbols:
                ra_s = [r for r in ra if r.symbol == sym]
                rb_s = [r for r in rb if r.symbol == sym]
                if ra_s and rb_s:
                    contrasts.append(
                        paired_strategy_contrast(
                            ra_s, rb_s, scope=f"{sym}_{fill_lbl}", cluster_by_date=False
                        )
                    )
            for reg in REGIME_ORDER:
                r_dates = {
                    d for d, m in regime_meta.items() if m["regime"] == reg
                }
                ra_r = [r for r in ra if r.date in r_dates]
                rb_r = [r for r in rb if r.date in r_dates]
                if ra_r and rb_r:
                    contrasts.append(
                        paired_strategy_contrast(
                            ra_r,
                            rb_r,
                            scope=f"regime_{reg}_{fill_lbl}",
                            cluster_by_date=True,
                        )
                    )

    holdout_summary = _summarize_holdout(
        holdout_rows, symbols, (base_cons_cfg, base_opt_cfg), contrast_pairs
    )

    # Standalone OOS predictive IC reports
    ic_reports = _aggregate_ic_day_records(day_ic_list, symbols)

    # Exact Breakeven Frontier across (strategy x fill_model x latency x maker_fee)
    frontier_cells: list[FrontierCell] = []
    for st in FRONTIER_STRATEGIES:
        for fm in FRONTIER_FILL_MODELS:
            for lat in latencies_ms:
                sub_rows = [
                    r
                    for r in all_rows
                    if r["strategy"] == st
                    and r["fill_model"] == fm
                    and int(r["latency_ms"]) == int(lat)
                ]
                if not sub_rows:
                    continue
                for mf in FRONTIER_MAKER_FEES_BPS:
                    frontier_cells.append(
                        evaluate_frontier_cell_from_rows(
                            sub_rows,
                            strategy=st,
                            fill_model=fm,
                            latency_ms=int(lat),
                            maker_fee_bps=float(mf),
                        )
                    )

    low_lat = 5 if 5 in latencies_ms else latencies_ms[0]
    bridge = build_component_attribution_bridge(
        frontier_cells, base_latency_ms=base_latency_ms, low_latency_ms=low_lat
    )

    # Save compact CSVs (12-digit precision preserves exact <1e-10 waterfall
    # reconciliation directly from CSV)
    daily_cols = [
        "symbol",
        "date",
        "regime",
        "strategy",
        "traded_notional_usd",
        "net_pnl_usd",
        "spread_capture_usd",
        "markout_pnl_usd",
        "residual_inventory_pnl_usd",
        "fees_usd",
        "liquidation_cost_usd",
        "reconciliation_error_usd",
        "reconciliation_error_bps_day",
        "net_pnl_bps_day",
        "net_pnl_bps_notional",
        "spread_capture_bps_notional",
        "markout_bps_notional",
        "residual_inventory_bps_notional",
        "fees_bps_notional",
        "liquidation_bps_notional",
        "maker_fills",
        "maker_clips",
        "taker_fills",
        "latency_pickoff_fills",
        "fill_rate",
        "mean_abs_inventory_clips",
        "max_abs_inventory_clips",
        "avg_holding_time_s",
        "markout_5000ms_bps",
    ]
    pd.DataFrame(oos_cons_base)[daily_cols].to_csv(
        out_path / "multi_regime_daily_conservative.csv",
        index=False,
        float_format="%.12g",
    )
    pd.DataFrame(oos_opt_base)[daily_cols].to_csv(
        out_path / "multi_regime_daily_optimistic.csv",
        index=False,
        float_format="%.12g",
    )
    if holdout_rows:
        pd.DataFrame(holdout_rows)[
            [*daily_cols[:2], "fill_model", *daily_cols[3:]]
        ].to_csv(
            out_path / "holdout_daily.csv", index=False, float_format="%.12g"
        )
    pd.DataFrame([asdict(c) for c in contrasts]).to_csv(
        out_path / "multi_regime_contrasts.csv",
        index=False,
        float_format="%.12g",
    )
    pd.DataFrame([asdict(r) for r in ic_reports]).to_csv(
        out_path / "multi_regime_alpha_ic.csv",
        index=False,
        float_format="%.12g",
    )
    pd.DataFrame([asdict(c) for c in frontier_cells]).to_csv(
        out_path / "breakeven_frontier.csv",
        index=False,
        float_format="%.12g",
    )

    figures: list[str] = []
    if run_figures:
        print("[frontier] Phase 5/5: rendering fig5 & fig6...", flush=True)
        figures = generate_multi_regime_figures(
            out_fig_dir=out_path / "figures",
            oos_cons_rows=oos_cons_base,
            oos_opt_rows=oos_opt_base,
            regime_meta=regime_meta,
            ic_reports=ic_reports,
            frontier_cells=frontier_cells,
            bridge=bridge,
        )

    elapsed = time.perf_counter() - t_start
    max_recon_err = max(
        (
            abs(float(r["reconciliation_error_bps_day"]))
            for r in all_rows + holdout_rows
        ),
        default=0.0,
    )
    max_frontier_recon = max(
        (c.max_reconciliation_err_bps_day for c in frontier_cells),
        default=0.0,
    )

    # Identify exact breakeven crossing summary (every cell is stored in cells)
    breakeven_thresholds: dict[str, dict[str, float]] = {}
    for st in FRONTIER_STRATEGIES:
        breakeven_thresholds[st] = {}
        for fm in FRONTIER_FILL_MODELS:
            sub = [
                c
                for c in frontier_cells
                if c.strategy == st
                and c.fill_model == fm
                and c.latency_ms == base_latency_ms
                and abs(c.maker_fee_bps) < 1e-9
            ]
            if sub:
                breakeven_thresholds[st][fm] = sub[0].breakeven_maker_fee_bps

    sha_all_verified = all(
        bool(p.get("checksum_verified", False)) for p in provenance.values()
    )

    multi_regime_summary = {
        "mode": mode,
        "elapsed_seconds": round(elapsed, 2),
        "symbols": list(symbols),
        "splits": splits,
        "n_total_asset_days": len(all_dates) * len(symbols),
        "n_oos_calendar_days": len(splits["oos"]),
        "n_oos_asset_days": len(splits["oos"]) * len(symbols),
        "all_sha256_verified": sha_all_verified,
        "base_config": asdict(base_cons_cfg),
        "frozen_strategy_params": asdict(frozen_params),
        "frozen_alpha_params": asdict(frozen_alpha_params),
        "validation_selection": val_selection,
        "max_reconciliation_error_bps_day": max(max_recon_err, max_frontier_recon),
        "regime_counts": {
            reg: sum(1 for m in regime_meta.values() if m["regime"] == reg)
            for reg in REGIME_ORDER
        },
        "regime_days": regime_meta,
        "calibrations": {s: _calibration_to_dict(c) for s, c in calibrations.items()},
        "alpha_models": {s: alpha_model_to_dict(m) for s, m in alpha_models.items()},
        "m2_private_likelihood": _private_likelihoods_to_dict(m2_cals),
        "fill_edge_models": {
            s: {
                fm: fill_edge_model_to_dict(fill_edge_models[s, fm])
                for fm in FRONTIER_FILL_MODELS
            }
            for s in symbols
        },
        "standalone_oos_ic": [asdict(r) for r in ic_reports],
        "portfolio_oos_conservative": [asdict(s) for s in port_cons_summaries],
        "portfolio_oos_optimistic": [asdict(s) for s in port_opt_summaries],
        "by_symbol_oos_conservative": {
            s: [asdict(x) for x in lst] for s, lst in by_sym_cons.items()
        },
        "by_symbol_oos_optimistic": {
            s: [asdict(x) for x in lst] for s, lst in by_sym_opt.items()
        },
        "by_regime_oos_conservative": {
            reg: [asdict(x) for x in lst] for reg, lst in by_regime_cons.items()
        },
        "by_regime_oos_optimistic": {
            reg: [asdict(x) for x in lst] for reg, lst in by_regime_opt.items()
        },
        "paired_contrasts": [asdict(c) for c in contrasts],
        "turnover_edge_splits": turnover_splits,
        "holdout": holdout_summary,
        "figures": figures,
        "provenance_count": len(provenance),
        "provenance_sha256": {
            k: {
                "bookTicker_sha256": v.get("bookTicker_sha256"),
                "aggTrades_sha256": v.get("aggTrades_sha256"),
                "checksum_verified": v.get("checksum_verified"),
            }
            for k, v in sorted(provenance.items())
        },
    }

    n_positive = sum(1 for c in frontier_cells if c.crosses_breakeven)
    frontier_payload = {
        "mode": mode,
        "symbols": list(symbols),
        "oos_dates": splits["oos"],
        "latencies_ms": list(latencies_ms),
        "maker_fees_bps": list(FRONTIER_MAKER_FEES_BPS),
        "fill_models": list(FRONTIER_FILL_MODELS),
        "strategies": list(FRONTIER_STRATEGIES),
        "max_reconciliation_error_bps_day": max_frontier_recon,
        "component_attribution_bridge": bridge,
        "breakeven_maker_fee_50ms_bps": breakeven_thresholds,
        "n_frontier_cells": len(frontier_cells),
        "n_positive_cells": n_positive,
        "cells": [asdict(c) for c in frontier_cells],
    }

    (out_path / "multi_regime_summary.json").write_text(
        json.dumps(
            _sanitize_json_payload(multi_regime_summary),
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_path / "breakeven_frontier.json").write_text(
        json.dumps(
            _sanitize_json_payload(frontier_payload),
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "multi_regime": multi_regime_summary,
        "frontier": frontier_payload,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 40-day multi-regime alpha study and exact breakeven frontier."
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--cache-dir", default="/tmp/tclt_market_cache")
    parser.add_argument("--out-dir", help="Default: outputs/reproduction/frontier_<mode>")
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument("--replay-workers", type=int, default=8)
    parser.add_argument("--latency-ms", type=int, default=50)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    out = run_multi_regime_frontier_study(
        mode=args.mode,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        max_download_workers=args.download_workers,
        max_replay_workers=args.replay_workers,
        base_latency_ms=args.latency_ms,
        run_figures=not args.no_figures,
    )
    ms = out["multi_regime"]
    fr = out["frontier"]
    print(
        f"Completed multi-regime & frontier study ({ms['mode']}) in "
        f"{ms['elapsed_seconds']}s | OOS={ms['n_oos_calendar_days']}d "
        f"({ms['n_oos_asset_days']} asset-days) | "
        f"max_recon_err={ms['max_reconciliation_error_bps_day']:.2e} | "
        f"positive_frontier_cells={fr['n_positive_cells']}/{fr['n_frontier_cells']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
