"""Bit-level / <1e-12 numerical parity, fallback, and throughput tests for C++20 replay."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

from trade_learning.market import native
from trade_learning.market.calibration import (
    MarketCalibration,
    OnlineToxicityFilter,
    calibrate_on_training_days,
)
from trade_learning.market.data import (
    DayTape,
    load_binance_um_day,
    load_tardis_l2_day,
    make_synthetic_tape,
)
from trade_learning.market.replay import (
    MarketSnapshot,
    PrivateExecutionFeedback,
    QuoteAction,
    ReplayConfig,
    ReplayResult,
    build_replay_index,
    run_replay,
)
from trade_learning.market.strategies import (
    BayesianHMMCarteaJaimungalStrategy,
    StaticTouchStrategy,
    StrategyParams,
    _build_quotes_from_reservation,
    _glft_half_spread_bps,
    build_strategy_ladder,
)

PARITY_TOL = 1e-12


def _make_synthetic_l2_tape(duration_s: int = 900, seed: int = 404) -> DayTape:
    """Build a realistic deterministic 5-level L2 synthetic tape."""
    base = make_synthetic_tape(duration_s, symbol="ETHUSDT", date="2024-01-01", seed=seed)
    nq = len(base.quote_ts_ms)
    tick = base.tick_size
    offsets = np.arange(5, dtype=np.float64)[None, :] * tick
    l2_bp = np.round(base.bid_px[:, None] - offsets, 8)
    l2_ap = np.round(base.ask_px[:, None] + offsets, 8)
    rng = np.random.default_rng(seed + 1)
    scale = rng.uniform(0.6, 2.5, size=(nq, 5))
    l2_bq = np.empty((nq, 5), dtype=np.float64)
    l2_aq = np.empty((nq, 5), dtype=np.float64)
    l2_bq[:, 0] = base.bid_qty
    l2_aq[:, 0] = base.ask_qty
    l2_bq[:, 1:] = base.bid_qty[:, None] * scale[:, 1:]
    l2_aq[:, 1:] = base.ask_qty[:, None] * scale[:, 1:]
    return DayTape(
        symbol=base.symbol,
        date=base.date,
        source="synthetic_l2",
        tick_size=tick,
        quote_ts_ms=base.quote_ts_ms,
        bid_px=base.bid_px,
        bid_qty=base.bid_qty,
        ask_px=base.ask_px,
        ask_qty=base.ask_qty,
        trade_ts_ms=base.trade_ts_ms,
        trade_px=base.trade_px,
        trade_qty=base.trade_qty,
        trade_side=base.trade_side,
        l2_bid_px=l2_bp,
        l2_bid_qty=l2_bq,
        l2_ask_px=l2_ap,
        l2_ask_qty=l2_aq,
    )


def _assert_results_parity(
    r_py: ReplayResult,
    r_cpp: ReplayResult,
    *,
    tol: float = PARITY_TOL,
    check_fills: bool = True,
) -> float:
    """Assert strict numerical & structural parity; return max float discrepancy."""
    assert r_py.symbol == r_cpp.symbol
    assert r_py.date == r_cpp.date
    assert r_py.strategy == r_cpp.strategy
    assert r_py.n_steps == r_cpp.n_steps
    assert r_py.maker_fills == r_cpp.maker_fills
    assert r_py.taker_fills == r_cpp.taker_fills
    assert r_py.latency_pickoff_fills == r_cpp.latency_pickoff_fills
    assert r_py.submitted_sides == r_cpp.submitted_sides
    assert r_py.gtx_rejects == r_cpp.gtx_rejects
    assert r_py.terminal_inventory_clips == r_cpp.terminal_inventory_clips
    assert r_py.max_abs_inventory_clips == r_cpp.max_abs_inventory_clips

    max_diff = 0.0
    for fld in (
        "clip_qty",
        "capital_usd",
        "traded_notional_usd",
        "net_pnl_usd",
        "reconciled_pnl_usd",
        "reconciliation_error_usd",
        "spread_capture_usd",
        "markout_pnl_usd",
        "residual_inventory_pnl_usd",
        "fees_usd",
        "liquidation_cost_usd",
        "net_pnl_bps_day",
        "net_pnl_bps_notional",
        "spread_capture_bps_notional",
        "markout_bps_notional",
        "residual_inventory_bps_notional",
        "fees_bps_notional",
        "liquidation_bps_notional",
        "reconciliation_error_bps_day",
        "fill_rate",
        "mean_abs_inventory_clips",
        "avg_holding_time_s",
    ):
        a = float(getattr(r_py, fld))
        b = float(getattr(r_cpp, fld))
        scale = max(1.0, abs(a), abs(b))
        err = abs(a - b)
        rel_or_abs = err / scale
        max_diff = max(max_diff, err)
        assert rel_or_abs < tol, f"{fld} mismatch: py={a!r} vs cpp={b!r} (err={err:.3e})"

    assert r_py.markout_curve_bps.keys() == r_cpp.markout_curve_bps.keys()
    for h in r_py.markout_curve_bps:
        err = abs(r_py.markout_curve_bps[h] - r_cpp.markout_curve_bps[h])
        max_diff = max(max_diff, err)
        assert err < tol, f"markout_curve[{h}] mismatch: err={err:.3e}"

    assert r_py.markout_by_depth_bps.keys() == r_cpp.markout_by_depth_bps.keys()
    for bucket in r_py.markout_by_depth_bps:
        for h in r_py.markout_by_depth_bps[bucket]:
            err = abs(
                r_py.markout_by_depth_bps[bucket][h]
                - r_cpp.markout_by_depth_bps[bucket][h]
            )
            max_diff = max(max_diff, err)
            assert err < tol, f"markout_by_depth[{bucket}][{h}] mismatch: err={err:.3e}"

    if r_py.trace is not None or r_cpp.trace is not None:
        assert r_py.trace is not None and r_cpp.trace is not None
        assert np.array_equal(r_py.trace["ts_ms"], r_cpp.trace["ts_ms"])
        assert np.array_equal(
            r_py.trace["inventory_clips"], r_cpp.trace["inventory_clips"]
        )
        mtm_err = float(
            np.max(np.abs(r_py.trace["mtm_pnl_usd"] - r_cpp.trace["mtm_pnl_usd"]))
        )
        max_diff = max(max_diff, mtm_err)
        assert mtm_err < 1e-10, f"trace mtm_pnl_usd mismatch: {mtm_err:.3e}"

    if check_fills:
        assert len(r_py.fills) == len(r_cpp.fills)
        for fp, fc in zip(r_py.fills, r_cpp.fills):
            assert fp.ts_ms == fc.ts_ms
            assert fp.side == fc.side
            assert fp.is_maker == fc.is_maker
            assert fp.is_latency_pickoff == fc.is_latency_pickoff
            assert abs(fp.qty - fc.qty) < tol
            assert abs(fp.price - fc.price) < tol
            assert abs(fp.mid_at_fill - fc.mid_at_fill) < tol
            assert abs(fp.fee_usd - fc.fee_usd) < tol
            assert abs(fp.depth_bps - fc.depth_bps) < tol
            for h, v_py in fp.markout_bps_by_horizon.items():
                assert abs(v_py - fc.markout_bps_by_horizon[h]) < tol

    return max_diff


def test_cpp_extension_loaded() -> None:
    """Compiled C++20 extension must be loaded and advertised."""
    assert native.HAS_CPP_EXT is True
    assert native.BACKEND == "cpp"


def test_build_replay_index_parity_l1_l2_and_empty_trades() -> None:
    """Single-pass C++20 build_replay_index matches Python across all 24 arrays."""
    tapes = [
        make_synthetic_tape(600, seed=31),
        _make_synthetic_l2_tape(600, seed=32),
        # Edge case: zero trades on tape
        DayTape(
            symbol="BTCUSDT",
            date="2024-01-01",
            source="empty_trades",
            tick_size=0.1,
            quote_ts_ms=np.arange(0, 10_000, 100, dtype=np.int64),
            bid_px=np.full(100, 40_000.0),
            bid_qty=np.full(100, 5.0),
            ask_px=np.full(100, 40_000.5),
            ask_qty=np.full(100, 5.0),
            trade_ts_ms=np.empty(0, dtype=np.int64),
            trade_px=np.empty(0, dtype=np.float64),
            trade_qty=np.empty(0, dtype=np.float64),
            trade_side=np.empty(0, dtype=np.int8),
        ),
    ]
    fields = (
        "decision_ts",
        "q_idx",
        "tr_start",
        "tr_end",
        "bid_px",
        "bid_qty",
        "ask_px",
        "ask_qty",
        "mid_px",
        "spread_px",
        "spread_bps",
        "l1_imbalance",
        "microprice_skew_bps",
        "mid_ret_bps",
        "buy_vol",
        "sell_vol",
        "trade_count",
        "vol_imbalance",
        "sweep_intensity_ticks",
        "public_1s_impact_bps",
        "_fwd_min_sell_px",
        "_fwd_max_buy_px",
        "_fwd_tr_start",
        "_fwd_tr_end",
    )
    for interval_ms in (500, 1_000):
        for tape in tapes:
            idx_py = build_replay_index(tape, interval_ms, backend="python")
            idx_cpp = build_replay_index(tape, interval_ms, backend="cpp")
            for fld in fields:
                a = getattr(idx_py, fld)
                b = getattr(idx_cpp, fld)
                if np.issubdtype(a.dtype, np.floating):
                    assert np.array_equal(np.isfinite(a), np.isfinite(b))
                    mask = np.isfinite(a)
                    if np.any(mask):
                        diff = float(np.max(np.abs(a[mask] - b[mask])))
                        assert diff < PARITY_TOL, f"{fld} diff={diff:.3e}"
                else:
                    assert np.array_equal(a, b), f"exact mismatch on {fld}"


def test_builtin_strategies_parity_across_modes_latencies_fees_and_l2() -> None:
    """Strict <1e-12 parity across B0..M2, fill models, latencies, fees, and L2."""
    train_tape = make_synthetic_tape(900, seed=101, toxic_regime_prob=0.25)
    test_l1 = make_synthetic_tape(900, seed=202, toxic_regime_prob=0.30)
    test_l2 = _make_synthetic_l2_tape(900, seed=303)

    cal = calibrate_on_training_days([build_replay_index(train_tape, 1_000)])
    idx_l1 = build_replay_index(test_l1, 1_000)
    idx_l2 = build_replay_index(test_l2, 1_000)

    # 1. Full strategy ladder x fill_model x fee tier x queue_cancel_fraction on L1 & L2
    configs = [
        ReplayConfig(latency_ms=0, fill_model="conservative", maker_fee_bps=-0.5),
        ReplayConfig(
            latency_ms=50,
            fill_model="conservative",
            maker_fee_bps=0.0,
            queue_cancel_fraction=0.25,
            record_trace=True,
        ),
        ReplayConfig(
            latency_ms=100,
            fill_model="optimistic",
            maker_fee_bps=1.0,
            taker_fee_bps=4.0,
            gtx_post_only=False,
        ),
        ReplayConfig(latency_ms=250, fill_model="conservative", maker_fee_bps=2.0),
    ]
    # Also exercise emergency_taker_frac < 1.0 so taker clips fire in M1/M2
    params_with_taker = StrategyParams(emergency_taker_frac=0.6)

    for idx in (idx_l1, idx_l2):
        for cfg in configs:
            py_ladder = build_strategy_ladder(
                cal, params=params_with_taker, record_hmm_beliefs=True
            )
            cpp_ladder = build_strategy_ladder(
                cal, params=params_with_taker, record_hmm_beliefs=True
            )
            for s_py, s_cpp in zip(py_ladder, cpp_ladder):
                r_py = run_replay(idx, s_py, cfg, backend="python")
                r_cpp = run_replay(idx, s_cpp, cfg, backend="cpp")
                _assert_results_parity(r_py, r_cpp)
                assert abs(r_cpp.reconciliation_error_usd) < 1e-10
                # Verify belief history & filter state parity for HMM strategies
                if isinstance(s_py, BayesianHMMCarteaJaimungalStrategy) and isinstance(
                    s_cpp, BayesianHMMCarteaJaimungalStrategy
                ):
                    b_py = np.asarray(s_py.belief_history)
                    b_cpp = np.asarray(s_cpp.belief_history)
                    assert b_py.shape == b_cpp.shape
                    assert float(np.max(np.abs(b_py - b_cpp))) < PARITY_TOL
                    assert (
                        float(np.max(np.abs(s_py.filter.belief - s_cpp.filter.belief)))
                        < PARITY_TOL
                    )
                    assert (
                        float(
                            np.max(
                                np.abs(s_py.filter.log_belief - s_cpp.filter.log_belief)
                            )
                        )
                        < PARITY_TOL
                    )

    # 2. Additional fine latency grid (5ms, 20ms) and non-zero StaticTouch offset
    for lat in (5, 20):
        cfg = ReplayConfig(latency_ms=lat, fill_model="conservative", maker_fee_bps=-1.0)
        r_py = run_replay(idx_l1, StaticTouchStrategy(offset_bps=0.5), cfg, backend="python")
        r_cpp = run_replay(idx_l1, StaticTouchStrategy(offset_bps=0.5), cfg, backend="cpp")
        _assert_results_parity(r_py, r_cpp)

    # 3. record_fills=False matches record_fills=True on all aggregate metrics
    cfg_nf = ReplayConfig(latency_ms=50, fill_model="conservative", maker_fee_bps=0.0)
    r_full = run_replay(
        idx_l1, build_strategy_ladder(cal)[5], cfg_nf, backend="cpp", record_fills=True
    )
    r_fast = run_replay(
        idx_l1, build_strategy_ladder(cal)[5], cfg_nf, backend="cpp", record_fills=False
    )
    assert r_fast.fills == ()
    _assert_results_parity(r_full, r_fast, check_fills=False)


@pytest.mark.parametrize("seed", [21, 26])
@pytest.mark.parametrize("feedback_ms", [500, 1_000])
def test_private_markout_order_matches_fills_in_both_backends(
    seed: int, feedback_ms: int
) -> None:
    """Parity alone cannot catch an ordering error that both backends share.

    Rebuild M2's markout average from the recorded fills in time order. On these
    tapes an ask fills before the bid of the same step close to the end of the
    run, so the wrong order still shows in the final average.
    """
    train = build_replay_index(make_synthetic_tape(1_800, seed=1), 1_000)
    cal = calibrate_on_training_days([train])
    tape = make_synthetic_tape(600, seed=seed)
    index = build_replay_index(tape, 1_000)
    mid = 0.5 * (tape.bid_px + tape.ask_px)
    cfg = ReplayConfig(fill_model="optimistic", feedback_markout_ms=feedback_ms)
    beliefs = {}
    for backend in ("python", "cpp"):
        strategy = BayesianHMMCarteaJaimungalStrategy(
            cal, use_private_feedback=True, record_beliefs=True
        )
        result = run_replay(index, strategy, cfg, backend=backend)
        booked = [fill for fill in result.fills if fill.is_maker]
        assert any(b.ts_ms < a.ts_ms for a, b in zip(booked, booked[1:]))
        average = 0.0
        for fill in sorted(booked, key=lambda f: (f.ts_ms, -f.side)):
            matures = fill.ts_ms + feedback_ms
            if matures > index.decision_ts[-1]:
                continue
            later = mid[np.searchsorted(tape.quote_ts_ms, matures, side="right") - 1]
            markout = fill.side * 1e4 * (later - fill.mid_at_fill) / fill.mid_at_fill
            average = 0.25 * float(np.clip(markout, -20.0, 20.0)) + 0.75 * average
        assert strategy.filter.private_markout_ewma == pytest.approx(average, abs=1e-10), backend
        beliefs[backend] = np.asarray(strategy.belief_history)
    assert float(np.max(np.abs(beliefs["python"] - beliefs["cpp"]))) < PARITY_TOL


def test_precomputed_quotes_cpp_parity() -> None:
    """replay_precomputed_quotes_cpp must match Python reference to <1e-12."""
    tape = _make_synthetic_l2_tape(600, seed=505)
    idx = build_replay_index(tape, 1_000)
    n = len(idx.decision_ts)
    rng = np.random.default_rng(77)

    # Mix touch bids, L2-deep bids, crossing bids (GTX), NaNs, cancels, and taker clips
    bid_px = idx.bid_px - rng.choice([0.0, tape.tick_size, -tape.tick_size], size=n)
    ask_px = idx.ask_px + rng.choice([0.0, tape.tick_size, -tape.tick_size], size=n)
    bid_px[rng.random(n) < 0.05] = np.nan
    quote_bid = (rng.random(n) > 0.15).astype(np.int8)
    quote_ask = (rng.random(n) > 0.15).astype(np.int8)
    cancel_flag = (rng.random(n) < 0.10).astype(np.int8)
    taker_clips = np.zeros(n, dtype=np.int32)
    taker_clips[rng.random(n) < 0.02] = 1
    taker_clips[rng.random(n) < 0.02] = -1

    class _PyPrecomputed:
        name = "PrecomputedRef"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            k = snap.step
            tk = int(taker_clips[k])
            if cancel_flag[k]:
                return QuoteAction(taker_clips=tk)
            bp = float(bid_px[k]) if (quote_bid[k] and np.isfinite(bid_px[k])) else None
            ap = float(ask_px[k]) if (quote_ask[k] and np.isfinite(ask_px[k])) else None
            return QuoteAction(
                bid_px=bp,
                ask_px=ap,
                bid_clips=1 if bp is not None else 0,
                ask_clips=1 if ap is not None else 0,
                taker_clips=tk,
            )

    for lat in (0, 50):
        for fm in ("conservative", "optimistic"):
            cfg = ReplayConfig(
                latency_ms=lat,
                fill_model=fm,
                maker_fee_bps=-0.5,
                record_trace=True,
            )
            r_py = run_replay(idx, _PyPrecomputed(), cfg, backend="python")
            r_cpp = native.replay_precomputed_quotes_cpp(
                idx,
                bid_px,
                ask_px,
                quote_bid=quote_bid,
                quote_ask=quote_ask,
                cancel_flag=cancel_flag,
                taker_clips=taker_clips,
                config=cfg,
                strategy_name="PrecomputedRef",
            )
            _assert_results_parity(r_py, r_cpp)


def test_reservation_schedule_and_extensible_hooks_parity() -> None:
    """Verify replay_reservation_schedule_cpp and replay_strategy_cpp alpha/skew hooks."""
    train_tape = make_synthetic_tape(600, seed=601, toxic_regime_prob=0.30)
    test_tape = make_synthetic_tape(600, seed=602, toxic_regime_prob=0.35)
    cal = calibrate_on_training_days([build_replay_index(train_tape, 1_000)])
    idx = build_replay_index(test_tape, 1_000)
    n = len(idx.decision_ts)
    rng = np.random.default_rng(603)

    # Part A: replay_reservation_schedule_cpp parity
    base_res = rng.normal(0.0, 1.5, size=n)
    inv_skew = rng.uniform(0.1, 0.8, size=n)
    hs_bid = rng.uniform(0.4, 4.0, size=n)
    hs_ask = rng.uniform(0.4, 4.0, size=n)
    allow_bid_mode = rng.choice([0, 1, 2], size=n, p=[0.1, 0.7, 0.2]).astype(np.int8)
    allow_ask_mode = rng.choice([0, 1, 2], size=n, p=[0.1, 0.7, 0.2]).astype(np.int8)
    emerg_frac = 0.7

    class _PySchedule:
        name = "ResSchedRef"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            k = snap.step
            q = snap.inventory_clips
            rs = float(base_res[k]) - q * float(inv_skew[k])
            ab = allow_bid_mode[k] == 1 or (allow_bid_mode[k] == 2 and q < 0)
            aa = allow_ask_mode[k] == 1 or (allow_ask_mode[k] == 2 and q > 0)
            tk = 0
            if abs(q) >= math.ceil(emerg_frac * snap.max_inventory_clips):
                tk = -1 if q > 0 else 1
            return _build_quotes_from_reservation(
                snap,
                rs,
                float(hs_bid[k]),
                float(hs_ask[k]),
                allow_bid=ab,
                allow_ask=aa,
                taker_clips=tk,
            )

    cfg = ReplayConfig(latency_ms=50, fill_model="conservative", record_trace=True)
    r_sched_py = run_replay(idx, _PySchedule(), cfg, backend="python")
    r_sched_cpp = native.replay_reservation_schedule_cpp(
        idx,
        base_res,
        inv_skew,
        hs_bid,
        hs_ask,
        allow_bid_mode=allow_bid_mode,
        allow_ask_mode=allow_ask_mode,
        emergency_taker_frac=emerg_frac,
        config=cfg,
        strategy_name="ResSchedRef",
    )
    _assert_results_parity(r_sched_py, r_sched_cpp)

    # Part B: replay_strategy_cpp extensible hooks (extra_alpha_bps, dir_signal,
    # asym_toxic_skew, one_sided_toxic_pull) parity vs exact Python reference
    extra_alpha = rng.normal(0.0, 2.0, size=n)
    dir_sig = np.clip(rng.normal(0.0, 0.8, size=n), -1.0, 1.0)
    ea_weight = 1.25
    asym_skew = 0.80
    params = StrategyParams(toxic_pull_threshold=0.35, toxic_hard_threshold=0.55)

    class _PyExtensibleHMM:
        name = "M4_ExtRef"

        def __init__(self, c: MarketCalibration, p: StrategyParams) -> None:
            self.cal = c
            self.params = p
            self.flt = OnlineToxicityFilter(c.hmm, dt_s=1.0, use_private_feedback=False)

        def reset(self, symbol: str, tick_size: float) -> None:
            self.flt.reset()

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            self.flt.update(snap, fb)
            p = self.params
            flt = self.flt
            p_toxic = flt.toxic_prob
            sig_g = self.cal.sigma_bps_per_sqrt_s
            sigma_t = max(
                flt.expected_sigma_bps,
                min(max(flt.sigma_10s_bps, 0.25 * sig_g), 4.0 * sig_g),
            )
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
            alpha_bps = self.cal.predict_alpha_bps(
                snap.l1_imbalance,
                snap.microprice_skew_bps,
                flt.ewma_ofi_5s,
                flt.ewma_ret_3s,
            )
            pred_dir = min(max(float(dir_sig[snap.step]), -1.0), 1.0)
            hs_bid, hs_ask = hs_base, hs_base
            if asym_skew > 0.0 and pred_dir != 0.0:
                pressure = p_toxic * abs(pred_dir)
                wide = min(
                    max(hs_base * (1.0 + asym_skew * pressure), p.min_half_spread_bps),
                    p.max_half_spread_bps,
                )
                tight = min(
                    max(
                        hs_base * max(0.5, 1.0 - 0.5 * asym_skew * pressure),
                        p.min_half_spread_bps,
                    ),
                    p.max_half_spread_bps,
                )
                if pred_dir > 0.0:
                    hs_ask, hs_bid = wide, tight
                else:
                    hs_bid, hs_ask = wide, tight
            q = snap.inventory_clips
            res_shift = (
                p.alpha_weight * alpha_bps
                - q * gamma_t * (sigma_t * sigma_t) * p.tau_eff_s
                + ea_weight * float(extra_alpha[snap.step])
            )
            allow_bid, allow_ask = True, True
            if p_toxic >= p.toxic_hard_threshold:
                if abs(pred_dir) > p.l1_side_filter:
                    if pred_dir > 0.0:
                        allow_ask = q > 0
                        allow_bid = True
                    else:
                        allow_bid = q < 0
                        allow_ask = True
                else:
                    allow_bid = q < 0
                    allow_ask = q > 0
            elif p_toxic >= p.toxic_pull_threshold:
                if pred_dir > p.l1_side_filter and q <= 0:
                    allow_ask = False
                elif pred_dir < -p.l1_side_filter and q >= 0:
                    allow_bid = False
            return _build_quotes_from_reservation(
                snap, res_shift, hs_bid, hs_ask, allow_bid=allow_bid, allow_ask=allow_ask
            )

    r_ext_py = run_replay(idx, _PyExtensibleHMM(cal, params), cfg, backend="python")
    r_ext_cpp = native.replay_strategy_cpp(
        idx,
        "M1_PublicHMM_CJ",
        calibration=cal,
        params=params,
        config=cfg,
        extra_alpha_bps=extra_alpha,
        extra_alpha_weight=ea_weight,
        dir_signal=dir_sig,
        asym_toxic_skew=asym_skew,
        one_sided_toxic_pull=True,
        result_strategy_name="M4_ExtRef",
    )
    _assert_results_parity(r_ext_py, r_ext_cpp)


def test_graceful_python_fallback_and_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clean fallback when C++ extension is shadowed and explicit error paths."""
    tape = make_synthetic_tape(200, seed=701)
    idx_cpp = build_replay_index(tape, 1_000, backend="cpp")
    cfg = ReplayConfig(latency_ms=50)
    r_cpp = run_replay(idx_cpp, StaticTouchStrategy(), cfg, backend="cpp")

    with pytest.raises(ValueError, match="Unsupported backend"):
        build_replay_index(tape, 1_000, backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported backend"):
        run_replay(idx_cpp, StaticTouchStrategy(), cfg, backend="invalid")  # type: ignore[arg-type]

    class _CustomStrat:
        name = "CustomOnly"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            return QuoteAction()

    # Custom strategy transparently falls back to Python under backend="auto"
    r_custom = run_replay(idx_cpp, _CustomStrat(), cfg, backend="auto")
    assert r_custom.maker_fills == 0
    # Explicit backend="cpp" rejects non-built-in strategy cleanly
    with pytest.raises(TypeError, match="not a built-in C\\+\\+20 strategy"):
        run_replay(idx_cpp, _CustomStrat(), cfg, backend="cpp")

    # Simulate environment where _fast_replay extension failed to build / is missing
    monkeypatch.setattr(native, "HAS_CPP_EXT", False)
    monkeypatch.setattr(native, "_fast_replay", None)

    idx_fb = build_replay_index(tape, 1_000, backend="auto")
    r_fb = run_replay(idx_fb, StaticTouchStrategy(), cfg, backend="auto")
    _assert_results_parity(r_fb, r_cpp)

    with pytest.raises(RuntimeError, match="not built or unavailable"):
        build_replay_index(tape, 1_000, backend="cpp")
    with pytest.raises(RuntimeError, match="not built or unavailable"):
        run_replay(idx_fb, StaticTouchStrategy(), cfg, backend="cpp")


REPO_ROOT = Path(__file__).resolve().parents[1]


def _parity_cache(
    stem: str,
    project: Path = REPO_ROOT / "data" / "cache",
    legacy: Path = Path("/tmp/tclt_market_cache"),
) -> Path | None:
    """Only explicit online runs may hand an incomplete entry to a downloader."""
    if os.environ.get("TCLT_FETCH_PARITY") == "1":
        return project
    for cache in (project, legacy):
        path = cache / "parsed" / stem
        if path.with_suffix(".npz").is_file() and path.with_suffix(".json").is_file():
            return cache
    return None


# The published study no longer replays L2 days, so their expected data is kept here.
_TARDIS_L2_PROVENANCE = {
    "BTCUSDT_2024-01-01": {
        "book_snapshot_5_sha256": "e777c8ffecb6106aa029be30b4606fdc7409863e6f34b677d550b5855aa289ab",
        "book_snapshot_5_retained_rows": 781_141,
        "trades_sha256": "8387c9d605f986bb6bde754735f5f9c2440ec76908f0d143af1b9282cefe981a",
        "trades_coalesced_rows": 956_566,
    },
}


def _check_market_day(tape: DayTape, date: str, *, l2: bool = False) -> None:
    """Match the raw archive hashes and the parsed event counts."""
    assert (tape.symbol, tape.date, tape.has_l2) == ("BTCUSDT", date, l2)
    summary = REPO_ROOT / "results" / "market" / "summary.json"
    published = json.loads(summary.read_text(encoding="utf-8"))["provenance"]["binance_um"]
    expected = (_TARDIS_L2_PROVENANCE if l2 else published)[f"BTCUSDT_{date}"]
    quotes, trades = ("book_snapshot_5", "trades") if l2 else ("bookTicker", "aggTrades")
    for stream in (quotes, trades):
        key = f"{stream}_sha256"
        assert tape.provenance[key] == expected[key]
    assert len(tape.quote_ts_ms) == expected[f"{quotes}_retained_rows"]
    assert len(tape.trade_ts_ms) == expected[f"{trades}_coalesced_rows"]


def test_parity_cache_requires_both_files_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, legacy = tmp_path / "data", tmp_path / "legacy"
    stem = "binance_um/BTCUSDT_2023-08-12_g100"
    monkeypatch.delenv("TCLT_FETCH_PARITY", raising=False)
    for cache in (project, legacy):
        (cache / "parsed" / stem).parent.mkdir(parents=True)
    (project / "parsed" / stem).with_suffix(".npz").touch()
    (legacy / "parsed" / stem).with_suffix(".json").touch()
    assert _parity_cache(stem, project, legacy) is None
    (legacy / "parsed" / stem).with_suffix(".npz").touch()
    assert _parity_cache(stem, project, legacy) == legacy
    (project / "parsed" / stem).with_suffix(".json").touch()
    assert _parity_cache(stem, project, legacy) == project
    monkeypatch.setenv("TCLT_FETCH_PARITY", "1")
    assert _parity_cache("uncached", project, legacy) == project


def test_real_cached_days_parity_if_available() -> None:
    """Run offline with cached days, or require both feeds with TCLT_FETCH_PARITY=1."""
    train = _parity_cache("binance_um/BTCUSDT_2023-08-12_g100")
    replay = _parity_cache("binance_um/BTCUSDT_2023-08-17_g100")
    if train is None or replay is None:
        pytest.skip("Missing BTCUSDT days in data/cache. Set TCLT_FETCH_PARITY=1 to fetch them.")

    tape_tr = load_binance_um_day("BTCUSDT", "2023-08-12", cache_dir=train, keep_raw=True)
    tape_te = load_binance_um_day("BTCUSDT", "2023-08-17", cache_dir=replay, keep_raw=True)
    _check_market_day(tape_tr, "2023-08-12")
    _check_market_day(tape_te, "2023-08-17")
    cal = calibrate_on_training_days([build_replay_index(tape_tr, 1_000)])
    idx_te = build_replay_index(tape_te, 1_000)
    cfg = ReplayConfig(latency_ms=50, fill_model="conservative", maker_fee_bps=0.0)

    # Check M2 (the richest HMM + private execution feedback path) on full 3.5M-event day
    r_py = run_replay(idx_te, build_strategy_ladder(cal)[5], cfg, backend="python")
    r_cpp = run_replay(idx_te, build_strategy_ladder(cal)[5], cfg, backend="cpp")
    _assert_results_parity(r_py, r_cpp)

    tardis = _parity_cache("tardis_l2/binance-futures_BTCUSDT_2024-01-01_g100")
    if tardis is not None:
        tape_l2 = load_tardis_l2_day("BTCUSDT", "2024-01-01", cache_dir=tardis, keep_raw=True)
        _check_market_day(tape_l2, "2024-01-01", l2=True)
        idx_l2 = build_replay_index(tape_l2, 1_000)
        r_l2_py = run_replay(
            idx_l2, build_strategy_ladder(cal)[5], cfg, backend="python"
        )
        r_l2_cpp = run_replay(idx_l2, build_strategy_ladder(cal)[5], cfg, backend="cpp")
        _assert_results_parity(r_l2_py, r_l2_cpp)


def test_cpp_speedup_at_least_15x() -> None:
    """C++20 replay must deliver >= 15x speedup over pure-Python reference.

    Both paths are single-threaded, so CPU time measures the same ratio as wall
    time without failing when other processes compete for the cores.
    """
    train_tape = make_synthetic_tape(1_200, seed=901, toxic_regime_prob=0.25)
    bench_tape = make_synthetic_tape(10_800, seed=902, toxic_regime_prob=0.25)
    cal = calibrate_on_training_days([build_replay_index(train_tape, 1_000)])
    idx = build_replay_index(bench_tape, 1_000)
    cfg = ReplayConfig(latency_ms=50, fill_model="conservative", maker_fee_bps=0.0)

    # Warm up both paths once
    run_replay(idx, build_strategy_ladder(cal)[5], cfg, backend="cpp")

    t0 = time.process_time()
    r_py = run_replay(idx, build_strategy_ladder(cal)[5], cfg, backend="python")
    t_py = time.process_time() - t0

    # Average 5 C++ runs to eliminate timer jitter on sub-5ms executions
    t0 = time.process_time()
    r_cpp: ReplayResult | None = None
    for _ in range(5):
        r_cpp = run_replay(idx, build_strategy_ladder(cal)[5], cfg, backend="cpp")
    t_cpp = (time.process_time() - t0) / 5.0

    assert r_cpp is not None
    _assert_results_parity(r_py, r_cpp)
    speedup = t_py / t_cpp
    assert speedup >= 15.0, (
        f"Expected >= 15x C++20 speedup on M2_ExecFeedbackHMM_CJ, "
        f"got {speedup:.1f}x (py={t_py * 1e3:.2f}ms, cpp={t_cpp * 1e3:.2f}ms)"
    )

    # Also verify precomputed-quotes C++ kernel delivers >= 15x speedup
    bid_px = idx.bid_px.copy()
    ask_px = idx.ask_px.copy()

    class _TouchPy:
        name = "TouchBench"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            return QuoteAction(
                bid_px=snap.bid_px, ask_px=snap.ask_px, bid_clips=1, ask_clips=1
            )

    t0 = time.process_time()
    rp_py = run_replay(idx, _TouchPy(), cfg, backend="python", record_fills=False)
    tp_py = time.process_time() - t0

    t0 = time.process_time()
    rp_cpp: ReplayResult | None = None
    for _ in range(5):
        rp_cpp = native.replay_precomputed_quotes_cpp(
            idx, bid_px, ask_px, config=cfg, strategy_name="TouchBench", record_fills=False
        )
    tp_cpp = (time.process_time() - t0) / 5.0
    assert rp_cpp is not None
    _assert_results_parity(rp_py, rp_cpp, check_fills=False)
    precomp_speedup = tp_py / tp_cpp
    assert precomp_speedup >= 15.0, (
        f"Expected >= 15x C++20 speedup on replay_precomputed_quotes_cpp, "
        f"got {precomp_speedup:.1f}x"
    )
