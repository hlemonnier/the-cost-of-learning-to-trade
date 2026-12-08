"""Adversarial causality, cross-asset lead-lag, Hawkes, M3/M4, and frontier tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from trade_learning.market.alpha import (
    DayAlphaSignals,
    compute_cks_ofi,
    compute_cross_asset_btc_features,
    compute_day_forward_returns_bps,
    compute_hawkes_intensity,
    compute_mid_return_horizons,
    compute_trade_imbalance_horizons,
    evaluate_signal_ic_across_days,
    fit_microstructure_alpha_model,
)
from trade_learning.market.backtest import _result_to_compact_dict
from trade_learning.market.calibration import calibrate_on_training_days
from trade_learning.market.data import DayTape, make_synthetic_tape
from trade_learning.market.frontier import (
    FRONTIER_MAKER_FEES_BPS,
    _sanitize_json_payload,
    build_component_attribution_bridge,
    build_m3_m4_reservation_schedules,
    classify_market_day_regime,
    evaluate_frontier_cell_from_rows,
    multi_regime_study_dates,
    run_reservation_schedule,
)
from trade_learning.market.native import HAS_CPP_EXT
from trade_learning.market.replay import (
    MarketSnapshot,
    PrivateExecutionFeedback,
    QuoteAction,
    ReplayConfig,
    build_replay_index,
    run_replay,
)
from trade_learning.market.strategies import (
    AlphaStrategyParams,
    AsymSkewLeadLagHMMStrategy,
    LeadLagHMMCarteaJaimungalStrategy,
    StrategyParams,
    build_extended_strategy_ladder,
)


def _scramble_tape_strictly_after(tape: DayTape, cut_ts: int) -> DayTape:
    """Wildly scramble ALL quotes and trades with timestamp strictly > cut_ts."""
    q_after = tape.quote_ts_ms > cut_ts
    t_after = tape.trade_ts_ms > cut_ts
    bp = tape.bid_px.copy()
    ap = tape.ask_px.copy()
    bq = tape.bid_qty.copy()
    aq = tape.ask_qty.copy()
    bp[q_after] *= 3.0
    ap[q_after] *= 3.0
    bq[q_after] *= 80.0
    aq[q_after] *= 0.01

    tp = tape.trade_px.copy()
    tq = tape.trade_qty.copy()
    ts = tape.trade_side.copy()
    tp[t_after] *= 3.0
    tq[t_after] *= 120.0
    ts[t_after] = -ts[t_after]

    return DayTape(
        symbol=tape.symbol,
        date=tape.date,
        source=tape.source,
        tick_size=tape.tick_size,
        quote_ts_ms=tape.quote_ts_ms,
        bid_px=bp,
        bid_qty=bq,
        ask_px=ap,
        ask_qty=aq,
        trade_ts_ms=tape.trade_ts_ms,
        trade_px=tp,
        trade_qty=tq,
        trade_side=ts,
    )


def _make_lead_lag_pair(
    n_seconds: int = 500, *, seed: int = 42, lag_steps: int = 2
) -> tuple[DayTape, DayTape]:
    """Generate a synthetic (BTCUSDT, ETHUSDT) pair where BTC causally leads ETH."""
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000_000
    step_ms = 200
    n_q = n_seconds * (1_000 // step_ms) + 1
    q_ts = t0 + np.arange(n_q, dtype=np.int64) * step_ms

    btc_shocks = rng.normal(0.0, 0.00018, size=n_q)
    # Causal AR(1) momentum in BTC + lagged transmission to ETH
    btc_ret = np.zeros(n_q, dtype=np.float64)
    eth_ret = np.zeros(n_q, dtype=np.float64)
    for i in range(1, n_q):
        btc_ret[i] = 0.25 * btc_ret[i - 1] + btc_shocks[i]
        lead_src = btc_ret[i - lag_steps] if i >= lag_steps else 0.0
        eth_ret[i] = 0.65 * lead_src + rng.normal(0.0, 0.00010)

    btc_mid = 30_000.0 * np.exp(np.cumsum(btc_ret))
    eth_mid = 2_000.0 * np.exp(np.cumsum(eth_ret))

    def _tape_from_mid(sym: str, mid: np.ndarray, tick: float, half_sp: float) -> DayTape:
        bp = np.floor((mid - half_sp) / tick) * tick
        ap = np.maximum(bp + tick, np.ceil((mid + half_sp) / tick) * tick)
        # Order book imbalance aligned with causal past shock
        imb = np.tanh(3_000.0 * np.diff(mid, prepend=mid[0]) / mid)
        bq = 10.0 * (1.0 + 0.6 * imb)
        aq = 10.0 * (1.0 - 0.6 * imb)
        # Signed trades every 250ms strictly aligned with past move
        t_ts = t0 + np.arange(1, n_seconds * 4, dtype=np.int64) * 250
        q_pos = np.clip(np.searchsorted(q_ts, t_ts, side="right") - 1, 0, n_q - 1)
        p_buy = np.clip(0.5 + 0.35 * imb[q_pos], 0.05, 0.95)
        side = np.where(rng.random(len(t_ts)) < p_buy, 1, -1).astype(np.int8)
        t_px = np.where(side > 0, ap[q_pos], bp[q_pos])
        t_qty = rng.exponential(2.5, size=len(t_ts)) + 0.2
        return DayTape(
            symbol=sym,
            date="2023-08-12",
            source="synthetic_lead_lag",
            tick_size=tick,
            quote_ts_ms=q_ts,
            bid_px=bp,
            bid_qty=bq,
            ask_px=ap,
            ask_qty=aq,
            trade_ts_ms=t_ts,
            trade_px=t_px,
            trade_qty=t_qty,
            trade_side=side,
        )

    return (
        _tape_from_mid("BTCUSDT", btc_mid, tick=0.10, half_sp=0.10),
        _tape_from_mid("ETHUSDT", eth_mid, tick=0.01, half_sp=0.02),
    )


def test_alpha_primitives_strict_prefix_invariance() -> None:
    """Scrambling quotes/trades even 1ms after cut_ts cannot alter features <= cut_ts."""
    btc_tape, eth_tape = _make_lead_lag_pair(300, seed=17)
    eth_idx = build_replay_index(eth_tape, 1_000)
    ts = eth_idx.decision_ts
    cut_step = 150
    cut_ts = int(ts[cut_step])

    mut_eth = _scramble_tape_strictly_after(eth_tape, cut_ts)
    mut_btc = _scramble_tape_strictly_after(btc_tape, cut_ts)

    # 1. CKS OFI, trade imbalance, mid returns, Hawkes intensity on ETH
    ofi_a = compute_cks_ofi(eth_tape, ts)
    ofi_b = compute_cks_ofi(mut_eth, ts)
    for h in ofi_a:
        assert np.array_equal(ofi_a[h][: cut_step + 1], ofi_b[h][: cut_step + 1])

    tr_a = compute_trade_imbalance_horizons(eth_tape, ts)
    tr_b = compute_trade_imbalance_horizons(mut_eth, ts)
    for h in tr_a:
        assert np.array_equal(tr_a[h][: cut_step + 1], tr_b[h][: cut_step + 1])

    ret_a = compute_mid_return_horizons(eth_tape, ts)
    ret_b = compute_mid_return_horizons(mut_eth, ts)
    for h in ret_a:
        assert np.array_equal(ret_a[h][: cut_step + 1], ret_b[h][: cut_step + 1])

    ha = compute_hawkes_intensity(eth_tape, ts, tau_ms=1_000.0, qty_scale=2.0)
    hb = compute_hawkes_intensity(mut_eth, ts, tau_ms=1_000.0, qty_scale=2.0)
    for arr_a, arr_b in zip(ha, hb):
        assert np.array_equal(arr_a[: cut_step + 1], arr_b[: cut_step + 1])
        assert np.all(np.isfinite(arr_a))

    # 2. Cross-asset BTC lead-lag alignment strictly enforces btc_ts <= target_ts
    btc_a = compute_cross_asset_btc_features(btc_tape, ts, btc_qty_scale=2.0)
    btc_b = compute_cross_asset_btc_features(mut_btc, ts, btc_qty_scale=2.0)
    for key in btc_a:
        assert np.array_equal(btc_a[key][: cut_step + 1], btc_b[key][: cut_step + 1])


def test_cross_asset_btc_start_boundary_zero_leakage() -> None:
    """If BTC tape starts AFTER target_ts[k], BTC features MUST be 0.0 (no peek!)."""
    btc_full, eth_tape = _make_lead_lag_pair(60, seed=99)
    eth_idx = build_replay_index(eth_tape, 1_000)
    ts = eth_idx.decision_ts

    # Slice BTC so its first quote is 10 seconds AFTER eth's start
    delay_ts = int(ts[10]) + 50
    q_keep = btc_full.quote_ts_ms >= delay_ts
    t_keep = btc_full.trade_ts_ms >= delay_ts
    late_btc = DayTape(
        symbol="BTCUSDT",
        date=btc_full.date,
        source="unit_late_btc",
        tick_size=btc_full.tick_size,
        quote_ts_ms=btc_full.quote_ts_ms[q_keep],
        bid_px=btc_full.bid_px[q_keep],
        bid_qty=btc_full.bid_qty[q_keep],
        ask_px=btc_full.ask_px[q_keep],
        ask_qty=btc_full.ask_qty[q_keep],
        trade_ts_ms=btc_full.trade_ts_ms[t_keep],
        trade_px=btc_full.trade_px[t_keep],
        trade_qty=btc_full.trade_qty[t_keep],
        trade_side=btc_full.trade_side[t_keep],
    )
    feats = compute_cross_asset_btc_features(late_btc, ts, btc_qty_scale=1.5)
    # Every step 0..10 has target_ts < late_btc.quote_ts_ms[0], so ALL features must be 0.0
    for key, arr in feats.items():
        assert np.all(arr[:11] == 0.0), f"Boundary lookahead leak in {key}!"


def test_m3_and_m4_end_to_end_prefix_invariance_and_reconciliation() -> None:
    """Scrambling BOTH target and BTC tapes after t* cannot alter M3/M4 actions <= t*."""
    btc_tr, eth_tr = _make_lead_lag_pair(360, seed=10)
    btc_te, eth_te = _make_lead_lag_pair(360, seed=20)
    cal = calibrate_on_training_days([build_replay_index(eth_tr, 1_000)])
    amod = fit_microstructure_alpha_model(
        [build_replay_index(eth_tr, 1_000)], btc_train_tapes=[btc_tr]
    )

    base_idx = build_replay_index(eth_te, 1_000)
    cut_step = 180
    cut_ts = int(base_idx.decision_ts[cut_step])

    mut_eth = _scramble_tape_strictly_after(eth_te, cut_ts)
    mut_btc = _scramble_tape_strictly_after(btc_te, cut_ts)
    mut_idx = build_replay_index(mut_eth, 1_000)

    sigs_base = amod.build_day_signals(base_idx, btc_tape=btc_te, base_calibration=cal)
    sigs_mut = amod.build_day_signals(mut_idx, btc_tape=mut_btc, base_calibration=cal)
    assert np.array_equal(
        sigs_base.alpha_bps[: cut_step + 1], sigs_mut.alpha_bps[: cut_step + 1]
    )
    assert np.array_equal(
        sigs_base.directional_sweep_score[: cut_step + 1],
        sigs_mut.directional_sweep_score[: cut_step + 1],
    )

    class Recorder:
        def __init__(self, inner: object) -> None:
            self.inner = inner
            self.name = getattr(inner, "name")
            self.actions: list[QuoteAction] = []

        def reset(self, symbol: str, tick_size: float) -> None:
            self.inner.reset(symbol, tick_size)
            self.actions = []

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            act = self.inner.on_step(snap, fb)
            if snap.step <= cut_step:
                self.actions.append(act)
            return act

    for fill_model in ("conservative", "optimistic"):
        for mf in (-1.0, 0.0, 1.0):
            cfg = ReplayConfig(
                latency_ms=50, fill_model=fill_model, maker_fee_bps=mf
            )
            ladder_a = build_extended_strategy_ladder(cal, sigs_base)
            ladder_b = build_extended_strategy_ladder(cal, sigs_mut)
            for sa, sb in zip(ladder_a[6:], ladder_b[6:]):  # M3 & M4
                wa, wb = Recorder(sa), Recorder(sb)
                res_a = run_replay(base_idx, wa, cfg)
                run_replay(mut_idx, wb, cfg)
                assert wa.actions == wb.actions, f"Lookahead detected in {sa.name}!"
                assert abs(res_a.reconciliation_error_bps_day) < 1e-10
                assert abs(res_a.reconciliation_error_usd) < 1e-9
                assert res_a.max_abs_inventory_clips <= cfg.max_inventory_clips


def test_m4_asymmetric_one_sided_pull_and_inventory_unwind() -> None:
    """Under a bullish sweep, M4 pulls exposed ASK when q<=0 but keeps safe BID."""
    tr_tape = make_synthetic_tape(300, symbol="ETHUSDT", seed=5)
    cal = calibrate_on_training_days([build_replay_index(tr_tape, 1_000)])

    ts_arr = np.array([1_000, 2_000], dtype=np.int64)
    bull_signals = DayAlphaSignals(
        symbol="ETHUSDT",
        date="2023-08-12",
        decision_ts=ts_arr,
        alpha_bps=np.array([1.2, -1.2]),
        alpha_z=np.array([2.5, -2.5]),
        own_alpha_bps=np.array([0.8, -0.8]),
        btc_lead_bps=np.array([0.4, -0.4]),
        extra_alpha_bps=np.array([0.6, -0.6]),
        hawkes_imb_1s=np.array([0.8, -0.8]),
        hawkes_imb_5s=np.array([0.6, -0.6]),
        hawkes_burst_z=np.array([2.5, 2.5]),
        btc_burst_z=np.array([2.0, 2.0]),
        directional_sweep_score=np.array([0.85, -0.85]),
    )
    fb = PrivateExecutionFeedback(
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

    def _snap(step: int, q: int) -> MarketSnapshot:
        return MarketSnapshot(
            step=step,
            ts_ms=int(ts_arr[step]),
            bid_px=2000.00,
            bid_qty=5.0,
            ask_px=2000.02,
            ask_qty=5.0,
            mid_px=2000.01,
            spread_px=0.02,
            spread_bps=0.10,
            tick_size=0.01,
            l1_imbalance=0.5 if step == 0 else -0.5,
            microprice_skew_bps=0.02 if step == 0 else -0.02,
            mid_ret_bps=0.0,
            buy_vol=10.0,
            sell_vol=2.0,
            trade_count=10,
            vol_imbalance=0.6 if step == 0 else -0.6,
            sweep_intensity_ticks=0.0,
            public_1s_impact_bps=0.0,
            inventory_clips=q,
            max_inventory_clips=10,
            clip_qty=5.0,
            time_remaining_frac=0.9,
        )

    # Flat inventory on strong bullish sweep: pull exposed ASK, keep safe BID
    m4 = AsymSkewLeadLagHMMStrategy(
        cal, bull_signals, params=StrategyParams(), alpha_params=AlphaStrategyParams()
    )
    act_bull_flat = m4.on_step(_snap(0, q=0), fb)
    assert act_bull_flat.bid_clips == 1
    assert act_bull_flat.ask_clips == 0

    # Long inventory (q=+2) on bullish sweep: MUST still allow ASK to unwind inventory
    m4.reset("ETHUSDT", 0.01)
    act_bull_long = m4.on_step(_snap(0, q=2), fb)
    assert act_bull_long.ask_clips == 1

    # Flat inventory on strong bearish sweep: pull exposed BID, keep safe ASK
    act_bear_flat = m4.on_step(_snap(1, q=0), fb)
    assert act_bear_flat.bid_clips == 0
    assert act_bear_flat.ask_clips == 1

    # Misaligned timestamp MUST raise ValueError (defensive guard against silent drift)
    bad_snap = replace(_snap(0, q=0), ts_ms=9_999)
    m3 = LeadLagHMMCarteaJaimungalStrategy(cal, bull_signals)
    with pytest.raises(ValueError, match="timestamp mismatch"):
        m3.on_step(bad_snap, fb)

    # Mild directional pressure (below pull threshold): both sides quote, exposed side wider
    mild_signals = DayAlphaSignals(
        symbol="ETHUSDT",
        date="2023-08-12",
        decision_ts=ts_arr,
        alpha_bps=np.array([0.05, -0.05]),
        alpha_z=np.array([0.2, -0.2]),
        own_alpha_bps=np.array([0.05, -0.05]),
        btc_lead_bps=np.array([0.0, 0.0]),
        extra_alpha_bps=np.array([0.0, 0.0]),
        hawkes_imb_1s=np.array([0.4, -0.4]),
        hawkes_imb_5s=np.array([0.3, -0.3]),
        hawkes_burst_z=np.array([0.0, 0.0]),
        btc_burst_z=np.array([0.0, 0.0]),
        directional_sweep_score=np.array([0.55, -0.55]),
    )
    m4_mild = AsymSkewLeadLagHMMStrategy(
        cal, mild_signals, params=StrategyParams(), alpha_params=AlphaStrategyParams()
    )
    snap0 = _snap(0, q=0)
    act_mild = m4_mild.on_step(snap0, fb)
    assert act_mild.bid_clips == 1 and act_mild.ask_clips == 1
    assert act_mild.bid_px is not None and act_mild.ask_px is not None
    # Upward pressure: ask is widened further from mid than bid
    assert (act_mild.ask_px - snap0.mid_px) > (snap0.mid_px - act_mild.bid_px)


def test_cross_asset_lead_lag_positive_oos_ic() -> None:
    """On a causal BTC->ETH lead-lag process, BTC-only & combined models achieve positive OOS IC."""
    btc_tr, eth_tr = _make_lead_lag_pair(450, seed=101, lag_steps=2)
    btc_te1, eth_te1 = _make_lead_lag_pair(450, seed=102, lag_steps=2)
    btc_te2, eth_te2 = _make_lead_lag_pair(450, seed=103, lag_steps=2)
    btc_te3, eth_te3 = _make_lead_lag_pair(450, seed=104, lag_steps=2)

    amod = fit_microstructure_alpha_model(
        [build_replay_index(eth_tr, 1_000)], btc_train_tapes=[btc_tr]
    )
    assert amod.use_cross_asset_btc is True
    assert amod.btc_only_head is not None

    sigs_comb: list[np.ndarray] = []
    sigs_btc: list[np.ndarray] = []
    fwds_1s: list[np.ndarray] = []
    for bt, et in ((btc_te1, eth_te1), (btc_te2, eth_te2), (btc_te3, eth_te3)):
        idx = build_replay_index(et, 1_000)
        ds = amod.build_day_signals(idx, btc_tape=bt)
        sigs_comb.append(ds.alpha_bps)
        sigs_btc.append(ds.btc_lead_bps)
        fwds_1s.append(compute_day_forward_returns_bps(idx, (1_000,))[1_000])

    rep_btc = evaluate_signal_ic_across_days(
        symbol="ETHUSDT",
        signal_name="btc_lead_lag_only",
        daily_signals=sigs_btc,
        daily_forward_returns=fwds_1s,
        horizon_ms=1_000,
    )
    rep_comb = evaluate_signal_ic_across_days(
        symbol="ETHUSDT",
        signal_name="combined_alpha",
        daily_signals=sigs_comb,
        daily_forward_returns=fwds_1s,
        horizon_ms=1_000,
    )
    assert rep_btc.n_days == 3
    assert rep_btc.mean_daily_ic > 0.05
    assert rep_comb.mean_daily_ic > 0.05
    assert rep_comb.top_minus_bottom_decile_bps > 0.0


def test_frontier_exact_fee_equivalence_monotonicity_and_regimes() -> None:
    """Verify exact analytical fee equivalence (<1e-10), monotonicity, and split invariants."""
    splits = multi_regime_study_dates()
    assert len(splits["train"]) == 6
    assert len(splits["val"]) == 2
    assert len(splits["oos"]) == 32
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["oos"])
    assert set(splits["val"]).isdisjoint(splits["oos"])
    assert splits["train"][-1] < splits["val"][0] < splits["oos"][0]

    assert classify_market_day_regime(-7.33, 156.0) == "crash"
    assert classify_market_day_regime(+6.10, 73.8) == "trend_squeeze"
    assert classify_market_day_regime(+0.20, 18.0) == "calm"

    btc_tr, eth_tr = _make_lead_lag_pair(300, seed=55)
    btc_te, eth_te = _make_lead_lag_pair(300, seed=66)
    tr_idx = build_replay_index(eth_tr, 1_000)
    te_idx = build_replay_index(eth_te, 1_000)
    cal = calibrate_on_training_days([tr_idx])
    amod = fit_microstructure_alpha_model([tr_idx], btc_train_tapes=[btc_tr])
    sigs = amod.build_day_signals(te_idx, btc_tape=btc_te, base_calibration=cal)

    # Replay at 0 bps maker fee, then check exact analytical shift matches fresh replay across all fee tiers
    cfg0 = ReplayConfig(latency_ms=20, fill_model="conservative", maker_fee_bps=0.0)
    m4_base = AsymSkewLeadLagHMMStrategy(cal, sigs)
    r0 = run_replay(te_idx, m4_base, cfg0)
    row0 = _result_to_compact_dict(r0)

    cells = []
    for mf in FRONTIER_MAKER_FEES_BPS:
        cell = evaluate_frontier_cell_from_rows(
            [row0],
            strategy=m4_base.name,
            fill_model="conservative",
            latency_ms=20,
            maker_fee_bps=mf,
        )
        fresh = run_replay(
            te_idx,
            AsymSkewLeadLagHMMStrategy(cal, sigs),
            ReplayConfig(latency_ms=20, fill_model="conservative", maker_fee_bps=mf),
        )
        assert abs(cell.mean_net_pnl_bps_day - fresh.net_pnl_bps_day) < 1e-10
        assert abs(cell.net_pnl_bps_notional - fresh.net_pnl_bps_notional) < 1e-10
        assert cell.max_reconciliation_err_bps_day < 1e-10
        cells.append(cell)

    # Monotonicity: better rebate (lower maker_fee_bps) strictly improves net PnL when maker_fills > 0
    if r0.maker_fills > 0:
        for lo, hi in zip(cells[:-1], cells[1:]):
            assert lo.maker_fee_bps < hi.maker_fee_bps
            assert lo.mean_net_pnl_bps_day > hi.mean_net_pnl_bps_day
            assert lo.net_pnl_bps_notional > hi.net_pnl_bps_notional

    # Bridge builder sanity
    bridge = build_component_attribution_bridge(
        cells, base_latency_ms=20, low_latency_ms=20
    )
    assert len(bridge) >= 1


@pytest.mark.skipif(not HAS_CPP_EXT, reason="C++20 extension not compiled in this env")
def test_m3_m4_cpp_reservation_schedule_parity() -> None:
    """C++20 reservation-schedule replay for M3 and M4 must match Python < 1e-11."""
    btc_tr, eth_tr = _make_lead_lag_pair(400, seed=71)
    btc_te, eth_te = _make_lead_lag_pair(400, seed=72)
    tr_idx = build_replay_index(eth_tr, 1_000, backend="auto")
    te_idx = build_replay_index(eth_te, 1_000, backend="auto")

    cal = calibrate_on_training_days([tr_idx])
    amod = fit_microstructure_alpha_model([tr_idx], btc_train_tapes=[btc_tr])
    sigs = amod.build_day_signals(te_idx, btc_tape=btc_te, base_calibration=cal)

    p = StrategyParams(gamma=0.03)
    ap = AlphaStrategyParams()
    sched_m3, sched_m4 = build_m3_m4_reservation_schedules(
        te_idx, cal, sigs, params=p, alpha_params=ap
    )

    for fill_model in ("conservative", "optimistic"):
        for lat_ms in (0, 5, 50):
            for mf in (-0.5, 0.0, 1.0):
                cfg = ReplayConfig(
                    latency_ms=lat_ms, fill_model=fill_model, maker_fee_bps=mf
                )
                for strat, sched in (
                    (
                        LeadLagHMMCarteaJaimungalStrategy(
                            cal, sigs, params=p, alpha_params=ap
                        ),
                        sched_m3,
                    ),
                    (
                        AsymSkewLeadLagHMMStrategy(
                            cal, sigs, params=p, alpha_params=ap
                        ),
                        sched_m4,
                    ),
                ):
                    py_res = run_replay(te_idx, strat, cfg, backend="python")
                    cpp_res = run_reservation_schedule(
                        te_idx, sched, cfg, record_fills=False
                    )
                    assert cpp_res.strategy == py_res.strategy
                    assert cpp_res.maker_fills == py_res.maker_fills
                    assert cpp_res.taker_fills == py_res.taker_fills
                    assert (
                        cpp_res.latency_pickoff_fills == py_res.latency_pickoff_fills
                    )
                    assert cpp_res.submitted_sides == py_res.submitted_sides
                    assert cpp_res.gtx_rejects == py_res.gtx_rejects
                    assert abs(cpp_res.net_pnl_usd - py_res.net_pnl_usd) < 1e-11
                    assert (
                        abs(cpp_res.net_pnl_bps_day - py_res.net_pnl_bps_day) < 1e-11
                    )
                    assert (
                        abs(
                            cpp_res.net_pnl_bps_notional
                            - py_res.net_pnl_bps_notional
                        )
                        < 1e-11
                    )
                    assert (
                        abs(
                            cpp_res.spread_capture_usd - py_res.spread_capture_usd
                        )
                        < 1e-11
                    )
                    assert (
                        abs(cpp_res.markout_pnl_usd - py_res.markout_pnl_usd) < 1e-11
                    )
                    assert abs(cpp_res.reconciliation_error_bps_day) < 1e-10


def test_frontier_json_strict_rfc8259_sanitization() -> None:
    """Non-finite floats must sanitize to None and pass strict RFC 8259 JSON."""
    payload = {
        "sortino_inf": float("inf"),
        "sortino_ninf": float("-inf"),
        "missing_nan": float("nan"),
        "nested": [{"ok": 1.23456789012345, "tiny": 1.7e-10, "zero": 0.0}],
    }
    clean = _sanitize_json_payload(payload)
    encoded = json.dumps(clean, separators=(",", ":"), allow_nan=False)

    def _reject_nonstandard(tok: str) -> object:
        raise ValueError(f"Non-RFC-8259 JSON constant: {tok}")

    decoded = json.loads(encoded, parse_constant=_reject_nonstandard)
    assert decoded["sortino_inf"] is None
    assert decoded["sortino_ninf"] is None
    assert decoded["missing_nan"] is None
    assert decoded["nested"][0]["tiny"] == pytest.approx(1.7e-10)

    # Also validate committed frontier/multi-regime JSON artifacts when present
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "results/market/multi_regime_summary.json",
        "results/market/breakeven_frontier.json",
    ):
        p = repo_root / rel
        if p.exists():
            parsed = json.loads(
                p.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard
            )
            assert isinstance(parsed, dict)
