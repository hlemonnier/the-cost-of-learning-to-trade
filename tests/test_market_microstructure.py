"""Offline scientific, causality, reconciliation, and microstructure tests."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from trade_learning.market import backtest, frontier
from trade_learning.market.backtest import (
    _fee_tier_pnl_from_rows,
    _result_to_compact_dict,
)
from trade_learning.market.calibration import (
    OnlineToxicityFilter,
    calibrate_on_training_days,
)
from trade_learning.market.data import (
    ChecksumVerificationError,
    DayTape,
    _parse_binance_agg_trades_zip,
    _parse_binance_book_ticker_zip,
    download_binance_um_archive,
    load_binance_um_day,
    load_tardis_l2_day,
    make_synthetic_tape,
)
from trade_learning.market.metrics import (
    compute_max_drawdown_bps,
    newey_west_mean_var,
    newey_west_sharpe_se,
    paired_strategy_contrast,
    summarize_strategy_results,
)
from trade_learning.market.replay import (
    MarketSnapshot,
    PrivateExecutionFeedback,
    QuoteAction,
    ReplayConfig,
    build_replay_index,
    run_replay,
)
from trade_learning.market.strategies import (
    BayesianHMMCarteaJaimungalStrategy,
    StaticTouchStrategy,
    StrategyParams,
    build_strategy_ladder,
)


def test_binance_parser_sign_convention_and_coalescing(tmp_path: Path) -> None:
    """Verify is_buyer_maker -> aggressor sign (-1/+1) and lossless coalescing."""
    bt_csv = (
        b"update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,"
        b"transaction_time,event_time\n"
        b"1,100.0,5.0,100.1,4.0,1000,1001\n"
        b"2,100.0,6.0,100.1,4.0,1020,1021\n"
        b"3,100.1,3.0,100.2,4.0,1050,1051\n"
        b"4,100.1,3.5,100.2,4.5,1200,1201\n"
    )
    at_csv = (
        b"agg_trade_id,price,quantity,first_trade_id,last_trade_id,"
        b"transact_time,is_buyer_maker\n"
        b"1,100.0,1.5,1,1,1010,true\n"
        b"2,100.0,2.5,2,2,1010,true\n"
        b"3,100.1,3.0,3,3,1030,false\n"
    )
    for name, csv in (("quotes", bt_csv), ("trades", at_csv)):
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as zf:
            zf.writestr(f"{name}.csv", csv)
    quote_ts, *_ = _parse_binance_book_ticker_zip(tmp_path / "quotes.zip")
    trade_ts, _, trade_qty, trade_side, _ = _parse_binance_agg_trades_zip(
        tmp_path / "trades.zip"
    )
    # Coalesced two identical (1010, sell, 100.0) trades into qty=4.0
    assert len(trade_ts) == 2
    assert trade_side.tolist() == [-1, 1]
    assert np.allclose(trade_qty, [4.0, 3.0])
    # Price change at t=1050 must be retained despite same 100ms bucket
    assert 1050 in quote_ts.tolist()


def test_checksum_verification_rejects_corrupt_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ChecksumVerificationError must fire when downloaded bytes fail SHA-256."""
    good_bytes = b"not-a-real-zip-payload"
    bad_sha = hashlib.sha256(b"different-payload").hexdigest()

    monkeypatch.setattr(
        "trade_learning.market.data._fetch_text",
        lambda url, **kw: f"{bad_sha}  SOLUSDT-aggTrades-2024-01-01.zip",
    )

    def _fake_download(url: str, dest: Path, **kw: object) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(good_bytes)
        return dest

    monkeypatch.setattr("trade_learning.market.data._download_file", _fake_download)
    with pytest.raises(ChecksumVerificationError):
        download_binance_um_archive(
            "SOLUSDT", "2024-01-01", "aggTrades", tmp_path, verify_checksum=True
        )


def test_verified_load_rejects_unverified_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache written with verification off must not satisfy a verified request."""
    tape = make_synthetic_tape(60, seed=5)
    downloads: list[bool] = []

    def _fake_archive(
        symbol: str, date: str, stream: str, raw_dir: Path, *, verify_checksum: bool
    ) -> tuple[Path, str, str]:
        downloads.append(verify_checksum)
        return tmp_path / f"{stream}.zip", "0" * 64, "https://example.invalid"

    base = "trade_learning.market.data."
    quotes = (tape.quote_ts_ms, tape.bid_px, tape.bid_qty, tape.ask_px, tape.ask_qty, 1)
    trades = (tape.trade_ts_ms, tape.trade_px, tape.trade_qty, tape.trade_side, 1)
    monkeypatch.setattr(base + "download_binance_um_archive", _fake_archive)
    monkeypatch.setattr(base + "_parse_binance_book_ticker_zip", lambda *a, **kw: quotes)
    monkeypatch.setattr(base + "_parse_binance_agg_trades_zip", lambda *a: trades)

    def _load(verify: bool) -> DayTape:
        return load_binance_um_day(
            "BTCUSDT", "2024-01-02", cache_dir=tmp_path, verify_checksum=verify
        )

    assert _load(False).provenance["checksum_verified"] is False
    assert _load(True).provenance["checksum_verified"] is True
    assert downloads == [False, False, True, True]
    # The verified cache now serves both kinds of request without a new download.
    assert _load(True).provenance["checksum_verified"] is True
    assert _load(False).provenance["checksum_verified"] is True
    assert len(downloads) == 4


@pytest.mark.parametrize(
    ("module", "argv"),
    [
        (backtest, []),
        (backtest, ["--mode", "full"]),
        (frontier, ["--mode", "smoke"]),
        (frontier, []),
    ],
)
def test_default_runs_never_write_to_curated_results(
    module: ModuleType, argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs without --out-dir must leave the tracked results/ evidence alone."""

    def _stop(*args: object, **kwargs: object) -> None:
        raise RuntimeError("stop before download")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "load_binance_um_day", _stop)
    with pytest.raises(RuntimeError, match="stop before download"):
        module.main(argv)
    assert not (tmp_path / "results").exists()
    assert len(list((tmp_path / "outputs" / "reproduction").iterdir())) == 1


def test_tardis_rejects_non_first_of_month(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="1st of each month"):
        load_tardis_l2_day("BTCUSDT", "2024-01-15", cache_dir=tmp_path)


def test_waterfall_reconciliation_exact_across_all_strategies_and_modes() -> None:
    """Net PnL must reconcile to Spread + Markout + ResidInv - Fees - Liq < 1e-10."""
    train_tape = make_synthetic_tape(600, seed=101)
    test_tape = make_synthetic_tape(600, seed=202)
    cal = calibrate_on_training_days([build_replay_index(train_tape, 1_000)])
    test_idx = build_replay_index(test_tape, 1_000)

    for fill_model in ("conservative", "optimistic"):
        for maker_fee in (-0.5, 0.0, 2.0):
            cfg = ReplayConfig(
                decision_interval_ms=1_000,
                latency_ms=50,
                fill_model=fill_model,
                maker_fee_bps=maker_fee,
                taker_fee_bps=2.5,
            )
            for strat in build_strategy_ladder(cal):
                res = run_replay(test_idx, strat, cfg)
                assert abs(res.reconciliation_error_bps_day) < 1e-10
                assert abs(res.reconciliation_error_usd) < 1e-9
                assert res.max_abs_inventory_clips <= cfg.max_inventory_clips
                if res.traded_notional_usd > 0.0:
                    sum_bps = (
                        res.spread_capture_bps_notional
                        + res.markout_bps_notional
                        + res.residual_inventory_bps_notional
                        - res.fees_bps_notional
                        - res.liquidation_bps_notional
                    )
                    assert abs(res.net_pnl_bps_notional - sum_bps) < 1e-10


def test_strict_zero_lookahead_prefix_invariance() -> None:
    """Scrambling ALL quotes/trades strictly after t* cannot alter actions <= t*."""
    train_tape = make_synthetic_tape(400, seed=7)
    base_tape = make_synthetic_tape(400, seed=11)
    cal = calibrate_on_training_days([build_replay_index(train_tape, 1_000)])
    base_idx = build_replay_index(base_tape, 1_000)

    cut_step = 200
    cut_ts = int(base_idx.decision_ts[cut_step])

    # Wildly scramble ALL quotes and trades strictly after cut_ts
    q_after = base_tape.quote_ts_ms > cut_ts
    t_after = base_tape.trade_ts_ms > cut_ts
    bp_mut = base_tape.bid_px.copy()
    ap_mut = base_tape.ask_px.copy()
    bq_mut = base_tape.bid_qty.copy()
    aq_mut = base_tape.ask_qty.copy()
    bp_mut[q_after] *= 2.5
    ap_mut[q_after] *= 2.5
    bq_mut[q_after] *= 50.0
    aq_mut[q_after] *= 0.02

    tp_mut = base_tape.trade_px.copy()
    tq_mut = base_tape.trade_qty.copy()
    ts_mut = base_tape.trade_side.copy()
    tp_mut[t_after] *= 2.5
    tq_mut[t_after] *= 100.0
    ts_mut[t_after] = -ts_mut[t_after]

    mut_tape = DayTape(
        symbol=base_tape.symbol,
        date=base_tape.date,
        source=base_tape.source,
        tick_size=base_tape.tick_size,
        quote_ts_ms=base_tape.quote_ts_ms,
        bid_px=bp_mut,
        bid_qty=bq_mut,
        ask_px=ap_mut,
        ask_qty=aq_mut,
        trade_ts_ms=base_tape.trade_ts_ms,
        trade_px=tp_mut,
        trade_qty=tq_mut,
        trade_side=ts_mut,
    )
    mut_idx = build_replay_index(mut_tape, 1_000)

    class RecordingWrapper:
        def __init__(self, inner: object) -> None:
            self.inner = inner
            self.name = getattr(inner, "name")
            self.actions: list[QuoteAction] = []
            self.matured_checks: list[tuple[int, int, int]] = []

        def reset(self, symbol: str, tick_size: float) -> None:
            self.inner.reset(symbol, tick_size)
            self.actions = []
            self.matured_checks = []

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            for mk in fb.matured_markouts:
                self.matured_checks.append((snap.ts_ms, mk.mature_ts_ms, mk.fill_ts_ms))
            act = self.inner.on_step(snap, fb)
            if snap.step <= cut_step:
                self.actions.append(act)
            return act

    cfg = ReplayConfig(
        latency_ms=50, fill_model="conservative", feedback_markout_ms=1000
    )
    ladder_a = build_strategy_ladder(cal, record_hmm_beliefs=True)
    ladder_b = build_strategy_ladder(cal, record_hmm_beliefs=True)

    for sa, sb in zip(ladder_a, ladder_b):
        wa, wb = RecordingWrapper(sa), RecordingWrapper(sb)
        run_replay(base_idx, wa, cfg)
        run_replay(mut_idx, wb, cfg)
        assert wa.actions == wb.actions, f"Lookahead leak detected in {sa.name}!"
        # Verify matured own-fill markouts NEVER arrive before maturity timestamp
        for snap_ts, mat_ts, fill_ts in wa.matured_checks:
            assert mat_ts <= snap_ts
            assert mat_ts == fill_ts + cfg.feedback_markout_ms
        if isinstance(sa, BayesianHMMCarteaJaimungalStrategy) and isinstance(
            sb, BayesianHMMCarteaJaimungalStrategy
        ):
            ba = np.asarray(sa.belief_history[: cut_step + 1])
            bb = np.asarray(sb.belief_history[: cut_step + 1])
            assert np.array_equal(ba, bb), f"HMM belief lookahead in {sa.name}!"


class _MarkoutRecorder:
    """Quote both touches every step and record when each markout is delivered."""

    name = "markout_recorder"

    def reset(self, symbol: str, tick_size: float) -> None:
        self.delivered: list[tuple[int, int, int]] = []

    def on_step(self, snap: MarketSnapshot, fb: PrivateExecutionFeedback) -> QuoteAction:
        self.delivered += [(snap.ts_ms, mk.fill_ts_ms, mk.side) for mk in fb.matured_markouts]
        return QuoteAction(bid_px=snap.bid_px, ask_px=snap.ask_px, bid_clips=1, ask_clips=1)


@pytest.mark.parametrize(
    ("latency_ms", "feedback_ms", "ask_fill", "bid_fill", "expected"),
    [
        # Same step, ask filled first: fill order, not bid first.
        (50, 1_000, 1_300, 1_700, [(3_000, 1_300, -1), (3_000, 1_700, 1)]),
        # Latency pick-offs on the old quotes follow the same rule.
        (400, 1_000, 1_100, 1_300, [(3_000, 1_100, -1), (3_000, 1_300, 1)]),
        # A later bid must not hold back an ask that has already matured.
        (50, 500, 1_300, 1_700, [(2_000, 1_300, -1), (3_000, 1_700, 1)]),
        # Bid filled first, and an exact tie: bid before ask.
        (50, 1_000, 1_700, 1_300, [(3_000, 1_300, 1), (3_000, 1_700, -1)]),
        (50, 1_000, 1_500, 1_500, [(3_000, 1_500, 1), (3_000, 1_500, -1)]),
    ],
)
def test_private_markouts_arrive_in_fill_order_and_on_time(
    latency_ms: int,
    feedback_ms: int,
    ask_fill: int,
    bid_fill: int,
    expected: list[tuple[int, int, int]],
) -> None:
    quote_ts = np.arange(0, 6_000, 1_000, dtype=np.int64)
    trades = sorted([(ask_fill, 1, 100.1), (bid_fill, -1, 100.0)])
    tape = DayTape(
        symbol="BTCUSDT",
        date="2024-01-01",
        source="unit_test",
        tick_size=0.1,
        quote_ts_ms=quote_ts,
        bid_px=np.full(len(quote_ts), 100.0),
        bid_qty=np.full(len(quote_ts), 10.0),
        ask_px=np.full(len(quote_ts), 100.1),
        ask_qty=np.full(len(quote_ts), 10.0),
        trade_ts_ms=np.array([ts for ts, _, _ in trades], dtype=np.int64),
        trade_px=np.array([px for _, _, px in trades]),
        trade_qty=np.ones(len(trades)),
        trade_side=np.array([side for _, side, _ in trades], dtype=np.int8),
    )
    recorder = _MarkoutRecorder()
    cfg = ReplayConfig(
        latency_ms=latency_ms, fill_model="optimistic", feedback_markout_ms=feedback_ms
    )
    run_replay(build_replay_index(tape, 1_000), recorder, cfg)
    assert recorder.delivered == expected


@pytest.mark.parametrize("feedback_ms", [500, 1_000, 1_700])
def test_markout_delivery_matches_recorded_fills_at_every_step(feedback_ms: int) -> None:
    """Rebuild each step's expected delivery from the fills, without a queue."""
    index = build_replay_index(make_synthetic_tape(3_600, seed=9), 1_000)
    recorder = _MarkoutRecorder()
    cfg = ReplayConfig(fill_model="optimistic", feedback_markout_ms=feedback_ms)
    result = run_replay(index, recorder, cfg)
    booked = [(fill.ts_ms, fill.side) for fill in result.fills if fill.is_maker]
    assert any(b[0] < a[0] for a, b in zip(booked, booked[1:])), "No ask filled first"
    expected = []
    for ts, side in sorted(booked, key=lambda fill: (fill[0], -fill[1])):
        step = int(np.searchsorted(index.decision_ts, ts + feedback_ms, side="left"))
        if step < len(index.decision_ts):
            expected.append((int(index.decision_ts[step]), ts, side))
    assert recorder.delivered == expected


def test_latency_pickoff_queue_bounds_and_gtx_post_only() -> None:
    """Explicit deterministic unit checks for latency pick-off, queue & GTX."""
    # 5-second micro-tape with fixed BBO (100.0 / 100.1, qty=10.0)
    # Trade at t=1025ms: seller sweep of 20 units at 99.9 (below 100.0 bid!)
    q_ts = np.array([0, 1000, 1020, 2000, 3000, 4000, 5000], dtype=np.int64)
    bp = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    ap = np.array([100.1, 100.1, 100.1, 100.1, 100.1, 100.1, 100.1])
    bq = np.full(len(q_ts), 10.0)
    aq = np.full(len(q_ts), 10.0)
    t_ts = np.array([1025], dtype=np.int64)
    t_px = np.array([99.9])
    t_qty = np.array([20.0])
    t_side = np.array([-1], dtype=np.int8)

    tape = DayTape(
        symbol="ETHUSDT",
        date="2024-01-01",
        source="unit_test",
        tick_size=0.01,
        quote_ts_ms=q_ts,
        bid_px=bp,
        bid_qty=bq,
        ask_px=ap,
        ask_qty=aq,
        trade_ts_ms=t_ts,
        trade_px=t_px,
        trade_qty=t_qty,
        trade_side=t_side,
    )
    idx = build_replay_index(tape, 1_000)

    class QuoteThenCancel:
        name = "QuoteThenCancel"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            if snap.step == 0:
                return QuoteAction(bid_px=100.0, bid_clips=1)
            # Pull bid at t=1000ms (25ms before sweep!)
            return QuoteAction()

    r0 = run_replay(idx, QuoteThenCancel(), ReplayConfig(latency_ms=0))
    r50 = run_replay(idx, QuoteThenCancel(), ReplayConfig(latency_ms=50))
    assert r0.maker_fills == 0 and r0.latency_pickoff_fills == 0
    assert r50.maker_fills == 1 and r50.latency_pickoff_fills == 1
    assert r50.fills[0].is_latency_pickoff is True

    # Queue bound check: small sell print of 2.0 at exact bid=100.0 vs queue_ahead=10.0
    tape_q = DayTape(
        symbol="ETHUSDT",
        date="2024-01-01",
        source="unit_test",
        tick_size=0.01,
        quote_ts_ms=q_ts,
        bid_px=bp,
        bid_qty=bq,
        ask_px=ap,
        ask_qty=aq,
        trade_ts_ms=np.array([500], dtype=np.int64),
        trade_px=np.array([100.0]),
        trade_qty=np.array([2.0]),
        trade_side=np.array([-1], dtype=np.int8),
    )
    idx_q = build_replay_index(tape_q, 1_000)

    class TouchBid:
        name = "TouchBid"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            return QuoteAction(bid_px=100.0, bid_clips=1)

    r_cons = run_replay(
        idx_q, TouchBid(), ReplayConfig(latency_ms=0, fill_model="conservative")
    )
    r_opt = run_replay(
        idx_q, TouchBid(), ReplayConfig(latency_ms=0, fill_model="optimistic")
    )
    assert r_cons.maker_fills == 0
    assert r_opt.maker_fills == 1

    # GTX post-only reject check: crossing bid at ask_px=100.1 must be rejected
    class CrossingBid:
        name = "CrossingBid"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            return QuoteAction(bid_px=100.1, bid_clips=1)

    r_gtx = run_replay(
        idx_q, CrossingBid(), ReplayConfig(latency_ms=0, gtx_post_only=True)
    )
    assert r_gtx.maker_fills == 0
    assert r_gtx.gtx_rejects == idx_q.decision_ts.size


def test_l2_queue_depth_level2_behavior() -> None:
    """On a 5-level L2 tape, a level-2 passive bid depletes exact L2 queue."""
    q_ts = np.array([0, 1000, 2000, 3000], dtype=np.int64)
    l2_bp = np.tile([100.0, 99.99, 99.98, 99.97, 99.96], (4, 1))
    l2_bq = np.tile([5.0, 4.0, 4.0, 4.0, 4.0], (4, 1))
    l2_ap = np.tile([100.01, 100.02, 100.03, 100.04, 100.05], (4, 1))
    l2_aq = np.tile([5.0, 4.0, 4.0, 4.0, 4.0], (4, 1))
    # Sell prints at 99.99 totaling 3.0 (< L2 qty 4.0) vs 5.0 (clears L2 queue)
    tape_partial = DayTape(
        symbol="ETHUSDT",
        date="2024-01-01",
        source="unit_l2",
        tick_size=0.01,
        quote_ts_ms=q_ts,
        bid_px=l2_bp[:, 0],
        bid_qty=l2_bq[:, 0],
        ask_px=l2_ap[:, 0],
        ask_qty=l2_aq[:, 0],
        trade_ts_ms=np.array([500], dtype=np.int64),
        trade_px=np.array([99.99]),
        trade_qty=np.array([3.0]),
        trade_side=np.array([-1], dtype=np.int8),
        l2_bid_px=l2_bp,
        l2_bid_qty=l2_bq,
        l2_ask_px=l2_ap,
        l2_ask_qty=l2_aq,
    )
    tape_clear = DayTape(
        symbol="ETHUSDT",
        date="2024-01-01",
        source="unit_l2",
        tick_size=0.01,
        quote_ts_ms=q_ts,
        bid_px=l2_bp[:, 0],
        bid_qty=l2_bq[:, 0],
        ask_px=l2_ap[:, 0],
        ask_qty=l2_aq[:, 0],
        trade_ts_ms=np.array([500], dtype=np.int64),
        trade_px=np.array([99.99]),
        trade_qty=np.array([5.0]),
        trade_side=np.array([-1], dtype=np.int8),
        l2_bid_px=l2_bp,
        l2_bid_qty=l2_bq,
        l2_ask_px=l2_ap,
        l2_ask_qty=l2_aq,
    )

    class Level2Bid:
        name = "Level2Bid"

        def reset(self, symbol: str, tick_size: float) -> None:
            pass

        def on_step(
            self, snap: MarketSnapshot, fb: PrivateExecutionFeedback
        ) -> QuoteAction:
            return QuoteAction(bid_px=99.99, bid_clips=1)

    r_part = run_replay(
        build_replay_index(tape_partial, 1_000),
        Level2Bid(),
        ReplayConfig(latency_ms=0, fill_model="conservative"),
    )
    r_clr = run_replay(
        build_replay_index(tape_clear, 1_000),
        Level2Bid(),
        ReplayConfig(latency_ms=0, fill_model="conservative"),
    )
    assert r_part.maker_fills == 0
    assert r_clr.maker_fills == 1


def test_calibration_hmm_and_extreme_shock_stability() -> None:
    """HMM calibration must produce valid transitions and underflow-free beliefs."""
    tape = make_synthetic_tape(900, seed=123, toxic_regime_prob=0.30)
    cal = calibrate_on_training_days([build_replay_index(tape, 1_000)])
    assert cal.A_per_s > 0.0 and cal.kappa_per_bps > 0.0
    assert cal.sigma_bps_per_sqrt_s > 0.0
    assert np.allclose(np.sum(cal.hmm.trans, axis=1), 1.0, atol=1e-12)
    assert cal.hmm.regime_sigma_bps[2] > cal.hmm.regime_sigma_bps[0]

    flt = OnlineToxicityFilter(cal.hmm, use_private_feedback=True)
    shock_snap = MarketSnapshot(
        step=0,
        ts_ms=1000,
        bid_px=40_000.0,
        bid_qty=1.0,
        ask_px=40_010.0,
        ask_qty=1.0,
        mid_px=40_005.0,
        spread_px=10.0,
        spread_bps=2.5,
        tick_size=0.1,
        l1_imbalance=0.99,
        microprice_skew_bps=2.0,
        mid_ret_bps=500.0,  # 500 bps extreme flash crash shock
        buy_vol=1000.0,
        sell_vol=0.0,
        trade_count=500,
        vol_imbalance=1.0,
        sweep_intensity_ticks=200.0,
        public_1s_impact_bps=50.0,
        inventory_clips=0,
        max_inventory_clips=10,
        clip_qty=0.25,
    )
    fb = PrivateExecutionFeedback(
        submitted_bid=True,
        submitted_ask=True,
        bid_depth_bps=0.5,
        ask_depth_bps=0.5,
        filled_bid=True,
        filled_ask=False,
        bid_pickoff=True,
        ask_pickoff=False,
        matured_markouts=(),
    )
    b = flt.update(shock_snap, fb)
    assert np.all(np.isfinite(b))
    assert abs(float(np.sum(b)) - 1.0) < 1e-12
    assert b[2] > b[0]


def test_asymmetry_stats_record_unclamped_regime_markouts() -> None:
    """Favourable selection must stay visible in the regime diagnostics.

    The quoting parameter is floored at zero. The diagnostic that tests whether
    adverse selection is nonnegative must report the markout before that floor.
    """
    n = 9_000
    rng = np.random.default_rng(11)
    ts = 1_704_067_200_000 + np.arange(n, dtype=np.int64) * 200
    side = rng.choice(np.array([-1, 1], dtype=np.int8), n // 5)
    # Each trade prints at a displaced quote and the midpoint then reverts.
    mid = 40_000.0 + np.cumsum(rng.normal(0.0, 0.05, n))
    mid[::5] += 3.0 * side
    bid = np.round(mid - 0.1, 1)
    ask = np.round(mid + 0.1, 1)
    tape = DayTape(
        symbol="BTCUSDT",
        date="2024-01-01",
        source="mean_reverting_fixture",
        tick_size=0.1,
        quote_ts_ms=ts,
        bid_px=bid,
        bid_qty=np.full(n, 2.0),
        ask_px=ask,
        ask_qty=np.full(n, 2.0),
        trade_ts_ms=ts[::5] + 50,
        trade_px=np.where(side > 0, ask[::5], bid[::5]),
        trade_qty=np.ones(n // 5),
        trade_side=side,
    )
    cal = calibrate_on_training_days([build_replay_index(tape, 1_000)])
    stats = cal.asymmetry_stats
    assert stats["median_60s_adverse_selection_bps"] < 0.0
    # Regimes with almost no touch fills fall back to the pooled value.
    populated = [r for r in ("benign", "active", "toxic") if stats[f"{r}_regime_occupancy"] > 0.1]
    assert len(populated) >= 2
    assert all(stats[f"{r}_regime_mk5s_bps"] > 0.0 for r in populated)
    np.testing.assert_array_equal(cal.hmm.regime_adverse_selection_bps, np.zeros(3))


def test_breakeven_fee_does_not_depend_on_recorded_fills() -> None:
    """Dropping per-fill records must not turn the breakeven fee into zero."""
    idx = build_replay_index(make_synthetic_tape(600, seed=3), 1_000)
    cfg = ReplayConfig(maker_fee_bps=0.5)
    full = run_replay(idx, StaticTouchStrategy(), cfg)
    light = run_replay(idx, StaticTouchStrategy(), cfg, record_fills=False)
    expected = summarize_strategy_results([full], scope="x").breakeven_maker_fee_bps
    assert expected != 0.0
    actual = summarize_strategy_results([light], scope="x").breakeven_maker_fee_bps
    assert actual == pytest.approx(expected, abs=1e-9)
    # With taker fills the maker share is unknown, so no number can be reported.
    mixed = replace(light, taker_fills=1)
    assert np.isnan(summarize_strategy_results([mixed], scope="x").breakeven_maker_fee_bps)


def test_newey_west_hac_clustering_and_fee_tier_equivalence() -> None:
    """Verify HAC autocorrelation inflation, date clustering, and exact fee sweep."""
    rng = np.random.default_rng(77)
    # Positively autocorrelated AR(1) series (rho=0.6)
    n = 120
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = 0.6 * x[i - 1] + rng.normal()
    hac_v = newey_west_mean_var(x, max_lags=4)
    iid_v = float(np.var(x, ddof=1)) / n
    assert hac_v > iid_v

    sr, sr_se = newey_west_sharpe_se(x + 0.5)
    assert np.isfinite(sr) and np.isfinite(sr_se) and sr_se > 0.0
    assert compute_max_drawdown_bps(
        np.array([10.0, -5.0, -7.0, 20.0])
    ) == pytest.approx(12.0)

    # Multi-asset date clustering must produce n_days=3 (NOT 6) for 2 assets x 3 days
    cal = calibrate_on_training_days(
        [build_replay_index(make_synthetic_tape(300, seed=1), 1_000)]
    )
    cfg0 = ReplayConfig(latency_ms=50, maker_fee_bps=0.0)
    cfg_rebate = ReplayConfig(latency_ms=50, maker_fee_bps=-0.5)
    res_m1, res_b3 = [], []
    for sym in ("BTCUSDT", "ETHUSDT"):
        for d_i, dt_s in enumerate(("2024-01-05", "2024-01-06", "2024-01-07")):
            tp = make_synthetic_tape(300, symbol=sym, date=dt_s, seed=50 + d_i)
            idx = build_replay_index(tp, 1_000)
            ladder = build_strategy_ladder(cal, params=StrategyParams())
            res_b3.append(run_replay(idx, ladder[3], cfg0))
            res_m1.append(run_replay(idx, ladder[4], cfg0))

    s_port = summarize_strategy_results(res_m1, scope="port", cluster_by_date=True)
    assert s_port.n_days == 3
    contrast = paired_strategy_contrast(
        res_m1, res_b3, scope="port", cluster_by_date=True
    )
    assert contrast.n_days == 3

    # Exact analytical fee-tier sweep must match fresh replay with maker_fee=-0.5 bps
    tp0 = make_synthetic_tape(300, symbol="BTCUSDT", date="2024-01-05", seed=99)
    idx0 = build_replay_index(tp0, 1_000)
    r_zero = run_replay(idx0, build_strategy_ladder(cal)[4], cfg0)
    r_reb = run_replay(idx0, build_strategy_ladder(cal)[4], cfg_rebate)
    analyt = _fee_tier_pnl_from_rows([_result_to_compact_dict(r_zero)], -0.5)
    assert abs(analyt["mean_net_pnl_bps_day"] - r_reb.net_pnl_bps_day) < 1e-10
    assert abs(analyt["net_pnl_bps_notional"] - r_reb.net_pnl_bps_notional) < 1e-10
