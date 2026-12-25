"""Hand-computed fills for the execution rules, checked in Python and C++."""

from __future__ import annotations

import numpy as np
import pytest

from trade_learning.market import native
from trade_learning.market.data import DayTape
from trade_learning.market.replay import (
    MarketSnapshot,
    PrivateExecutionFeedback,
    QuoteAction,
    ReplayConfig,
    build_replay_index,
    run_replay,
)
from trade_learning.market.strategies import StaticTouchStrategy

# One clip is exactly one coin at the opening mid of 100.
CLIP_USD = 100.0
Quote = tuple[int, float, float, float, float]  # ts, bid, bid qty, ask, ask qty
Trade = tuple[int, float, float, int]  # ts, price, qty, aggressor side


def _tape(quotes: list[Quote], trades: list[Trade]) -> DayTape:
    q = np.array(quotes, dtype=np.float64)
    t = np.array(trades, dtype=np.float64).reshape(-1, 4)
    return DayTape(
        symbol="ETHUSDT",
        date="2024-01-01",
        source="unit_test",
        tick_size=0.5,
        quote_ts_ms=q[:, 0].astype(np.int64),
        bid_px=q[:, 1],
        bid_qty=q[:, 2],
        ask_px=q[:, 3],
        ask_qty=q[:, 4],
        trade_ts_ms=t[:, 0].astype(np.int64),
        trade_px=t[:, 1],
        trade_qty=t[:, 2],
        trade_side=t[:, 3].astype(np.int8),
    )


class _FixedBid:
    """Bid ``price`` at the first step and ``later_price``, if given, afterwards."""

    name = "FixedBid"

    def __init__(self, price: float, later_price: float | None = None) -> None:
        self.prices = (price, later_price or price)

    def reset(self, symbol: str, tick_size: float) -> None:
        pass

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        return QuoteAction(bid_px=self.prices[snapshot.step > 0], bid_clips=1)


def _bid_fills(
    quotes: list[Quote],
    trades: list[Trade],
    fill_model: str,
    *,
    price: float = 99.5,
    later_price: float | None = None,
    max_inventory_clips: int = 10,
) -> list[tuple[int, float]]:
    """Return ``(ts, clips)`` of a resting bid, identical in both backends."""
    # Keep the book alive long enough for two decision steps
    last = quotes[-1]
    quotes = [*quotes, (3_000, *last[1:])]
    index = build_replay_index(_tape(quotes, trades), 1_000)
    cfg = ReplayConfig(
        latency_ms=0,
        fill_model=fill_model,  # type: ignore[arg-type]
        order_notional_usd=CLIP_USD,
        max_inventory_clips=max_inventory_clips,
    )
    strategy = _FixedBid(price, later_price)
    res = run_replay(index, strategy, cfg, backend="python")
    if native.HAS_CPP_EXT:
        n = len(index.decision_ts)
        cpp = native.replay_precomputed_quotes_cpp(
            index,
            np.array([strategy.prices[k > 0] for k in range(n)]),
            np.full(n, np.nan),
            quote_ask=np.zeros(n, dtype=np.int8),
            config=cfg,
        )
        assert [(f.ts_ms, f.qty) for f in cpp.fills] == [
            (f.ts_ms, f.qty) for f in res.fills
        ]
        assert cpp.maker_clips == res.maker_clips
        assert cpp.net_pnl_usd == pytest.approx(res.net_pnl_usd, abs=1e-12)
    return [
        (f.ts_ms, pytest.approx(f.qty / res.clip_qty)) for f in res.fills if f.is_maker
    ]


BOOK: Quote = (0, 99.5, 5.0, 100.5, 5.0)
MODELS = ("conservative", "optimistic")


def test_a_print_never_fills_more_than_its_own_size() -> None:
    trades = [(200, 99.5, 0.25, -1), (300, 99.5, 0.5, -1), (400, 99.5, 9.0, -1)]
    # Front of queue: 0.25 + 0.5, then only what is left of the clip
    assert _bid_fills([BOOK], trades, "optimistic")[:3] == [
        (200, 0.25),
        (300, 0.5),
        (400, 0.25),
    ]
    # Back of queue: 5 coins ahead, of which the first two prints take 0.75
    assert _bid_fills([BOOK], trades, "conservative")[:1] == [(400, 1.0)]


def test_a_print_through_the_price_is_volume_limited_too() -> None:
    for model in MODELS:
        assert _bid_fills([BOOK], [(200, 99.0, 0.25, -1)], model) == [(200, 0.25)]


def test_buy_prints_do_not_fill_a_bid() -> None:
    for model in MODELS:
        assert _bid_fills([BOOK], [(200, 99.5, 50.0, 1)], model) == []


def test_opposite_quote_through_the_price_fills_the_rest_without_a_print() -> None:
    quotes = [BOOK, (300, 98.5, 5.0, 99.0, 5.0), (600, *BOOK[1:])]
    for model in MODELS:
        fills = _bid_fills(quotes, [(200, 99.0, 0.25, -1)], model)
        assert fills == [(200, 0.25), (300, 0.75)]


def test_opposite_quote_only_reaching_the_price_fills_the_conservative_bound() -> None:
    quotes = [BOOK, (300, 99.0, 5.0, 99.5, 5.0), (600, *BOOK[1:])]
    assert _bid_fills(quotes, [], "conservative") == [(300, 1.0)]
    assert _bid_fills(quotes, [], "optimistic") == []


def test_queue_ahead_is_capped_by_the_displayed_size() -> None:
    trades = [(500, 99.5, 1.5, -1)]
    assert _bid_fills([BOOK], trades, "conservative") == []
    # The level shrinks to one coin, so at most one coin can still be ahead
    shrunk = [BOOK, (300, 99.5, 1.0, 100.5, 5.0)]
    assert _bid_fills(shrunk, trades, "conservative") == [(500, 0.5)]


def test_queue_ahead_is_gone_once_the_level_has_emptied() -> None:
    quotes = [BOOK, (300, 99.0, 5.0, 100.5, 5.0), (400, *BOOK[1:])]
    trades = [(500, 99.5, 0.5, -1)]
    assert _bid_fills(quotes, trades, "conservative") == [(500, 0.5)]


def test_a_deep_order_queues_once_its_level_is_the_touch() -> None:
    at_price = [(500, 99.0, 6.0, -1)]
    # Deeper than the touch without L2 depth: only a print through it can fill
    assert _bid_fills([BOOK], at_price, "conservative", price=99.0) == []
    # Once 99.0 is the best bid with 5 coins shown, 6 coins there leave one
    quotes = [BOOK, (300, 99.0, 5.0, 100.5, 5.0)]
    assert _bid_fills(quotes, at_price, "conservative", price=99.0) == [(500, 1.0)]


def test_trades_come_before_quotes_at_equal_timestamps() -> None:
    quotes = [BOOK, (300, 98.5, 5.0, 99.0, 5.0)]
    fills = _bid_fills(quotes, [(300, 99.0, 0.25, -1)], "optimistic")
    assert fills == [(300, 0.25), (300, 0.75)]


def test_orders_are_cut_to_the_room_left_under_the_inventory_limit() -> None:
    # The new price at the second step posts a new order while 0.6 of a clip is held
    trades = [(200, 99.5, 0.6, -1), (1_200, 99.0, 0.7, -1), (1_300, 99.0, 0.7, -1)]
    fills = _bid_fills(
        [BOOK], trades, "optimistic", later_price=99.0, max_inventory_clips=1
    )
    assert fills == [(200, 0.6), (1_200, 0.4)]


@pytest.mark.parametrize("fill_model", MODELS)
@pytest.mark.parametrize("order_usd", (10.0, 1e4, 1e8))
def test_fills_never_exceed_the_volume_that_traded(
    fill_model: str, order_usd: float
) -> None:
    rng = np.random.default_rng(12)
    ts = np.sort(rng.integers(1, 60_000, size=600))
    side = rng.choice([-1, 1], size=len(ts))
    tape = _tape(
        [(t, *BOOK[1:]) for t in range(0, 60_001, 100)],
        [
            (int(t), 99.5 if s < 0 else 100.5, float(q), int(s))
            for t, s, q in zip(ts, side, rng.exponential(2.0, size=len(ts)))
        ],
    )
    cfg = ReplayConfig(
        fill_model=fill_model,  # type: ignore[arg-type]
        order_notional_usd=order_usd,
    )
    res = run_replay(build_replay_index(tape, 1_000), StaticTouchStrategy(), cfg)
    assert res.maker_fills > 0
    for s in (-1, 1):
        filled = sum(f.qty for f in res.fills if f.is_maker and f.side == s)
        assert filled <= tape.trade_qty[tape.trade_side == -s].sum() + 1e-9
