"""Conservative, zero-leakage event-driven LOB replay engine.

Simulates passive market-making and optional aggressive flattening on real
tick-by-tick L1/L2 quote and signed-trade tapes with:
  * Strict causality: strategies observe only quotes/trades at or before ``t_k``,
    and own-fill markout feedback matures strictly after ``t_fill + delta_ms``.
  * Explicit order/cancel latency: stale resting quotes remain live and
    vulnerable to toxic pick-off during ``(t_k, t_k + latency_ms]``.
  * Volume-limited fills: a print never fills more than its own size, so an
    order can fill in parts and inventory is fractional in clips.
  * Crossed-quote fills: an order cannot outlive the opposite best quote moving
    through its price, with or without a print.
  * Two fill bounds: ``conservative`` (joins the back of the displayed queue, and
    also fills when the opposite quote only reaches its price) vs. ``optimistic``
    (front of queue at every price).
  * Exact algebraic PnL waterfall reconciliation to floating-point precision:
    ``Net PnL = Spread Capture + Markout + Residual Inventory Drift - Fees - Liq``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from . import native
from .data import DayTape

FillModel = Literal["conservative", "optimistic"]
Backend = Literal["auto", "cpp", "python"]

# Price comparison tolerance, and the size in clips below which a remainder is zero.
_PX_EPS = 1e-12
_CLIP_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    """Execution simulator parameters for one market-making backtest run."""

    decision_interval_ms: int = 1_000
    latency_ms: int = 50
    fill_model: FillModel = "conservative"
    maker_fee_bps: float = 0.0
    taker_fee_bps: float = 2.5
    order_notional_usd: float = 10_000.0
    max_inventory_clips: int = 10
    markout_horizons_ms: tuple[int, ...] = (100, 1_000, 5_000, 15_000, 60_000)
    primary_markout_ms: int = 5_000
    feedback_markout_ms: int = 1_000
    gtx_post_only: bool = True
    queue_cancel_fraction: float = 0.0
    record_trace: bool = False

    def __post_init__(self) -> None:
        if self.decision_interval_ms < 50:
            raise ValueError("decision_interval_ms must be >= 50")
        if self.latency_ms < 0 or self.latency_ms >= self.decision_interval_ms:
            raise ValueError("latency_ms must lie in [0, decision_interval_ms)")
        if self.fill_model not in ("conservative", "optimistic"):
            raise ValueError(f"Unsupported fill_model: {self.fill_model!r}")
        if self.order_notional_usd <= 0.0 or self.max_inventory_clips < 1:
            raise ValueError("order_notional_usd and max_inventory_clips must be > 0")
        if not (0.0 <= self.queue_cancel_fraction <= 1.0):
            raise ValueError("queue_cancel_fraction must lie in [0, 1]")
        if self.primary_markout_ms not in self.markout_horizons_ms:
            raise ValueError("primary_markout_ms must be in markout_horizons_ms")


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Strictly causal public market state visible to a strategy at ``ts_ms``."""

    step: int
    ts_ms: int
    bid_px: float
    bid_qty: float
    ask_px: float
    ask_qty: float
    mid_px: float
    spread_px: float
    spread_bps: float
    tick_size: float
    l1_imbalance: float
    microprice_skew_bps: float
    mid_ret_bps: float
    buy_vol: float
    sell_vol: float
    trade_count: int
    vol_imbalance: float
    sweep_intensity_ticks: float
    public_1s_impact_bps: float
    inventory_clips: int  # position rounded to whole clips, halves away from zero
    max_inventory_clips: int
    clip_qty: float
    time_remaining_frac: float


@dataclass(frozen=True, slots=True)
class MaturedMarkout:
    """A private own-fill markout that has causally matured by ``ts_ms``."""

    fill_ts_ms: int
    mature_ts_ms: int
    side: int
    depth_bps: float
    markout_bps: float
    is_latency_pickoff: bool


@dataclass(frozen=True, slots=True)
class PrivateExecutionFeedback:
    """Strictly causal private execution events from the prior decision step."""

    submitted_bid: bool
    submitted_ask: bool
    bid_depth_bps: float
    ask_depth_bps: float
    filled_bid: bool
    filled_ask: bool
    bid_pickoff: bool
    ask_pickoff: bool
    matured_markouts: tuple[MaturedMarkout, ...]


@dataclass(frozen=True, slots=True)
class QuoteAction:
    """Strategy quote/taker instruction issued at ``t_k`` (active at ``t_k + lat``)."""

    bid_px: float | None = None
    ask_px: float | None = None
    bid_clips: int = 0
    ask_clips: int = 0
    taker_clips: int = 0


class MarketMakingStrategy(Protocol):
    """Protocol implemented by all baseline and regime-adaptive MM strategies."""

    name: str

    def reset(self, symbol: str, tick_size: float) -> None: ...

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction: ...


@dataclass(slots=True)
class _RestingOrder:
    side: int  # +1 bid, -1 ask
    price: float
    depth_bps: float
    queue_ahead: float
    require_strict_through: bool
    remaining: float  # unfilled size in clips


@dataclass(frozen=True, slots=True)
class FillRecord:
    """Immutable record of one execution (maker or taker), possibly a partial fill."""

    ts_ms: int
    side: int
    qty: float
    price: float
    mid_at_fill: float
    fee_usd: float
    is_maker: bool
    is_latency_pickoff: bool
    depth_bps: float
    markout_bps_by_horizon: dict[int, float]


@dataclass(frozen=True)
class ReplayIndex:
    """Precomputed causal decision-grid features and internal execution pointers.

    Reusable across all strategies, latencies, fee tiers, and fill models on the
    same ``(tape, decision_interval_ms)`` pair for fast paired comparisons.
    """

    tape: DayTape
    decision_interval_ms: int
    decision_ts: np.ndarray
    q_idx: np.ndarray
    tr_start: np.ndarray
    tr_end: np.ndarray
    bid_px: np.ndarray
    bid_qty: np.ndarray
    ask_px: np.ndarray
    ask_qty: np.ndarray
    mid_px: np.ndarray
    spread_px: np.ndarray
    spread_bps: np.ndarray
    l1_imbalance: np.ndarray
    microprice_skew_bps: np.ndarray
    mid_ret_bps: np.ndarray
    buy_vol: np.ndarray
    sell_vol: np.ndarray
    trade_count: np.ndarray
    vol_imbalance: np.ndarray
    sweep_intensity_ticks: np.ndarray
    public_1s_impact_bps: np.ndarray
    # Internal simulator-only fast-path bounds over (decision_ts[k], decision_ts[k+1]]
    _fwd_min_sell_px: np.ndarray
    _fwd_max_buy_px: np.ndarray
    _fwd_tr_start: np.ndarray
    _fwd_tr_end: np.ndarray


def build_replay_index(
    tape: DayTape,
    decision_interval_ms: int = 1_000,
    *,
    backend: Backend = "auto",
) -> ReplayIndex:
    """Build strictly causal decision-grid arrays and fast execution indices."""
    if backend not in ("auto", "cpp", "python"):
        raise ValueError(f"Unsupported backend: {backend!r}")
    if backend == "cpp" or (backend == "auto" and native.HAS_CPP_EXT):
        return native.build_replay_index_cpp(tape, decision_interval_ms)

    t_start = int(tape.quote_ts_ms[0])
    t_end = int(tape.quote_ts_ms[-1])
    if t_end <= t_start + decision_interval_ms:
        raise ValueError("DayTape duration must exceed decision_interval_ms")

    decision_ts = np.arange(t_start, t_end, decision_interval_ms, dtype=np.int64)
    n_steps = len(decision_ts)

    # Strict causal quote lookup: latest quote with quote_ts_ms <= decision_ts[k]
    q_idx = np.searchsorted(tape.quote_ts_ms, decision_ts, side="right") - 1
    q_idx = np.clip(q_idx, 0, len(tape.quote_ts_ms) - 1)

    bp = tape.bid_px[q_idx]
    bq = tape.bid_qty[q_idx]
    ap = tape.ask_px[q_idx]
    aq = tape.ask_qty[q_idx]
    mid = 0.5 * (bp + ap)
    spread_px = ap - bp
    spread_bps = 1e4 * spread_px / mid
    denom_qty = bq + aq
    l1_imbal = (bq - aq) / np.where(denom_qty > 0.0, denom_qty, 1.0)
    micro = (bp * aq + ap * bq) / np.where(denom_qty > 0.0, denom_qty, 1.0)
    micro_skew_bps = 1e4 * (micro - mid) / mid

    mid_ret_bps = np.zeros(n_steps, dtype=np.float64)
    mid_ret_bps[1:] = 1e4 * (mid[1:] - mid[:-1]) / mid[:-1]

    # Causal trade boundaries: trades with trade_ts_ms <= decision_ts[k]
    tr_end = np.searchsorted(tape.trade_ts_ms, decision_ts, side="right")
    tr_start = np.empty_like(tr_end)
    tr_start[0] = tr_end[0]
    tr_start[1:] = tr_end[:-1]

    nt = len(tape.trade_ts_ms)
    t_qty = tape.trade_qty
    t_px = tape.trade_px
    t_side = tape.trade_side

    # Vectorized interval trade aggregates via prefix sums
    buy_mask = t_side == 1
    sell_mask = t_side == -1
    cs_buy = np.zeros(nt + 1, dtype=np.float64)
    cs_sell = np.zeros(nt + 1, dtype=np.float64)
    cs_buy_not = np.zeros(nt + 1, dtype=np.float64)
    cs_sell_not = np.zeros(nt + 1, dtype=np.float64)
    if nt > 0:
        np.cumsum(np.where(buy_mask, t_qty, 0.0), out=cs_buy[1:])
        np.cumsum(np.where(sell_mask, t_qty, 0.0), out=cs_sell[1:])
        np.cumsum(np.where(buy_mask, t_qty * t_px, 0.0), out=cs_buy_not[1:])
        np.cumsum(np.where(sell_mask, t_qty * t_px, 0.0), out=cs_sell_not[1:])

    buy_vol = cs_buy[tr_end] - cs_buy[tr_start]
    sell_vol = cs_sell[tr_end] - cs_sell[tr_start]
    trade_count = (tr_end - tr_start).astype(np.int32)
    tot_vol = buy_vol + sell_vol
    safe_tot_vol = np.where(tot_vol > 0.0, tot_vol, 1.0)
    vol_imbal = np.where(tot_vol > 0.0, (buy_vol - sell_vol) / safe_tot_vol, 0.0)

    # Per-interval max buy / min sell price using vectorized reduceat on active bins
    max_buy = np.full(n_steps, -np.inf, dtype=np.float64)
    min_sell = np.full(n_steps, np.inf, dtype=np.float64)
    if nt > 0:
        buy_px_only = np.where(buy_mask, t_px, -np.inf)
        sell_px_only = np.where(sell_mask, t_px, np.inf)
        nonempty = np.flatnonzero(tr_end > tr_start)
        if len(nonempty) > 0:
            # Map each trade to its strictly causal decision bin k where
            # decision_ts[k-1] < trade_ts <= decision_ts[k]
            bin_ids = np.searchsorted(decision_ts, tape.trade_ts_ms, side="left")
            in_range = (bin_ids >= 1) & (bin_ids < n_steps)
            if np.any(in_range):
                valid_bins = bin_ids[in_range]
                np.maximum.at(max_buy, valid_bins, buy_px_only[in_range])
                np.minimum.at(min_sell, valid_bins, sell_px_only[in_range])

    # Sweep intensity over (t_{k-1}, t_k] measured relative to prior BBO at t_{k-1}
    sweep_ticks = np.zeros(n_steps, dtype=np.float64)
    inv_tick = 1.0 / tape.tick_size
    if n_steps > 1:
        buy_sweep = np.where(
            np.isfinite(max_buy[1:]),
            np.maximum(0.0, (max_buy[1:] - ap[:-1]) * inv_tick),
            0.0,
        )
        sell_sweep = np.where(
            np.isfinite(min_sell[1:]),
            np.maximum(0.0, (bp[:-1] - min_sell[1:]) * inv_tick),
            0.0,
        )
        sweep_ticks[1:] = buy_sweep + sell_sweep

    # Strictly causal public 1-step trade markout/impact at step k:
    # Evaluates trades in (t_{k-2}, t_{k-1}] against current midpoint mid[k].
    # Positive means aggressor trades were followed by mid moving in aggressor's
    # direction (i.e. adverse for passive liquidity providers).
    pub_impact = np.zeros(n_steps, dtype=np.float64)
    if n_steps > 2:
        prev_buy_v = buy_vol[1:-1]
        prev_sell_v = sell_vol[1:-1]
        prev_tot_v = prev_buy_v + prev_sell_v
        prev_buy_not = cs_buy_not[tr_end[1:-1]] - cs_buy_not[tr_start[1:-1]]
        prev_sell_not = cs_sell_not[tr_end[1:-1]] - cs_sell_not[tr_start[1:-1]]
        # sum_i s_i * q_i * (mid[k] - p_i)
        #   = buy_v * mid[k] - buy_not - sell_v * mid[k] + sell_not
        signed_pnl_num = (
            (prev_buy_v - prev_sell_v) * mid[2:] - prev_buy_not + prev_sell_not
        )
        pub_impact[2:] = np.where(
            prev_tot_v > 0.0,
            1e4
            * signed_pnl_num
            / (np.where(prev_tot_v > 0.0, prev_tot_v, 1.0) * mid[1:-1]),
            0.0,
        )

    # Simulator-only forward slice pointers over (decision_ts[k], decision_ts[k+1]]
    fwd_tr_start = tr_end.copy()
    fwd_tr_end = np.empty_like(tr_end)
    fwd_tr_end[:-1] = tr_end[1:]
    fwd_tr_end[-1] = np.searchsorted(tape.trade_ts_ms, t_end, side="right")

    fwd_min_sell = np.full(n_steps, np.inf, dtype=np.float64)
    fwd_max_buy = np.full(n_steps, -np.inf, dtype=np.float64)
    if n_steps > 1:
        fwd_min_sell[:-1] = min_sell[1:]
        fwd_max_buy[:-1] = max_buy[1:]
    if fwd_tr_end[-1] > fwd_tr_start[-1]:
        s_lo, s_hi = int(fwd_tr_start[-1]), int(fwd_tr_end[-1])
        sl_side = t_side[s_lo:s_hi]
        sl_px = t_px[s_lo:s_hi]
        if np.any(sl_side == -1):
            fwd_min_sell[-1] = float(np.min(sl_px[sl_side == -1]))
        if np.any(sl_side == 1):
            fwd_max_buy[-1] = float(np.max(sl_px[sl_side == 1]))

    return ReplayIndex(
        tape=tape,
        decision_interval_ms=decision_interval_ms,
        decision_ts=decision_ts,
        q_idx=q_idx,
        tr_start=tr_start,
        tr_end=tr_end,
        bid_px=bp,
        bid_qty=bq,
        ask_px=ap,
        ask_qty=aq,
        mid_px=mid,
        spread_px=spread_px,
        spread_bps=spread_bps,
        l1_imbalance=l1_imbal,
        microprice_skew_bps=micro_skew_bps,
        mid_ret_bps=mid_ret_bps,
        buy_vol=buy_vol,
        sell_vol=sell_vol,
        trade_count=trade_count,
        vol_imbalance=vol_imbal,
        sweep_intensity_ticks=sweep_ticks,
        public_1s_impact_bps=pub_impact,
        _fwd_min_sell_px=fwd_min_sell,
        _fwd_max_buy_px=fwd_max_buy,
        _fwd_tr_start=fwd_tr_start,
        _fwd_tr_end=fwd_tr_end,
    )


def round_price_to_tick(price: float, tick_size: float, side: int) -> float:
    """Round bid DOWN and ask UP to the nearest valid exchange tick."""
    scaled = price / tick_size
    ticks = math.floor(scaled + 1e-9) if side > 0 else math.ceil(scaled - 1e-9)
    return round(max(1.0, float(ticks)) * tick_size, 8)


@dataclass(frozen=True)
class ReplayResult:
    """Complete reconciled accounting, waterfall, and microstructure diagnostics."""

    symbol: str
    date: str
    strategy: str
    config: ReplayConfig
    n_steps: int
    clip_qty: float
    capital_usd: float
    traded_notional_usd: float
    # Exact USD ledger & waterfall
    net_pnl_usd: float
    reconciled_pnl_usd: float
    reconciliation_error_usd: float
    spread_capture_usd: float
    markout_pnl_usd: float
    residual_inventory_pnl_usd: float
    fees_usd: float
    liquidation_cost_usd: float
    # Normalized bps per traded notional (edge/fill) and bps/day (on risk capital)
    net_pnl_bps_day: float
    net_pnl_bps_notional: float
    spread_capture_bps_notional: float
    markout_bps_notional: float
    residual_inventory_bps_notional: float
    fees_bps_notional: float
    liquidation_bps_notional: float
    reconciliation_error_bps_day: float
    # Execution & risk diagnostics
    maker_fills: int  # executions, counting each partial fill
    maker_clips: float  # filled maker size in clips
    taker_fills: int
    latency_pickoff_fills: int
    submitted_sides: int
    fill_rate: float  # maker_clips / submitted_sides
    gtx_rejects: int
    terminal_inventory_clips: float
    mean_abs_inventory_clips: float
    max_abs_inventory_clips: float
    avg_holding_time_s: float
    markout_curve_bps: dict[int, float]
    markout_by_depth_bps: dict[str, dict[int, float]]
    fills: tuple[FillRecord, ...] = field(repr=False)
    trace: dict[str, np.ndarray] | None = field(default=None, repr=False)


def _l2_queue_at_price(
    tape: DayTape, q_pos: int, side: int, price: float
) -> tuple[float, bool]:
    """Return ``(queue_ahead, require_strict_through)`` using 5-level L2 if present."""
    if not tape.has_l2:
        return 0.0, True
    assert tape.l2_bid_px is not None and tape.l2_bid_qty is not None
    assert tape.l2_ask_px is not None and tape.l2_ask_qty is not None
    levels_px = tape.l2_bid_px[q_pos] if side > 0 else tape.l2_ask_px[q_pos]
    levels_qty = tape.l2_bid_qty[q_pos] if side > 0 else tape.l2_ask_qty[q_pos]
    tol = 0.25 * tape.tick_size
    for lv in range(len(levels_px)):
        if abs(levels_px[lv] - price) <= tol:
            return float(levels_qty[lv]), False
    # Price between two L2 levels (e.g. improving L2 level 2): zero visible queue
    if side > 0 and price > levels_px[-1] + tol:
        return 0.0, False
    if side < 0 and price < levels_px[-1] - tol:
        return 0.0, False
    # Deeper than L5: fall back to strict trade-through
    return 0.0, True


def _whole_clips(position: float) -> int:
    """Round a fractional position to whole clips, halves away from zero."""
    whole = math.floor(abs(position) + 0.5)
    return whole if position >= 0.0 else -whole


def _scan_resting_order(
    order: _RestingOrder,
    trades: tuple[list[int], list[float], list[float], list[int]],
    t_lo: int,
    t_hi: int,
    quotes: tuple[list[int], list[float], list[float], list[float]],
    q_lo: int,
    q_hi: int,
    clip_qty: float,
    conservative: bool,
) -> list[tuple[int, float]]:
    """Walk one order through the trades and quotes of a window, in time order.

    ``quotes`` holds ``(ts, own_px, own_qty, opp_px)`` seen from the order's side.
    At equal timestamps trades come first, since quote updates trail the prints
    that cause them. Mutates ``order`` and returns ``(fill_ts_ms, clips)`` pairs.

    Rules:
      * A print through the order's price, or at its price once the queue ahead is
        exhausted, fills at most its own size.
      * The opposite best quote moving through the price fills the remainder: a
        live order would have traded. When it only reaches the price, the seller
        may have been post-only, so just the conservative bound fills.
      * Conservative queue: size ahead never exceeds the size displayed at the
        price while it is the touch, and is zero once the level has emptied.
    """
    t_ts, t_px, t_qty, t_side = trades
    q_ts, own_px, own_qty, opp_px = quotes
    side = order.side
    px = order.price
    out: list[tuple[int, float]] = []
    i, j = t_lo, q_lo
    while order.remaining > 0.0 and (i < t_hi or j < q_hi):
        if i < t_hi and (j >= q_hi or t_ts[i] <= q_ts[j]):
            if t_side[i] != -side:
                i += 1
                continue
            gap = side * (t_px[i] - px)  # negative: traded through the order
            avail = 0.0
            if gap < -_PX_EPS:
                avail = t_qty[i]
            elif gap <= _PX_EPS and not order.require_strict_through:
                order.queue_ahead -= t_qty[i]
                if order.queue_ahead < 0.0:
                    avail = -order.queue_ahead
                    order.queue_ahead = 0.0
            if avail > 0.0:
                clips = avail / clip_qty
                if order.remaining - clips <= _CLIP_EPS:
                    clips = order.remaining
                order.remaining -= clips
                out.append((t_ts[i], clips))
            i += 1
        else:
            cross = side * (opp_px[j] - px)
            if cross < -_PX_EPS or (conservative and cross <= _PX_EPS):
                out.append((q_ts[j], order.remaining))
                order.remaining = 0.0
            elif conservative:
                gap = side * (own_px[j] - px)
                if gap < -_PX_EPS:
                    order.queue_ahead = 0.0
                    order.require_strict_through = False
                elif gap <= _PX_EPS:
                    if order.require_strict_through:
                        order.queue_ahead = own_qty[j]
                        order.require_strict_through = False
                    elif own_qty[j] < order.queue_ahead:
                        order.queue_ahead = own_qty[j]
            j += 1
    return out


def run_replay(
    index: ReplayIndex,
    strategy: MarketMakingStrategy,
    config: ReplayConfig | None = None,
    *,
    backend: Backend = "auto",
    record_fills: bool = True,
) -> ReplayResult:
    """Execute a strictly causal single-day replay for ``strategy``.

    Parameters
    ----------
    backend:
        Execution backend selector: ``"auto"`` (uses C++20 when available for
        built-in strategies and falls back seamlessly to Python otherwise),
        ``"cpp"`` (requires the compiled C++20 extension and a supported
        built-in strategy), or ``"python"`` (pure-Python reference loop).
    record_fills:
        If ``True`` (default), populate ``ReplayResult.fills`` with per-fill
        ``FillRecord`` entries; set ``False`` for maximum sweep throughput when
        only aggregate accounting and markout diagnostics are needed.
    """
    if backend not in ("auto", "cpp", "python"):
        raise ValueError(f"Unsupported backend: {backend!r}")
    cfg = config or ReplayConfig()
    if backend == "cpp":
        return native.run_strategy_object_cpp(
            index, strategy, cfg, record_fills=record_fills
        )
    if (
        backend == "auto"
        and native.HAS_CPP_EXT
        and native.can_accelerate_strategy(strategy)
    ):
        return native.run_strategy_object_cpp(
            index, strategy, cfg, record_fills=record_fills
        )

    tape = index.tape
    tick = tape.tick_size
    n_steps = len(index.decision_ts)
    if n_steps < 2:
        raise ValueError("ReplayIndex must contain at least 2 decision steps")

    mid_0 = float(index.mid_px[0])
    clip_qty = cfg.order_notional_usd / mid_0
    capital_usd = cfg.order_notional_usd * cfg.max_inventory_clips

    strategy.reset(tape.symbol, tick)

    # Precompute latency activation indices (internal only; never visible to strategy)
    q_ts = tape.quote_ts_ms
    q_bp = tape.bid_px
    q_bq = tape.bid_qty
    q_ap = tape.ask_px
    q_aq = tape.ask_qty
    q_mid = 0.5 * (q_bp + q_ap)
    t_ts = tape.trade_ts_ms
    t_px = tape.trade_px
    t_qty = tape.trade_qty
    t_side = tape.trade_side
    t_ts_l: list[int] = t_ts.tolist()
    t_px_l: list[float] = t_px.tolist()
    t_qty_l: list[float] = t_qty.tolist()
    t_side_l: list[int] = t_side.tolist()
    trades_l = (t_ts_l, t_px_l, t_qty_l, t_side_l)
    q_ts_l: list[int] = q_ts.tolist()
    q_bp_l: list[float] = q_bp.tolist()
    q_ap_l: list[float] = q_ap.tolist()
    bid_quotes = (q_ts_l, q_bp_l, q_bq.tolist(), q_ap_l)
    ask_quotes = (q_ts_l, q_ap_l, q_aq.tolist(), q_bp_l)

    act_ts = np.minimum(index.decision_ts + cfg.latency_ms, int(q_ts[-1]))
    act_q_idx = np.clip(
        np.searchsorted(q_ts, act_ts, side="right") - 1, 0, len(q_ts) - 1
    )
    act_tr_idx = np.searchsorted(t_ts, act_ts, side="right")
    # Quotes seen by decision_ts[k], and by the end of step k
    dec_q_end = np.searchsorted(q_ts, index.decision_ts, side="right")
    step_q_end = np.append(dec_q_end[1:], len(q_ts))

    # Accounting state (use exact cash_flows list + math.fsum at finalization
    # to eliminate floating-point drift across ~10^5 intraday fills)
    cash_flows: list[float] = []
    running_cash_usd = 0.0
    pos = 0.0  # signed position in clips
    traded_notional = 0.0
    maker_clips = 0.0
    taker_clips_done = 0.0
    maker_fills = 0
    taker_fills = 0
    pickoff_fills = 0
    submitted_sides = 0
    gtx_rejects = 0

    active_bid: _RestingOrder | None = None
    active_ask: _RestingOrder | None = None

    # Causal pending own-fill markout queue, ordered by maturity and so by fill
    # time. Exact timestamp ties keep booking order: bid before ask.
    # (mature_ts_ms, fill_ts_ms, side, depth_bps, fill_mid, is_pickoff)
    pending_mk: deque[tuple[int, int, int, float, float, bool]] = deque()
    raw_fills: list[
        tuple[int, int, float, float, float, float, bool, bool, float, float]
    ] = []

    inv_abs_sum = 0.0
    max_abs_inv = 0.0
    prev_feedback = PrivateExecutionFeedback(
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

    trace_inv = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None
    trace_mtm = np.empty(n_steps, dtype=np.float64) if cfg.record_trace else None

    dec_ts = index.decision_ts
    bp_arr = index.bid_px
    bq_arr = index.bid_qty
    ap_arr = index.ask_px
    aq_arr = index.ask_qty
    mid_arr = index.mid_px
    spr_px_arr = index.spread_px
    spr_bps_arr = index.spread_bps
    l1_arr = index.l1_imbalance
    micro_arr = index.microprice_skew_bps
    ret_arr = index.mid_ret_bps
    bv_arr = index.buy_vol
    sv_arr = index.sell_vol
    tc_arr = index.trade_count
    vi_arr = index.vol_imbalance
    sw_arr = index.sweep_intensity_ticks
    imp_arr = index.public_1s_impact_bps
    fwd_tr_s = index._fwd_tr_start
    fwd_tr_e = index._fwd_tr_end

    maker_fee_rate = cfg.maker_fee_bps * 1e-4
    taker_fee_rate = cfg.taker_fee_bps * 1e-4
    qmax = cfg.max_inventory_clips
    conservative = cfg.fill_model == "conservative"
    q_keep_frac = 1.0 - cfg.queue_cancel_fraction
    inv_n = 1.0 / n_steps
    has_lat = cfg.latency_ms > 0
    fb_mk_ms = cfg.feedback_markout_ms

    def _book_fill(
        fill_ts: int,
        side: int,
        fill_px: float,
        is_maker: bool,
        is_pickoff: bool,
        depth_bps: float,
        clips: float,
    ) -> None:
        nonlocal running_cash_usd, pos, traded_notional
        nonlocal maker_fills, taker_fills, pickoff_fills
        nonlocal maker_clips, taker_clips_done
        qty = clip_qty * clips
        fee_rate = maker_fee_rate if is_maker else taker_fee_rate
        fee_usd = qty * fill_px * fee_rate
        cf = -(side * qty * fill_px + fee_usd)
        cash_flows.append(cf)
        running_cash_usd += cf
        pos += side * clips
        whole = _whole_clips(pos)
        if abs(pos - whole) <= _CLIP_EPS:
            pos = float(whole)
        traded_notional += qty * fill_px
        if is_maker:
            maker_fills += 1
            maker_clips += clips
        else:
            taker_fills += 1
            taker_clips_done += clips
        if is_pickoff:
            pickoff_fills += 1
        # Use strictly pre-trade quote midpoint (quote_ts_ms < fill_ts) so
        # instantaneous trade impact is attributed to markout, not spread capture.
        fq_pos = int(np.searchsorted(q_ts, fill_ts, side="left")) - 1
        fq_pos = max(0, min(fq_pos, len(q_mid) - 1))
        fill_mid = float(q_mid[fq_pos])
        raw_fills.append(
            (
                fill_ts,
                side,
                qty,
                fill_px,
                fill_mid,
                fee_usd,
                is_maker,
                is_pickoff,
                depth_bps,
                clips,
            )
        )
        if is_maker:
            # The bid is checked first, so an ask booked later may have filled earlier.
            mature_ts = fill_ts + fb_mk_ms
            slot = len(pending_mk)
            while slot > 0 and pending_mk[slot - 1][0] > mature_ts:
                slot -= 1
            pending_mk.insert(
                slot, (mature_ts, fill_ts, side, depth_bps, fill_mid, is_pickoff)
            )

    def _work_order(
        order: _RestingOrder | None, t_lo: int, t_hi: int, q_lo: int, q_hi: int, pickoff: bool
    ) -> bool:
        """Run one resting order through a window; return whether it traded."""
        if order is None or order.remaining <= 0.0:
            return False
        fills = _scan_resting_order(
            order,
            trades_l,
            t_lo,
            t_hi,
            bid_quotes if order.side > 0 else ask_quotes,
            q_lo,
            q_hi,
            clip_qty,
            conservative,
        )
        for fts, clips in fills:
            _book_fill(
                fts, order.side, order.price, True, pickoff, order.depth_bps, clips
            )
        return bool(fills)

    for k in range(n_steps):
        ts_k = int(dec_ts[k])

        # Deliver ONLY causally matured own-fill markouts (mature_ts <= ts_k)
        matured_list: list[MaturedMarkout] = []
        while pending_mk and pending_mk[0][0] <= ts_k:
            mat_ts, f_ts, f_side, f_depth, f_mid, f_pick = pending_mk.popleft()
            m_pos = int(np.searchsorted(q_ts, mat_ts, side="right")) - 1
            m_pos = max(0, min(m_pos, len(q_mid) - 1))
            mat_mid = float(q_mid[m_pos])
            mk_bps = f_side * 1e4 * (mat_mid - f_mid) / f_mid
            matured_list.append(
                MaturedMarkout(
                    fill_ts_ms=f_ts,
                    mature_ts_ms=mat_ts,
                    side=f_side,
                    depth_bps=f_depth,
                    markout_bps=mk_bps,
                    is_latency_pickoff=f_pick,
                )
            )

        if matured_list:
            fb_for_step = PrivateExecutionFeedback(
                submitted_bid=prev_feedback.submitted_bid,
                submitted_ask=prev_feedback.submitted_ask,
                bid_depth_bps=prev_feedback.bid_depth_bps,
                ask_depth_bps=prev_feedback.ask_depth_bps,
                filled_bid=prev_feedback.filled_bid,
                filled_ask=prev_feedback.filled_ask,
                bid_pickoff=prev_feedback.bid_pickoff,
                ask_pickoff=prev_feedback.ask_pickoff,
                matured_markouts=tuple(matured_list),
            )
        else:
            fb_for_step = prev_feedback

        snap = MarketSnapshot(
            step=k,
            ts_ms=ts_k,
            bid_px=float(bp_arr[k]),
            bid_qty=float(bq_arr[k]),
            ask_px=float(ap_arr[k]),
            ask_qty=float(aq_arr[k]),
            mid_px=float(mid_arr[k]),
            spread_px=float(spr_px_arr[k]),
            spread_bps=float(spr_bps_arr[k]),
            tick_size=tick,
            l1_imbalance=float(l1_arr[k]),
            microprice_skew_bps=float(micro_arr[k]),
            mid_ret_bps=float(ret_arr[k]),
            buy_vol=float(bv_arr[k]),
            sell_vol=float(sv_arr[k]),
            trade_count=int(tc_arr[k]),
            vol_imbalance=float(vi_arr[k]),
            sweep_intensity_ticks=float(sw_arr[k]),
            public_1s_impact_bps=float(imp_arr[k]),
            inventory_clips=_whole_clips(pos),
            max_inventory_clips=qmax,
            clip_qty=clip_qty,
            time_remaining_frac=max(0.0, (n_steps - 1 - k) * inv_n),
        )

        inv_abs_sum += abs(pos)
        if abs(pos) > max_abs_inv:
            max_abs_inv = abs(pos)
        if trace_inv is not None and trace_mtm is not None:
            trace_inv[k] = pos
            trace_mtm[k] = running_cash_usd + pos * clip_qty * float(mid_arr[k])

        action = strategy.on_step(snap, fb_for_step)

        # ---- Execution over (dec_ts[k], dec_ts[k+1]] ----
        i_start = int(fwd_tr_s[k])
        i_act = int(act_tr_idx[k])
        i_end = int(fwd_tr_e[k])
        if i_act < i_start:
            i_act = i_start
        if i_act > i_end:
            i_act = i_end

        q_start = int(dec_q_end[k])
        q_act = int(act_q_idx[k]) + 1
        q_end = int(step_q_end[k])

        # Phase A: Latency vulnerability window (dec_ts[k], act_ts[k]] on OLD quotes
        step_bid_pickoff = False
        step_ask_pickoff = False
        if has_lat:
            step_bid_pickoff = _work_order(
                active_bid, i_start, i_act, q_start, q_act, True
            )
            step_ask_pickoff = _work_order(
                active_ask, i_start, i_act, q_start, q_act, True
            )
        step_filled_bid = step_bid_pickoff
        step_filled_ask = step_ask_pickoff

        # Phase B: Activation at act_ts[k]
        aq_pos = int(act_q_idx[k])
        act_b = float(q_bp[aq_pos])
        act_bq = float(q_bq[aq_pos])
        act_a = float(q_ap[aq_pos])
        act_aq = float(q_aq[aq_pos])
        act_mid = 0.5 * (act_b + act_a)

        # Optional aggressive taker clip (e.g. emergency inventory trim)
        if action.taker_clips != 0:
            tk_side = 1 if action.taker_clips > 0 else -1
            if -qmax <= pos + tk_side <= qmax:
                tk_px = act_a if tk_side > 0 else act_b
                _book_fill(int(act_ts[k]), tk_side, tk_px, False, False, 0.0, 1.0)

        # Update resting bid: at most one clip, and never past the inventory limit
        bid_room = min(1.0, qmax - pos)
        new_bid: _RestingOrder | None = None
        sub_bid = False
        bid_depth_bps = 0.0
        if (
            action.bid_clips > 0
            and action.bid_px is not None
            and np.isfinite(action.bid_px)
            and bid_room > _CLIP_EPS
        ):
            p_b = round_price_to_tick(float(action.bid_px), tick, side=1)
            if cfg.gtx_post_only and p_b >= act_a - 1e-12:
                gtx_rejects += 1
            else:
                sub_bid = True
                submitted_sides += 1
                bid_depth_bps = max(0.0, 1e4 * (act_mid - p_b) / act_mid)
                if (
                    active_bid is not None
                    and active_bid.remaining > 0.0
                    and abs(active_bid.price - p_b) <= _PX_EPS
                ):
                    # Preserve time priority in queue when price is unchanged
                    new_bid = _RestingOrder(
                        side=1,
                        price=p_b,
                        depth_bps=bid_depth_bps,
                        queue_ahead=active_bid.queue_ahead,
                        require_strict_through=active_bid.require_strict_through,
                        remaining=min(active_bid.remaining, bid_room),
                    )
                elif not conservative:
                    new_bid = _RestingOrder(1, p_b, bid_depth_bps, 0.0, False, bid_room)
                else:
                    if p_b > act_b + 1e-12:
                        new_bid = _RestingOrder(1, p_b, bid_depth_bps, 0.0, False, bid_room)
                    elif abs(p_b - act_b) <= 1e-12:
                        new_bid = _RestingOrder(
                            1, p_b, bid_depth_bps, act_bq * q_keep_frac, False, bid_room
                        )
                    else:
                        q_ah, req_str = _l2_queue_at_price(tape, aq_pos, 1, p_b)
                        new_bid = _RestingOrder(
                            1, p_b, bid_depth_bps, q_ah * q_keep_frac, req_str, bid_room
                        )
        active_bid = new_bid

        # Update resting ask: at most one clip, and never past the inventory limit
        ask_room = min(1.0, qmax + pos)
        new_ask: _RestingOrder | None = None
        sub_ask = False
        ask_depth_bps = 0.0
        if (
            action.ask_clips > 0
            and action.ask_px is not None
            and np.isfinite(action.ask_px)
            and ask_room > _CLIP_EPS
        ):
            p_a = round_price_to_tick(float(action.ask_px), tick, side=-1)
            if cfg.gtx_post_only and p_a <= act_b + 1e-12:
                gtx_rejects += 1
            else:
                sub_ask = True
                submitted_sides += 1
                ask_depth_bps = max(0.0, 1e4 * (p_a - act_mid) / act_mid)
                if (
                    active_ask is not None
                    and active_ask.remaining > 0.0
                    and abs(active_ask.price - p_a) <= _PX_EPS
                ):
                    new_ask = _RestingOrder(
                        side=-1,
                        price=p_a,
                        depth_bps=ask_depth_bps,
                        queue_ahead=active_ask.queue_ahead,
                        require_strict_through=active_ask.require_strict_through,
                        remaining=min(active_ask.remaining, ask_room),
                    )
                elif not conservative:
                    new_ask = _RestingOrder(-1, p_a, ask_depth_bps, 0.0, False, ask_room)
                else:
                    if p_a < act_a - 1e-12:
                        new_ask = _RestingOrder(-1, p_a, ask_depth_bps, 0.0, False, ask_room)
                    elif abs(p_a - act_a) <= 1e-12:
                        new_ask = _RestingOrder(
                            -1, p_a, ask_depth_bps, act_aq * q_keep_frac, False, ask_room
                        )
                    else:
                        q_ah, req_str = _l2_queue_at_price(tape, aq_pos, -1, p_a)
                        new_ask = _RestingOrder(
                            -1, p_a, ask_depth_bps, q_ah * q_keep_frac, req_str, ask_room
                        )
        active_ask = new_ask

        # Phase C: Active quoting window (act_ts[k], dec_ts[k+1]]
        if _work_order(active_bid, i_act, i_end, q_act, q_end, False):
            step_filled_bid = True
        if _work_order(active_ask, i_act, i_end, q_act, q_end, False):
            step_filled_ask = True

        prev_feedback = PrivateExecutionFeedback(
            submitted_bid=sub_bid,
            submitted_ask=sub_ask,
            bid_depth_bps=bid_depth_bps,
            ask_depth_bps=ask_depth_bps,
            filled_bid=step_filled_bid,
            filled_ask=step_filled_ask,
            bid_pickoff=step_bid_pickoff,
            ask_pickoff=step_ask_pickoff,
            matured_markouts=(),
        )

    # ---- Terminal Liquidation & Exact Waterfall Reconciliation ----
    end_b = float(q_bp[-1])
    end_a = float(q_ap[-1])
    end_mid = 0.5 * (end_b + end_a)
    end_ts = int(q_ts[-1])

    q_term_qty = pos * clip_qty
    if pos > 0.0:
        liq_spread = q_term_qty * (end_mid - end_b)
        liq_fee = q_term_qty * end_b * taker_fee_rate
        liq_cost_usd = liq_spread + liq_fee
    elif pos < 0.0:
        liq_spread = abs(q_term_qty) * (end_a - end_mid)
        liq_fee = abs(q_term_qty) * end_a * taker_fee_rate
        liq_cost_usd = liq_spread + liq_fee
    else:
        liq_cost_usd = 0.0

    cash_usd = math.fsum(cash_flows)
    net_pnl_usd = cash_usd + q_term_qty * end_mid - liq_cost_usd

    # Build FillRecord list with multi-horizon markouts & exact telescoping waterfall
    spread_terms: list[float] = []
    markout_terms: list[float] = []
    resid_terms: list[float] = []
    fee_terms: list[float] = []

    horizons = cfg.markout_horizons_ms
    mk_sums = {h: 0.0 for h in horizons}
    mk_wts = 0.0
    depth_buckets = ("touch_0_1bp", "near_1_3bp", "deep_3bp_plus")
    mk_depth_sums = {b: {h: 0.0 for h in horizons} for b in depth_buckets}
    mk_depth_wts = {b: 0.0 for b in depth_buckets}

    fill_records: list[FillRecord] = []
    if raw_fills:
        fill_ts_arr = np.fromiter((r[0] for r in raw_fills), dtype=np.int64)
        mk_mid_by_h: dict[int, np.ndarray] = {}
        for h in horizons:
            target_ts = np.minimum(fill_ts_arr + h, end_ts)
            idx_h = np.clip(
                np.searchsorted(q_ts, target_ts, side="right") - 1, 0, len(q_mid) - 1
            )
            mk_mid_by_h[h] = q_mid[idx_h]

        prim_mids = mk_mid_by_h[cfg.primary_markout_ms]
        for i, rec in enumerate(raw_fills):
            f_ts, f_side, f_qty, f_px, f_mid, f_fee, is_mk, is_pk, f_depth, f_clips = rec
            dq = f_side * f_qty
            m_star = float(prim_mids[i])
            spread_terms.append(dq * (f_mid - f_px))
            markout_terms.append(dq * (m_star - f_mid))
            resid_terms.append(dq * (end_mid - m_star))
            fee_terms.append(f_fee)

            mk_dict: dict[int, float] = {}
            bname = (
                "touch_0_1bp"
                if f_depth < 1.0
                else ("near_1_3bp" if f_depth < 3.0 else "deep_3bp_plus")
            )
            if is_mk:
                mk_wts += f_clips
                mk_depth_wts[bname] += f_clips
            for h in horizons:
                mk_val = f_side * 1e4 * (float(mk_mid_by_h[h][i]) - f_mid) / f_mid
                mk_dict[h] = mk_val
                if is_mk:
                    mk_sums[h] += f_clips * mk_val
                    mk_depth_sums[bname][h] += f_clips * mk_val

            if record_fills:
                fill_records.append(
                    FillRecord(
                        ts_ms=f_ts,
                        side=f_side,
                        qty=f_qty,
                        price=f_px,
                        mid_at_fill=f_mid,
                        fee_usd=f_fee,
                        is_maker=is_mk,
                        is_latency_pickoff=is_pk,
                        depth_bps=f_depth,
                        markout_bps_by_horizon=mk_dict,
                    )
                )

    spread_cap_usd = math.fsum(spread_terms)
    markout_usd = math.fsum(markout_terms)
    resid_inv_usd = math.fsum(resid_terms)
    total_fees_usd = math.fsum(fee_terms)
    reconciled_usd = (
        spread_cap_usd + markout_usd + resid_inv_usd - total_fees_usd - liq_cost_usd
    )
    recon_err_usd = net_pnl_usd - reconciled_usd

    day_scale = 1e4 / capital_usd
    not_scale = 1e4 / traded_notional if traded_notional > 0.0 else 0.0
    total_clips = maker_clips + taker_clips_done
    mean_abs_inv = inv_abs_sum / n_steps
    duration_s = n_steps * (cfg.decision_interval_ms / 1_000.0)
    # Little's Law average holding time (seconds per unit inventory turnover)
    avg_hold_s = (
        (mean_abs_inv * duration_s) / (0.5 * total_clips) if total_clips > 0.0 else 0.0
    )

    # Size-weighted mean markouts
    markout_curve = {
        h: (mk_sums[h] / mk_wts if mk_wts > 0.0 else 0.0) for h in horizons
    }
    markout_by_depth = {
        b: {
            h: (mk_depth_sums[b][h] / mk_depth_wts[b] if mk_depth_wts[b] > 0.0 else 0.0)
            for h in horizons
        }
        for b in depth_buckets
    }

    trace_dict = None
    if trace_inv is not None and trace_mtm is not None:
        trace_dict = {
            "ts_ms": dec_ts.copy(),
            "inventory_clips": trace_inv,
            "mtm_pnl_usd": trace_mtm,
        }

    return ReplayResult(
        symbol=tape.symbol,
        date=tape.date,
        strategy=strategy.name,
        config=cfg,
        n_steps=n_steps,
        clip_qty=clip_qty,
        capital_usd=capital_usd,
        traded_notional_usd=traded_notional,
        net_pnl_usd=net_pnl_usd,
        reconciled_pnl_usd=reconciled_usd,
        reconciliation_error_usd=recon_err_usd,
        spread_capture_usd=spread_cap_usd,
        markout_pnl_usd=markout_usd,
        residual_inventory_pnl_usd=resid_inv_usd,
        fees_usd=total_fees_usd,
        liquidation_cost_usd=liq_cost_usd,
        net_pnl_bps_day=net_pnl_usd * day_scale,
        net_pnl_bps_notional=net_pnl_usd * not_scale,
        spread_capture_bps_notional=spread_cap_usd * not_scale,
        markout_bps_notional=markout_usd * not_scale,
        residual_inventory_bps_notional=resid_inv_usd * not_scale,
        fees_bps_notional=total_fees_usd * not_scale,
        liquidation_bps_notional=liq_cost_usd * not_scale,
        reconciliation_error_bps_day=recon_err_usd * day_scale,
        maker_fills=maker_fills,
        maker_clips=maker_clips,
        taker_fills=taker_fills,
        latency_pickoff_fills=pickoff_fills,
        submitted_sides=submitted_sides,
        fill_rate=(maker_clips / submitted_sides) if submitted_sides > 0 else 0.0,
        gtx_rejects=gtx_rejects,
        terminal_inventory_clips=pos,
        mean_abs_inventory_clips=mean_abs_inv,
        max_abs_inventory_clips=max_abs_inv,
        avg_holding_time_s=avg_hold_s,
        markout_curve_bps=markout_curve,
        markout_by_depth_bps=markout_by_depth,
        fills=tuple(fill_records),
        trace=trace_dict,
    )
