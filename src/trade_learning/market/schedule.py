"""Precomputed reservation schedules and their Python and C++20 replays."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .native import HAS_CPP_EXT, replay_reservation_schedule_cpp
from .replay import (
    Backend,
    MarketSnapshot,
    PrivateExecutionFeedback,
    QuoteAction,
    ReplayConfig,
    ReplayIndex,
    ReplayResult,
    run_replay,
)
from .strategies import _build_quotes_from_reservation


@dataclass(frozen=True)
class ReservationSchedule:
    """Strictly causal public-signal reservation & half-spread schedule.

    ``allow_*_mode[k]`` is 0 (no quote), 1 (quote) or 2 (quote only to reduce
    the position).
    """

    strategy_name: str
    base_res_shift_bps: np.ndarray
    inv_skew_bps_per_clip: np.ndarray
    half_spread_bid_bps: np.ndarray
    half_spread_ask_bps: np.ndarray
    allow_bid_mode: np.ndarray
    allow_ask_mode: np.ndarray
    emergency_taker_frac: float


class ReservationScheduleStrategy:
    """Python reference for the C++20 reservation-schedule kernel."""

    def __init__(self, schedule: ReservationSchedule) -> None:
        self.schedule = schedule
        self.name = schedule.strategy_name

    def reset(self, symbol: str, tick_size: float) -> None:
        pass

    def on_step(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> QuoteAction:
        s = self.schedule
        k = snapshot.step
        q = snapshot.inventory_clips
        bid_mode = s.allow_bid_mode[k]
        ask_mode = s.allow_ask_mode[k]
        taker_clips = 0
        if abs(q) >= math.ceil(s.emergency_taker_frac * snapshot.max_inventory_clips):
            taker_clips = -1 if q > 0 else 1
        return _build_quotes_from_reservation(
            snapshot,
            float(s.base_res_shift_bps[k]) - q * float(s.inv_skew_bps_per_clip[k]),
            float(s.half_spread_bid_bps[k]),
            float(s.half_spread_ask_bps[k]),
            allow_bid=bool(bid_mode == 1 or (bid_mode == 2 and q < 0)),
            allow_ask=bool(ask_mode == 1 or (ask_mode == 2 and q > 0)),
            taker_clips=taker_clips,
        )


def run_reservation_schedule(
    index: ReplayIndex,
    schedule: ReservationSchedule,
    cfg: ReplayConfig,
    *,
    record_fills: bool = False,
    backend: Backend = "auto",
) -> ReplayResult:
    """Execute a precomputed schedule, in C++20 when the extension is available."""
    if backend == "python" or (backend == "auto" and not HAS_CPP_EXT):
        return run_replay(
            index,
            ReservationScheduleStrategy(schedule),
            cfg,
            backend="python",
            record_fills=record_fills,
        )
    return replay_reservation_schedule_cpp(
        index,
        schedule.base_res_shift_bps,
        schedule.inv_skew_bps_per_clip,
        schedule.half_spread_bid_bps,
        schedule.half_spread_ask_bps,
        schedule.allow_bid_mode,
        schedule.allow_ask_mode,
        emergency_taker_frac=schedule.emergency_taker_frac,
        config=cfg,
        strategy_name=schedule.strategy_name,
        record_fills=record_fills,
    )
