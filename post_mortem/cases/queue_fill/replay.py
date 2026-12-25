"""Replay the study's days with one engine and record what each fill took from the tape.

Usage: python -I replay.py <published|switches> <repository tree> <cache dir> <dates.json> <out prefix>

`published` is the engine of commit 9bf335c. `switches` is the corrected engine of c413237 with switches.patch, which can
turn its two new fill rules off one at a time. The same code drives both, because both export the same functions.

Writes `<out>.csv` (one row per replay), `<out>_bins.csv` (fills grouped by their size over the print that caused them)
and `<out>_days.csv` (one row per asset-day: size of the prints, and the information coefficient of the alpha).
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

Row = dict[str, Any]
Table = dict[str, np.ndarray]

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
STUDIED = ("M1_PublicHMM_CJ", "M3_LeadLagHMM_CJ", "M4_AsymSkewLeadLagHMM_CJ")
CLIP_USD = 10_000.0
SIZES_USD = (0.01, 100.0, 1_000.0, CLIP_USD, 100_000.0)
RATIO_BINS = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1_000.0, np.inf)
# Engine name: (volume cap, quote-crossing rule). The published engine ignores the switches.
ENGINES = {"corrected": "11", "cap_only": "10", "cross_only": "01", "neither": "00"}


def eligible_volume(tape: Any, orders: Table, until: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """USD that could fill each order from its fill time to `until`: (first such print, all of them)."""
    ts, side, price = orders["ts_ms"], orders["side"], orders["price"]
    lo = np.searchsorted(tape.trade_ts_ms, ts, side="left")
    count = np.searchsorted(tape.trade_ts_ms, until, side="right") - lo
    order = np.repeat(np.arange(ts.size), count)
    j = np.repeat(lo - np.cumsum(count) + count, count) + np.arange(count.sum())
    hits = (tape.trade_side[j] == -side[order]) & (side[order] * (tape.trade_px[j] - price[order]) <= 1e-12)
    order, usd = order[hits], (tape.trade_qty[j] * price[order])[hits]
    first = np.zeros(ts.size)
    filled, where = np.unique(order, return_index=True)
    first[filled] = usd[where]
    return first, np.bincount(order, usd, minlength=ts.size)


def fill_table(result: Any, index: Any) -> Table:
    """One row per millisecond, side and price at which an order traded, with the volume that was there to fill it."""
    fills = result.fills
    keys, group = np.unique([(f.ts_ms, f.side, f.price) for f in fills], axis=0, return_inverse=True)
    # The repository's own split of a fill's profit: half-spread at the fill plus the 5 s markout
    edge = [
        f.qty * (f.side * (f.mid_at_fill - f.price) + f.markout_bps_by_horizon[5_000] * f.mid_at_fill / 1e4)
        for f in fills
    ]
    table = {
        "ts_ms": keys[:, 0].astype(np.int64),
        "side": keys[:, 1].astype(np.int64),
        "price": keys[:, 2],
        "fill_usd": np.bincount(group.ravel(), [f.qty * f.price for f in fills]),
        "edge_usd": np.bincount(group.ravel(), edge),
    }
    grid = np.append(index.decision_ts, np.iinfo(np.int64).max)
    step_end = grid[np.searchsorted(index.decision_ts, table["ts_ms"], side="left")]
    table["print_usd"], table["same_ms_usd"] = eligible_volume(index.tape, table, table["ts_ms"])
    table["step_usd"] = eligible_volume(index.tape, table, step_end)[1]
    return table


def conservation(t: Table) -> Row:
    """Totals behind check C1. A fill without any print has no ratio and is counted apart."""
    fill, taken = t["fill_usd"], np.minimum(t["fill_usd"], t["print_usd"])
    out: Row = {"fills": fill.size, "edge_usd": t["edge_usd"].sum()}
    out |= {"capped_usd": taken.sum(), "capped_edge_usd": (t["edge_usd"] * taken / fill).sum()}
    for name in ("print", "same_ms", "step"):
        volume = t[f"{name}_usd"]
        out |= {
            f"{name}_usd": volume.sum(),
            f"{name}_fills_above": (fill > volume * (1 + 1e-9)).sum(),
            f"{name}_fills_without": (volume == 0).sum(),
            f"{name}_excess_usd": np.maximum(fill - volume, 0).sum(),
            f"{name}_max_ratio": (fill[volume > 0] / volume[volume > 0]).max(initial=0.0),
        }
    return out


def ratio_bins(t: Table) -> list[Row]:
    """Fills, volume and 5 s edge by the ratio of the fill to the print that caused it."""
    covered = t["print_usd"] > 0
    ratio = np.divide(t["fill_usd"], t["print_usd"], out=np.full(covered.size, np.inf), where=covered)
    which = np.digitize(ratio * (1 - 1e-9), RATIO_BINS[1:-1])
    sums = {k: np.bincount(which, t[k], len(RATIO_BINS) - 1) for k in ("fill_usd", "print_usd", "edge_usd")}
    counts = np.bincount(which, minlength=len(RATIO_BINS) - 1)
    return [
        {"ratio_from": low, "ratio_to": high, "fills": counts[b]} | {k: v[b] for k, v in sums.items()}
        for b, (low, high) in enumerate(itertools.pairwise(RATIO_BINS))
    ]


def wanted(engine: str, strategy: str, usd: float) -> bool:
    """All sizes for the three studied strategies, the other strategies and the ablations at the published size only."""
    if strategy == "M2_ExecFeedbackHMM_CJ" and engine != "published":
        return False  # its likelihood was refitted by the commit that changed the engine
    full, studied = engine in ("published", "corrected"), strategy in STUDIED
    return (full and studied) or (usd == CLIP_USD and (full or studied))


def write(path: str, rows: list[Row]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


class Study:
    """The repository's frozen models, refitted on its six training days and checked against the committed ones."""

    def __init__(self, tree: Path, cache: Path) -> None:
        sys.path.insert(0, str(tree / "src"))
        from trade_learning.market import alpha, calibration, data, frontier, replay, strategies

        self.alpha, self.data, self.frontier, self.replay, self.strategies = alpha, data, frontier, replay, strategies
        self.cache = cache
        committed = json.loads((tree / "results/market/multi_regime_summary.json").read_text())
        self.params = {
            "params": strategies.StrategyParams(**committed["frozen_strategy_params"]),
            "alpha_params": strategies.AlphaStrategyParams(**committed["frozen_alpha_params"]),
            "dt_s": 1.0,
        }
        self.models = {}
        train = committed["splits"]["train"]
        btc = [self.tape("BTCUSDT", d) for d in train]
        for symbol in SYMBOLS:
            days = [replay.build_replay_index(self.tape(symbol, d), 1_000) for d in train]
            fitted = calibration.calibrate_on_training_days(days)
            head = alpha.fit_microstructure_alpha_model(days, btc_train_tapes=None if symbol == "BTCUSDT" else btc)
            beta = committed["alpha_models"][symbol]["combined_head"]["beta"]
            if not np.allclose(head.combined_head.beta, beta, rtol=1e-6, atol=1e-10):
                raise ValueError(f"{symbol}: the refitted model is not the committed one")
            self.models[symbol] = fitted, head

    def tape(self, symbol: str, date: str) -> Any:
        if not (self.cache / f"parsed/binance_um/{symbol}_{date}_g100.json").exists():
            raise FileNotFoundError(f"{symbol} {date}: run fetch.py first")
        return self.data.load_binance_um_day(symbol, date, cache_dir=self.cache)

    def day(self, symbol: str, date: str, engines: list[str]) -> tuple[list[Row], list[Row], Row]:
        fitted, head = self.models[symbol]
        index = self.replay.build_replay_index(self.tape(symbol, date), 1_000)
        btc = None if symbol == "BTCUSDT" else self.tape("BTCUSDT", date)
        signals = head.build_day_signals(index, btc_tape=btc, base_calibration=fitted)
        built = self.frontier.build_m3_m4_reservation_schedules(index, fitted, signals, **self.params)
        schedules = {s.strategy_name: s for s in built}
        ladder = self.strategies.build_extended_strategy_ladder(fitted, signals, **self.params)
        rows, bins = [], []
        for engine, strategy, usd in itertools.product(engines, ladder, SIZES_USD):
            if not wanted(engine, strategy.name, usd):
                continue
            os.environ["QF_VOLUME_CAP"], os.environ["QF_QUOTE_CROSS"] = ENGINES.get(engine, "11")
            config = self.replay.ReplayConfig(latency_ms=50, fill_model="optimistic", order_notional_usd=usd)
            record = strategy.name in STUDIED and usd == CLIP_USD and engine not in ("cross_only", "neither")
            if strategy.name in schedules:
                run, source = self.frontier.run_reservation_schedule, schedules[strategy.name]
            else:
                run, source = self.replay.run_replay, strategy
            start = time.process_time()
            result = run(index, source, config, record_fills=record)
            replayed = time.process_time()
            key = {"symbol": symbol, "date": date, "engine": engine, "strategy": strategy.name, "clip_usd": usd}
            row = key | {
                "net_pnl_usd": result.net_pnl_usd,
                "net_pnl_bps_day": result.net_pnl_bps_day,
                "traded_notional_usd": result.traded_notional_usd,
                "maker_fills": result.maker_fills,
                "mean_abs_inventory_clips": result.mean_abs_inventory_clips,
                "replay_cpu_seconds": replayed - start,
            }
            if record:
                table = fill_table(result, index)
                row |= conservation(table) | {"check_cpu_seconds": time.process_time() - replayed}
                bins += [key | b for b in ratio_bins(table)]
            rows.append(row)
        return rows, bins, self.describe(symbol, date, index, signals)

    def describe(self, symbol: str, date: str, index: Any, signals: Any) -> Row:
        usd = index.tape.trade_px * index.tape.trade_qty
        ahead = self.alpha.compute_day_forward_returns_bps(index, (5_000,))[5_000]
        valid = np.isfinite(ahead) & np.isfinite(signals.alpha_bps)
        return {
            "symbol": symbol,
            "date": date,
            "tape_usd": usd.sum(),
            "prints": usd.size,
            "median_print_usd": np.median(usd),
            "prints_below_clip": np.mean(usd < CLIP_USD),
            "volume_in_prints_below_clip": usd[usd < CLIP_USD].sum() / usd.sum(),
            "alpha_ic_5s": np.corrcoef(signals.alpha_bps[valid], ahead[valid])[0, 1],
        }


def main(mode: str, tree: Path, cache: Path, dates: list[str], out: str) -> None:
    study = Study(tree, cache)
    print("models fitted", round(time.process_time()), flush=True)
    rows, bins, days = [], [], []
    for date, symbol in itertools.product(dates, SYMBOLS):
        more_rows, more_bins, day = study.day(symbol, date, ["published"] if mode == "published" else list(ENGINES))
        rows, bins, days = rows + more_rows, bins + more_bins, [*days, day]
        print(date, symbol, round(time.process_time()), flush=True)
    write(f"{out}.csv", rows)
    write(f"{out}_bins.csv", bins)
    write(f"{out}_days.csv", days)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text()), sys.argv[5])
