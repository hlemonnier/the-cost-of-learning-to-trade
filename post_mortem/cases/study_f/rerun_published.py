"""Rerun the two published Study F windows from raw archives, and record what each passive exit took from the tape.

Usage: python rerun_published.py <clone of microstructure-alpha-lab at 38d4672> <work dir> <out.json>

Needs the clone's own environment and LOB_FORGE_BINANCE_BASE_URL if data.binance.vision is blocked. Every passive exit is
compared with the volume that traded at or through its limit price while the order was resting.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WINDOWS = {"2023-08-03": 3, "2024-03-21": 2}  # First day, and how many symbol-days fit in memory at once.


def record_exits(module: Any, log: list[dict[str, float]]) -> None:
    original = module.execute_fifo_passive_unwind

    def recorded(quotes: Any, trades: Any, **kwargs: Any) -> Any:
        result = original(quotes, trades, **kwargs)
        if result.passive_filled_qty > 0:
            limit = result.passive_notional / result.passive_filled_qty
            side = kwargs["side_to_close"]
            low = np.searchsorted(trades.ts_ms, kwargs["start_ts_ms"] + kwargs["order_latency_ms"], side="left")
            high = np.searchsorted(trades.ts_ms, result.exit_ts_ms, side="right")
            price, taker_sells = trades.price[low:high], trades.is_sell[low:high]
            reached = (side * (price - limit) >= -1e-9) & (taker_sells == (side == -1))
            volume = float(trades.qty[low:high][reached].sum())
            row = {"exit_ts_ms": int(result.exit_ts_ms), "limit": limit, "side": side}
            log.append(row | {"filled_usd": result.passive_notional, "volume_usd": volume * limit})
        return result

    module.execute_fifo_passive_unwind = recorded


def main(tree: Path, work: Path, out: Path) -> None:
    sys.path.insert(0, str(tree / "scripts"))
    import replicate_study_f as replicate
    import yaml
    from lob_forge import dislocation_strategy

    cfg = yaml.safe_load((tree / "configs/study.yaml").read_text())
    symbols = cfg["study_f_dislocation_alpha"]["symbols"]
    context = multiprocessing.get_context("spawn")
    results = {}
    exits: list[dict[str, float]] = []
    record_exits(dislocation_strategy, exits)
    for first, workers in WINDOWS.items():
        start = time.time()
        window = replicate.make_windows(first)[0]
        # A fresh process for each symbol-day gives its memory back. ProcessPoolExecutor(max_tasks_per_child=...) hung here.
        with context.Pool(workers, maxtasksperchild=1) as pool:
            jobs = [pool.apply_async(replicate.prepare_symbol_day, (cfg, s, d, work)) for d in window for s in symbols]
            for job in jobs:
                print(job.get(), flush=True)
        exits.clear()
        result = replicate.evaluate_window(cfg, window, work)
        # The development days are replayed to choose the threshold, and each fee cell repeats the same exits.
        opening = int(np.datetime64(window[-3], "ms").astype(np.int64))
        holdout = {tuple(e.values()): e for e in exits if e["exit_ts_ms"] >= opening}
        results[first] = {"window": result, "passive_exits": list(holdout.values()), "seconds": time.time() - start}
        shutil.rmtree(work / "ticks")
        shutil.rmtree(work / "processed")
        out.write_text(json.dumps(results))
        print(first, len(exits), round(time.time() - start), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
