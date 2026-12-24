"""Time the C++20 replay kernels against the Python reference on one real day.

Both backends replay the same day, every aggregate is compared, and the medians
go to a JSON file with the schema of ``results/market/cpp_benchmark.json``.

    python verification/benchmark_replay.py --cache-dir data/cache
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np

from trade_learning.market import native
from trade_learning.market.calibration import calibrate_on_training_days
from trade_learning.market.data import load_binance_um_day
from trade_learning.market.replay import ReplayConfig, ReplayResult, build_replay_index, run_replay
from trade_learning.market.schedule import ReservationSchedule, run_reservation_schedule
from trade_learning.market.strategies import build_strategy_ladder

SYMBOL, TRAIN_DATE, TEST_DATE = "BTCUSDT", "2023-08-12", "2023-08-17"


def _median_ms(run, reps: int):
    """Return the last result and the median wall-clock time in ms."""
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        result = run()
        times.append(1e3 * (time.perf_counter() - start))
    return result, statistics.median(times)


def _max_diff(a: ReplayResult, b: ReplayResult) -> float:
    pairs = [
        (getattr(a, f.name), getattr(b, f.name))
        for f in fields(ReplayResult)
        if isinstance(getattr(a, f.name), (int, float))
    ]
    return max(abs(float(x) - float(y)) for x, y in pairs)


def _compare(events: int, py_run, cpp_run, cpp_reps: int, py_reps: int) -> dict[str, float]:
    """Time ``py_run()`` and ``cpp_run(record_fills)`` and compare their aggregates."""
    reference, py_ms = _median_ms(py_run, py_reps)
    cpp_run(True)  # warm-up
    full, full_ms = _median_ms(lambda: cpp_run(True), cpp_reps)
    fast, fast_ms = _median_ms(lambda: cpp_run(False), cpp_reps)
    return {
        "python_ms": round(py_ms, 3),
        "cpp_ms": round(full_ms, 3),
        "cpp_fast_ms": round(fast_ms, 3),
        "speedup_x": round(py_ms / full_ms, 2),
        "speedup_fast_x": round(py_ms / fast_ms, 2),
        "cpp_fast_events_per_sec": round(1e3 * events / fast_ms),
        "maker_fills": full.maker_fills,
        "latency_pickoff_fills": full.latency_pickoff_fills,
        "reconciliation_error_usd": abs(full.reconciliation_error_usd),
        "max_py_vs_cpp_diff": max(_max_diff(reference, full), _max_diff(reference, fast)),
    }


def _touch_schedule(index) -> ReservationSchedule:
    n = len(index.decision_ts)
    half_spread = np.maximum(0.5 * index.spread_bps, 1e-6)
    on = np.ones(n, dtype=np.int8)
    return ReservationSchedule(
        strategy_name="AlwaysOnTouch",
        base_res_shift_bps=np.zeros(n),
        inv_skew_bps_per_clip=np.zeros(n),
        half_spread_bid_bps=half_spread,
        half_spread_ask_bps=half_spread,
        allow_bid_mode=on,
        allow_ask_mode=on,
        emergency_taker_frac=1.1,  # never crosses the spread
    )


def benchmark(cache_dir: str, py_reps: int, cpp_reps: int) -> dict[str, object]:
    train = build_replay_index(load_binance_um_day(SYMBOL, TRAIN_DATE, cache_dir), 1_000)
    calibration = calibrate_on_training_days([train])
    tape = load_binance_um_day(SYMBOL, TEST_DATE, cache_dir)
    events = len(tape.quote_ts_ms) + len(tape.trade_ts_ms)
    cfg = ReplayConfig(latency_ms=50, fill_model="conservative")

    idx_py, idx_py_ms = _median_ms(lambda: build_replay_index(tape, 1_000, backend="python"), py_reps)
    index, idx_cpp_ms = _median_ms(lambda: build_replay_index(tape, 1_000, backend="cpp"), cpp_reps)
    idx_diff = max(
        float(np.nanmax(np.abs(np.where(np.isfinite(a), a - b, 0.0)), initial=0.0))
        for a, b in ((getattr(idx_py, f), getattr(index, f)) for f in ("mid_px", "buy_vol", "sell_vol"))
    )

    strategies = {}
    for position, strategy in enumerate(build_strategy_ladder(calibration)):
        def run(backend: str, record_fills: bool = True, i: int = position) -> ReplayResult:
            fresh = build_strategy_ladder(calibration)[i]
            return run_replay(index, fresh, cfg, backend=backend, record_fills=record_fills)

        strategies[strategy.name] = _compare(
            events, lambda: run("python"), lambda rec: run("cpp", rec), cpp_reps, py_reps
        )
    schedule = _touch_schedule(index)
    kernel = _compare(
        events,
        lambda: run_reservation_schedule(index, schedule, cfg, backend="python"),
        lambda rec: run_reservation_schedule(index, schedule, cfg, backend="cpp", record_fills=rec),
        cpp_reps,
        py_reps,
    )
    total = {k: sum(s[k] for s in strategies.values()) for k in ("python_ms", "cpp_ms", "cpp_fast_ms")}
    return {
        "symbol": SYMBOL,
        "date": TEST_DATE,
        "source": tape.source,
        "n_quotes": len(tape.quote_ts_ms),
        "n_trades": len(tape.trade_ts_ms),
        "total_events": events,
        "n_steps": len(index.decision_ts),
        "build_replay_index": {
            "python_ms": round(idx_py_ms, 3),
            "cpp_ms": round(idx_cpp_ms, 3),
            "speedup_x": round(idx_py_ms / idx_cpp_ms, 2),
            "cpp_events_per_sec": round(1e3 * events / idx_cpp_ms),
            "max_array_diff": idx_diff,
        },
        "strategies": strategies,
        "reservation_schedule_kernel": kernel,
        "summary": {
            "total_ladder_python_ms": round(total["python_ms"], 3),
            "total_ladder_cpp_ms": round(total["cpp_ms"], 3),
            "total_ladder_cpp_fast_ms": round(total["cpp_fast_ms"], 3),
            "overall_ladder_speedup_x": round(total["python_ms"] / total["cpp_ms"], 2),
            "overall_ladder_fast_speedup_x": round(total["python_ms"] / total["cpp_fast_ms"], 2),
            "max_py_vs_cpp_diff": max(
                r["max_py_vs_cpp_diff"] for r in [*strategies.values(), kernel]
            ),
            "max_reconciliation_error_usd": max(
                r["reconciliation_error_usd"] for r in [*strategies.values(), kernel]
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--out", type=Path, default=Path("outputs/reproduction/cpp_benchmark.json"))
    parser.add_argument("--python-reps", type=int, default=2)
    parser.add_argument("--cpp-reps", type=int, default=7)
    args = parser.parse_args()
    if not native.HAS_CPP_EXT:
        raise SystemExit("The C++20 extension is not installed. See REPRODUCING.md.")

    day = benchmark(args.cache_dir, args.python_reps, args.cpp_reps)
    summary = day["summary"]
    if not math.isfinite(summary["max_py_vs_cpp_diff"]) or summary["max_py_vs_cpp_diff"] > 1e-9:
        raise SystemExit(f"Python and C++20 disagree by {summary['max_py_vs_cpp_diff']:.3e}")
    try:
        compiler = subprocess.run(["c++", "--version"], capture_output=True, text=True).stdout
    except OSError:
        compiler = ""
    payload = {
        "metadata": {
            "compiler": compiler.splitlines()[0] if compiler else "unknown",
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "config": {"decision_interval_ms": 1_000, "latency_ms": 50, "fill_model": "conservative"},
            "calibration_train_day": f"{SYMBOL} {TRAIN_DATE}",
            "timing_method": (
                f"median wall-clock ms ({args.python_reps} Python reps, "
                f"{args.cpp_reps} C++20 reps after warm-up)"
            ),
        },
        "binance_l1_day": day,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
