"""The long computations. Each one is stored under work/, so an interrupted run resumes where it stopped."""

from __future__ import annotations

import pickle
import sys
import time
from collections.abc import Callable
from typing import Any

import fetch
import repo
import walkforward

CACHE = repo.WORK / "cq_cache"
AUDITED, FIXED, FIRST = "6ba4bd2", "1c4ee0b", "d38ed6a"
YEAR = fetch.DATA / "fixed" / "binance_usdm_2024_2025_5m"
ALL = fetch.DATA / "fixed" / "binance_usdm_2024_2026_5m"
YEAR_FIRST = fetch.DATA / "first" / "binance_usdm_2024_2025_5m"

WALK_FORWARDS: dict[str, tuple[Any, ...]] = {
    "audited_year": (AUDITED, YEAR, 1000),
    "fixed_year": (FIXED, YEAR, 1000),
    "audited_all": (AUDITED, ALL, 2),
    "fixed_all": (FIXED, ALL, 2),
    "first_year": (FIRST, YEAR_FIRST, 1000),
    "audited_year_double_cost": (AUDITED, YEAR, 2, {"fee_bps_per_leg": 2.0, "half_spread_bps_per_leg": 0.30}),
    # The commits just before and just after the walk-forward began to pay for inherited positions
    "before_entry_charge": ("27fc636", YEAR_FIRST, 2),
    "after_entry_charge": ("9b0395a", YEAR_FIRST, 2),
}


def cached(name: str, build: Callable[[], Any]) -> Any:
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())["result"]
    start = time.time()
    result = build()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"seconds": time.time() - start, "result": result}))
    print(f"{name}: {time.time() - start:.0f} s", file=sys.stderr, flush=True)
    return result


def seconds() -> dict[str, float]:
    """Measured wall time of every stored computation."""
    return {p.stem: round(pickle.loads(p.read_bytes())["seconds"], 1) for p in sorted(CACHE.glob("*.pkl"))}


def walk_forward(name: str) -> dict[str, Any]:
    sha, dataset, n_boot, *costs = WALK_FORWARDS[name]
    return cached(f"walkforward_{name}", lambda: walkforward.run(repo.load(sha), dataset, n_boot, **(costs[0] if costs else {})))


if __name__ == "__main__":
    fetch.fetch()
    for name in WALK_FORWARDS:
        walk_forward(name)
