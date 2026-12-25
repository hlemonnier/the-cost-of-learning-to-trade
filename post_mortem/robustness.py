"""Second look at the matrix, computed after the first results and a hostile review. All of it is exploratory.

1. The unused data of each claim, tested at 5% and not by sign alone.
2. How often C2 to C5 flag an honest strategy: independent normal days with a constant, positive true mean.
3. What C4 and C5 add to the t statistic, for the claims that they flag.
4. How far the C6 flags depend on the block length, the rival and the engine.
5. How often the best of the eight checks separates the labels this well when the labels are shuffled.

Usage: python robustness.py, about one minute. Reads results/*.json and the committed files, writes results/robustness.json.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import battery

ROOT = Path(__file__).resolve().parent
QUEUE_REPO = ROOT.parent
CHECKS = [f"C{i}" for i in range(1, 9)]
ONE_SIDED_5 = 1.645
FloatArray = NDArray[np.float64]


def load(name: str) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((ROOT / "results" / f"{name}.json").read_text())
    return result


def queue_days(file: str, strategy: str, column: str = "net_pnl_bps_day") -> FloatArray:
    """Mean of the three symbols on each day, front of the queue, from a file committed with the corrected engine."""
    text = subprocess.run(
        ["git", "-C", str(QUEUE_REPO), "show", f"c413237:results/market/{file}"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    days: dict[str, list[float]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(text)):
        if row["strategy"].startswith(strategy) and row.get("fill_model", "optimistic") == "optimistic":
            days[row["date"]].append(float(row[column]))
    return np.array([np.mean(days[day]) for day in sorted(days)])


def corrected_rival_check(strategy: str) -> dict[str, Any]:
    """C6 on the corrected engine, where the strategy loses: the static rule still loses more."""
    file = "multi_regime_daily_optimistic.csv"
    mine, rival = queue_days(file, strategy), queue_days(file, "B0")
    held = [queue_days(file, name, "mean_abs_inventory_clips").mean() for name in (strategy, "B0")]
    difference = mine - rival * held[0] / held[1]
    low, high = battery.block_bootstrap_mean_ci(difference)
    return {
        "strategy_bps_day": float(mine.mean()),
        "rival_bps_day": float(rival.mean()),
        "difference_at_equal_exposure": float(difference.mean()),
        "ci95": [low, high],
    }


def new_data_t(queue: Any, cross: Any, premia: Any, study_f: Any, study_g: Any) -> dict[str, dict[str, Any]]:
    engine, accounts = queue["q5_published_engine_on_new_data"], cross["battery"]
    years = premia["policies_by_period"]["premia_v2_full 1x"]
    earlier = premia["unused_data"]
    values = {
        "M4 at the front of the queue": (engine["M4"]["published_engine"]["t"], "32 later days, published engine"),
        "M3 at the front of the queue": (engine["M3"]["published_engine"]["t"], "32 later days, published engine"),
        "Study F, six days": (study_f["replication"]["daily_t"], "292 other days"),
        "v2, 12 months": (accounts["v2_fixed_12_months"]["later_21_months"]["t"], "21 later months"),
        "v2, walk-forward": (
            accounts["v2_walk_forward_9_months"]["later_21_months"]["published_code"]["v2"]["t"],
            "21 later months",
        ),
        "Simpler cross-quote rule, BTC": (accounts["calibrated_edge_btc_12_months"]["later_21_months"]["t"], "21 later months"),
        "49 industries, 51 years": (years["2016-2025"]["newey_west_t"], "the locked years 2016 to 2025"),
        "US stocks, four years": (earlier["us_2005_2008"]["premia_v2_full 1x"]["newey_west_t"], "2005 to 2008"),
        "M5 at the front of the queue": (battery.newey_west_t(queue_days("holdout_daily.csv", "M5"))[0], "32 later days"),
        "SOL rebound": (study_g["later"]["daily_t"], "April 2024 to December 2026"),
        "Simpler cross-quote rule, four coins": (accounts["calibrated_edge_book_12_months"]["later_21_months"]["t"], "21 later months"),
        "Fixed threshold, BTC": (accounts["baseline_12_months"]["later_21_months"]["t"], "21 later months"),
    }
    return {claim: {"t": t, "confirms": t > ONE_SIDED_5, "data": data} for claim, (t, data) in values.items()}


def series_flags(x: FloatArray, trials: int) -> list[bool]:
    return [
        not battery.newey_west_t(x)[1] <= 0.05,
        battery.deflated_sharpe(x, trials) < 0.95,
        battery.best_block_share(x) > 0.5,
        not battery.decay_ratio(x) >= 0.5,
    ]


def honest_strategies(rng: np.random.Generator) -> list[dict[str, float]]:
    rows = []
    for annual, years in ((1.0, 5), (1.5, 3), (2.0, 3), (2.0, 5)):
        draws = rng.normal(annual / math.sqrt(252), 1, (2_000, 252 * years))
        raised = np.array([series_flags(x, 20) for x in draws])
        rows.append(
            {"annual_sharpe": annual, "years": years, "any_of_C2_to_C5": float(raised.any(axis=1).mean())}
            | {check: float(raised[:, i].mean()) for i, check in enumerate(CHECKS[1:5])}
        )
    return rows


def expected_from_the_total(days: int, t: float, rng: np.random.Generator, draws: int = 1_000) -> dict[str, float]:
    """Share of steady strategies with the same length and the same t that C4 and C5 flag anyway."""
    z = rng.normal(0, 1, (draws, days))
    z = (z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, ddof=1, keepdims=True) + t / math.sqrt(days)
    return {
        "C4": float(np.mean([battery.best_block_share(x) > 0.5 for x in z])),
        "C5": float(np.mean([not battery.decay_ratio(x) >= 0.5 for x in z])),
    }


def shuffled_labels(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Among all ways to call this many claims failed, how often the best check separates as well as C6 does."""
    table = np.array([[np.nan if row[c] is None else float(row[c]) for c in CHECKS] for row in rows])
    failed = np.array([row["label"] == "failed" for row in rows])

    def gaps(mask: NDArray[np.bool_]) -> FloatArray:
        both = [(table[mask, i], table[~mask, i]) for i in range(len(CHECKS))]
        return np.array(
            [np.nanmean(a) - np.nanmean(b) if (~np.isnan(a)).any() and (~np.isnan(b)).any() else np.nan for a, b in both]
        )

    observed = gaps(failed)[CHECKS.index("C6")]
    best = []
    for chosen in itertools.combinations(range(len(rows)), int(failed.sum())):
        mask = np.zeros(len(rows), dtype=bool)
        mask[list(chosen)] = True
        best.append(np.nanmax(gaps(mask)))
    return {"C6_gap": float(observed), "share_as_large": float(np.mean(np.array(best) >= observed - 1e-9))}


def main() -> None:
    queue, cross, premia, study_f, study_g = map(
        load, ("queue_fill", "cross_quote", "premia_kf49", "study_f", "study_g")
    )
    rng = np.random.default_rng(0)
    walk = cross["battery"]["v2_walk_forward_9_months"]["inputs"]
    difference = np.array(walk["daily_net_bps"]) - np.array(walk["rival_daily_net_bps"])
    industries = premia["battery"]["kf49_full_sample"]["checks"]["C2"]
    rebound = study_g["battery"]["C2"]
    clear = [row for row in load("matrix")["claims"] if row["label"] != "unclear"]
    report = {
        "new_data": new_data_t(queue, cross, premia, study_f, study_g),
        "industries_1927_1974_t": premia["unused_data"]["kf49_1927_1974"]["premia_v2_full 1x"]["newey_west_t"],
        "honest_strategies": honest_strategies(rng),
        "expected_flags_of_a_steady_strategy": {
            "industries": expected_from_the_total(industries["days"], industries["t"], rng, 400),
            "v2_12_months": expected_from_the_total(365, cross["battery"]["v2_fixed_12_months"]["battery"]["C2"]["t"], rng),
            "sol_rebound": expected_from_the_total(rebound["days"], rebound["t"], rng),
        },
        "walk_forward_C6_lower_bound_by_block": {
            str(block): battery.block_bootstrap_mean_ci(difference, block=block)[0] for block in (5, 6, 7, 8, 10, 20)
        },
        "C6_on_the_corrected_engine": {name: corrected_rival_check(name) for name in ("M4", "M3")},
        "shuffled_labels": shuffled_labels(clear),
    }
    (ROOT / "results/robustness.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
