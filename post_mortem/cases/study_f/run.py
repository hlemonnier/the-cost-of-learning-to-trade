"""Rebuild results/study_f.json: how often Study F's published test passes on days where the strategy loses.

Inputs: the 104 window files of `scripts/replicate_study_f.py` (microstructure-alpha-lab, commit 38d4672) in
data/study_f_windows, and that repository's committed results. Run from the workspace root: python cases/study_f/run.py
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parents[1] / "microstructure-alpha-lab"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from census import census  # noqa: E402

import battery  # noqa: E402

PRIMARY = ("timed_hybrid", "taker_1.0_maker_+0.0")
FIRST_VERSION, CURRENT = "251bf58", "38d4672"
PUBLISHED = ("2023-08-03", "2024-03-21")  # First day of the two published windows.
LAGS = 4  # Newey-West lag of the published test, from its 145 hours.
FloatArray = NDArray[np.float64]


def committed(commit: str, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True, text=True, check=True
    ).stdout


def load_windows() -> dict[str, dict[str, Any]]:
    files = sorted((ROOT / "data/study_f_windows").glob("*.json"))
    return {path.stem: json.loads(path.read_text()) for path in files}


def hourly_matrix(windows: dict[str, Any], cells: list[tuple[str, str]]) -> dict[str, FloatArray]:
    """Window -> (cells, hours) of net hourly PnL."""
    return {
        name: np.array([window["holdout_modes"][mode][fee]["hourly_pnl_bps"] for mode, fee in cells])
        for name, window in windows.items()
    }


def one_sided_p(hourly: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The published test, for every row at once: Newey-West t with automatic lag, Student with n - 1 degrees."""
    n = hourly.shape[1]
    lag = math.floor(4 * (n / 100) ** (2 / 9))
    mean = hourly.mean(axis=1)
    e = hourly - mean[:, None]
    variance = (e * e).mean(axis=1)
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * (e[:, k:] * e[:, :-k]).sum(axis=1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(variance > 0, mean / np.sqrt(np.maximum(variance, 0) / n), 0.0)
    return t, stats.t.sf(t, n - 1)


def bh_rejections(p: FloatArray, q: float = 0.05) -> int:
    ranked = np.sort(p)
    below = np.flatnonzero(ranked <= q * np.arange(1, p.size + 1) / p.size)
    return int(below[-1] + 1) if below.size else 0


def evaluate(groups: list[tuple[str, ...]], hourly: dict[str, FloatArray], primary: int) -> dict[str, FloatArray]:
    """Net PnL, t, p and number of cells that pass, for each group of windows tested as one holdout."""
    rows = []
    for group in groups:
        joined = np.concatenate([hourly[name] for name in group], axis=1)
        t, p = one_sided_p(joined)
        rows.append((joined[primary].sum(), t[primary], p[primary], bh_rejections(p)))
    net, t, p, cells = np.array(rows).T
    return {"net": net, "t": t, "p": p, "cells": cells}


def pass_rates(result: dict[str, FloatArray], published_net: float, published_t: float) -> dict[str, Any]:
    passed = result["p"] < 0.05
    return {
        "groups": int(passed.size),
        "primary_passes": float(passed.mean()),
        "at_least_one_cell_passes": float((result["cells"] >= 1).mean()),
        "at_least_13_cells_pass": float((result["cells"] >= 13).mean()),
        "net_at_least_published": float((result["net"] >= published_net).mean()),
        "t_at_least_published": float((result["t"] >= published_t).mean()),
        "net_positive": float((result["net"] > 0).mean()),
        "mean_net": float(result["net"].mean()),
        "mean_net_when_passed": float(result["net"][passed].mean()) if passed.any() else None,
        "worst_net": float(result["net"].min()),
    }


def pair_rate_interval(names: list[str], pairs: list[tuple[str, ...]], passed: NDArray[np.bool_]) -> list[float]:
    """95% interval of the share of pairs that pass, from windows resampled in runs of 5: pairs share windows."""
    count, run = len(names), 5
    place = {name: i for i, name in enumerate(names)}
    table = np.zeros((count, count))
    for (a, b), ok in zip(pairs, passed, strict=True):
        table[place[a], place[b]] = table[place[b], place[a]] = ok
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(4_000):
        starts = rng.integers(0, count, math.ceil(count / run))
        drawn = ((starts[:, None] + np.arange(run)) % count).ravel()[:count]
        weight = np.bincount(drawn, minlength=count).astype(float)
        rates.append(weight @ table @ weight / (count**2 - weight @ weight))
    return [float(q) for q in np.quantile(rates, [0.025, 0.975])]


def main() -> None:
    windows = load_windows()
    cells = [(m, f) for m, fees in windows[PUBLISHED[0]]["holdout_modes"].items() for f in fees]
    primary = cells.index(PRIMARY)
    hourly = hourly_matrix(windows, cells)

    # The published result, from the window files, against the committed one.
    published = evaluate([PUBLISHED], hourly, primary)
    summary = json.loads(committed(CURRENT, "docs/study_summary.json"))["study_f_dislocation_alpha"]
    pooled = summary["pooled_holdout"][PRIMARY[0]][PRIMARY[1]]
    first = json.loads(committed(FIRST_VERSION, "docs/study_summary.json"))["study_f_dislocation_alpha"]
    first_pooled = first["pooled_holdout"][PRIMARY[0]][PRIMARY[1]]
    net, t = float(published["net"][0]), float(published["t"][0])

    # Windows whose holdout is outside the 20 published study days.
    study_days = {day for name in PUBLISHED for key in ("dev_dates", "holdout_dates") for day in windows[name][key]}
    unused = [name for name, w in windows.items() if not study_days & set(w["holdout_dates"])]
    partly_used = [n for n, w in windows.items() if n not in unused and n not in PUBLISHED]

    # Daily series
    daily = {
        day: value
        for w in windows.values()
        for day, value in w["holdout_modes"][PRIMARY[0]][PRIMARY[1]]["daily_pnl_bps"].items()
        if day in w["holdout_dates"]
    }
    for w in windows.values():
        for day in w["holdout_dates"]:
            daily.setdefault(day, 0.0)

    start = time.process_time()
    pairs = list(itertools.combinations(unused, 2))
    result = evaluate(pairs, hourly, primary)
    pair_seconds = time.process_time() - start

    # The published design joins one window of 2023 and one of 2024.
    one_per_year = [pair for pair in pairs if pair[0][:4] != pair[1][:4]]
    by_year = pass_rates(evaluate(one_per_year, hourly, primary), net, t)

    # How quiet the published days were, against every pair of unused windows.
    def trades(name: str) -> int:
        symbols = windows[name]["holdout_modes"][PRIMARY[0]][PRIMARY[1]]["per_symbol"].values()
        return int(sum(s["n_trades"] for s in symbols))

    def daily_sd(names: tuple[str, ...]) -> float:
        return float(np.std([daily[d] for n in names for d in windows[n]["holdout_dates"]], ddof=1))

    trades_by_pair = np.array([sum(map(trades, pair)) for pair in pairs])
    sd_by_pair = np.array([daily_sd(pair) for pair in pairs])
    quiet = {
        "published_trades": sum(map(trades, PUBLISHED)),
        "median_trades_of_a_pair": float(np.median(trades_by_pair)),
        "pairs_with_fewer_trades": float((trades_by_pair <= sum(map(trades, PUBLISHED))).mean()),
        "published_daily_sd": daily_sd(PUBLISHED),
        "median_daily_sd_of_a_pair": float(np.median(sd_by_pair)),
        "pairs_with_lower_daily_sd": float((sd_by_pair <= daily_sd(PUBLISHED)).mean()),
    }

    by_length = {}
    rng = np.random.default_rng(0)
    for count in (1, 2, 4, 8, 16, 32, 64):
        groups = (
            [(name,) for name in unused]
            if count == 1
            else pairs
            if count == 2
            else [tuple(rng.choice(unused, count, replace=False)) for _ in range(4_000)]
        )
        rates = pass_rates(evaluate(groups, hourly, primary), net, t)
        by_length[str(3 * count)] = rates

    # The committed daily series
    committed_replication = json.loads(committed(CURRENT, "docs/study_f_replication.json"))
    committed_daily = committed_replication["primary_net_bps_by_day"]
    if any(abs(daily[day] - value) > 1e-9 for day, value in committed_daily.items()):
        raise ValueError("the window files do not give the committed daily series")
    replication = np.array([committed_daily[day] for day in sorted(committed_daily)])
    published_days = sorted(d for name in PUBLISHED for d in windows[name]["holdout_dates"])
    six = np.array([daily[d] for d in published_days])

    worst = int(np.argmin(replication))
    without = np.delete(replication, worst)
    order = np.sort(replication)

    # Every combination with its average removed: what the test does when each true mean is exactly zero.
    averages = np.concatenate([hourly[n] for n in unused], axis=1).mean(axis=1, keepdims=True)
    centred = {n: hourly[n] - averages for n in unused}
    null = evaluate(pairs, centred, primary)
    rng = np.random.default_rng(1)
    null_by_length = {
        str(3 * count): float(
            (evaluate([tuple(rng.choice(unused, count)) for _ in range(4_000)], centred, primary)["p"] < 0.05).mean()
        )
        for count in (1, 2, 4, 8, 16, 32, 64, 128)
    }
    replication_t = battery.newey_west_t(replication)[0]

    # Battery
    published_windows = [windows[name] for name in PUBLISHED]
    exposure = {}
    for mode in ("timed_hybrid", "hysteresis_taker"):
        held = sum(
            s["n_trades"] * s["mean_hold_s"]
            for w in published_windows
            for s in w["holdout_modes"][mode][PRIMARY[1]]["per_symbol"].values()
        )
        exposure[mode] = held / (3 * 6 * 86_400)
    rival_days = {}
    for w in published_windows:
        rival_days.update(w["holdout_modes"]["hysteresis_taker"][PRIMARY[1]]["daily_pnl_bps"])
    scale = exposure["timed_hybrid"] / exposure["hysteresis_taker"]
    rival = np.array([rival_days.get(d, 0.0) for d in published_days]) * scale
    double_fee = sum(
        w["holdout_modes"]["timed_hybrid"]["taker_2.0_maker_+0.0"]["portfolio_net_bps"] for w in published_windows
    )
    # Nearest unused days next to each published holdout: 13-15 August 2023 and 18-20 March 2024.
    nearest = ["2023-08-13", "2023-08-14", "2023-08-15", "2024-03-18", "2024-03-19", "2024-03-20"]
    rerun = json.loads((ROOT / "work/f_replay/published.json").read_text())
    exits = [e for part in rerun.values() for e in part["passive_exits"]]
    ratios = [e["filled_usd"] / e["volume_usd"] if e["volume_usd"] > 0 else math.inf for e in exits]
    rerun_net = sum(
        part["window"]["holdout_modes"][PRIMARY[0]][PRIMARY[1]]["portfolio_net_bps"] for part in rerun.values()
    )
    checks = battery.run_battery(
        six,
        n_trials=summary["n_trials_dsr"],
        net_double_cost=double_fee,
        rival=rival,
        next_data_net=float(sum(daily[d] for d in nearest)),
        max_fill_over_volume=max(ratios),
    )

    report = {
        "claim": {
            "commit": FIRST_VERSION,
            "net_bps": first_pooled["portfolio_net_bps"],
            "hac_t": first_pooled["hourly_hac"]["t_stat"],
            "cells_passed": first["bh_fdr_pooled"]["n_rejected"],
            "deflated_sharpe_printed": first_pooled["deflated_sharpe"],
            "n_trials": first["n_trials_dsr"],
        },
        "published_now": {
            "commit": CURRENT,
            "net_bps": pooled["portfolio_net_bps"],
            "hac_t": pooled["hourly_hac"]["t_stat"],
            "hac_p": pooled["hourly_hac"]["p_one_sided"],
            "cells_passed": summary["bh_fdr_pooled"]["n_rejected"],
            "deflated_sharpe_printed": pooled["deflated_sharpe"],
            "from_window_files": {"net_bps": net, "hac_t": t, "cells_passed": int(published["cells"][0])},
            "from_raw_archives": {"net_bps": rerun_net},
            "daily": dict(zip(published_days, six.tolist(), strict=True)),
        },
        "replication": {
            "days": int(replication.size),
            "net_bps": float(replication.sum()),
            "daily_mean": float(replication.mean()),
            "daily_sd": float(replication.std(ddof=1)),
            "daily_t": replication_t,
            "hourly_t": committed_replication["replication"][":".join(PRIMARY)]["hac_t"],
            "daily_skew": float(stats.skew(replication)),
            "daily_excess_kurtosis": float(stats.kurtosis(replication)),
            "worst_day": sorted(committed_daily)[worst],
            "worst_day_net": float(replication[worst]),
            "net_without_worst_day": float(without.sum()),
            "worst_5_days_net": float(order[:5].sum()),
            "best_5_days_net": float(order[-5:].sum()),
            "share_of_positive_days": float((replication > 0).mean()),
            "chance_that_6_days_miss_the_worst_5": float(
                math.comb(replication.size - 5, 6) / math.comb(replication.size, 6)
            ),
        },
        "windows": {"total": len(windows), "unused": len(unused), "partly_used_and_left_out": partly_used},
        "pairs": pass_rates(result, net, t) | {"cpu_seconds": pair_seconds},
        "pairs_one_per_year": by_year,
        "pass_rate_ci95": pair_rate_interval(unused, pairs, result["p"] < 0.05),
        "pairs_with_zero_true_mean": {
            "primary_passes": float((null["p"] < 0.05).mean()),
            "ci95": pair_rate_interval(unused, pairs, null["p"] < 0.05),
            "at_least_one_cell_passes": float((null["cells"] >= 1).mean()),
            "at_least_12_cells_pass": float((null["cells"] >= first["bh_fdr_pooled"]["n_rejected"]).mean()),
            "by_days_windows_drawn_with_replacement": null_by_length,
        },
        "by_holdout_days": by_length,
        "quietness_of_the_published_days": quiet,
        "six_day_power": {
            # Days that the same test needs to find the published daily mean, given the spread of the unused days.
            "days_needed_for_published_mean": float(
                ((stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) * replication.std(ddof=1) / six.mean()) ** 2
            ),
            "published_daily_mean": float(six.mean()),
            # Annual Sharpe ratio that a 5% one-sided test finds four times out of five.
            "detectable_sharpe_6_days": float((stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) * math.sqrt(365 / 6)),
            "detectable_sharpe_292_days": float((stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) * math.sqrt(365 / 292)),
            "published_sharpe": pooled["annualized_sharpe"],
        },
        "battery_inputs": {
            "exposure": exposure,
            "rival": "hysteresis_taker, the first stage of the study's own ablation",
            "rival_scale": scale,
            "nearest_unused_days": nearest,
            "passive_exits": len(exits),
            "passive_exits_above_volume": int(sum(r > 1 + 1e-9 for r in ratios)),
            "passive_exits_without_volume": int(sum(math.isinf(r) for r in ratios)),
        },
        "battery": checks,
        "census": census(),
    }
    (ROOT / "results/study_f.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "by_holdout_days"}, indent=1))
    for days, rates in by_length.items():
        print(days, {k: round(v, 4) if isinstance(v, float) else v for k, v in rates.items()})


if __name__ == "__main__":
    main()
