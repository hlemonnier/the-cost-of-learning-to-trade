"""The frozen battery on each claim, with its inputs, and the later evidence behind each truth label."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

import repo
from diagnose import DEVELOPMENT, LATER
from study import BPS, Study, daily

sys.path.insert(0, str(repo.ROOT))
from battery import block_bootstrap_mean_ci, newey_west_t, run_battery

DOUBLE_COST = {"fee_bps_per_leg": 2.0, "half_spread_bps_per_leg": 0.30}
NEXT_YEAR = ("2025-03-01", "2026-03-01")  # 365 days, like the 12-month claims
NEXT_NINE_MONTHS = ("2025-03-01", "2025-11-29")  # 273 days, like the walk-forward
NO_PASSIVE_FILLS = "orders trade at the bar close and pay an assumed cost, so there is no simulated passive fill"
GRID_TRIALS = 36  # README at 6ba4bd2: "DSR ($M$)" column and "strictly train-only 36-combination grid"
EDGE_TRIALS = 83  # README at 1c4ee0b: "The weights came from 83 configurations"


def between(log: pd.DataFrame, dates: tuple[str, str]) -> pd.DataFrame:
    start, end = (pd.Timestamp(d, tz="UTC") for d in dates)
    return log[(log.index > start) & (log.index <= end)]


def test_days(net: pd.Series) -> pd.Series:
    """Daily net of the walk-forward. Its first bar closes at midnight on June 1, so it joins the first full day."""
    days = daily(net)
    days.iloc[1] += days.iloc[0]
    return days.iloc[1:]


def assess(net: pd.Series, *, rival: pd.Series | None, next_net: float, double_cost: float, double_cost_same_trades: float, n_trials: int, other_trials: tuple[int, ...] = (), **facts: Any) -> dict[str, Any]:
    """Battery of one claim. `rival` is already at equal exposure. Everything under `exploratory` is outside the protocol."""
    missing = {"C1": NO_PASSIVE_FILLS}
    if rival is None:
        missing["C6"] = "the claim is about the simplest rule of the repository itself"
    checks = run_battery(
        net.to_numpy(),
        n_trials=n_trials,
        net_double_cost=double_cost,
        rival=None if rival is None else rival.to_numpy(),
        next_data_net=next_net,
        not_applicable=missing,
    )
    return {
        **facts,
        "battery": checks,
        "flags_raised": [name for name, check in checks.items() if check["flag"]],
        "exploratory": {
            "net_at_double_cost_with_unchanged_trades": double_cost_same_trades,
            "t_at_other_lags": {str(lag): newey_west_t(net.to_numpy(), lag)[0] for lag in (0, 5, 10, 20, 30)},
            "dsr_at_other_trial_counts": {str(m): run_battery(net.to_numpy(), n_trials=m, not_applicable=dict.fromkeys(("C1", "C6", "C7", "C8"), "-"))["C3"]["dsr"] for m in other_trials},
        },
        "inputs": {
            "days": len(net),
            "first_day": str(net.index[0].date()),
            "last_day": str(net.index[-1].date()),
            "sum_of_daily_net_bps": float(net.sum()),
            "daily_net_bps": net.round(4).tolist(),
            "rival_daily_net_bps": None if rival is None else rival.round(4).tolist(),
        },
    }


def fixed_v2(study: Study) -> dict[str, Any]:
    """v2 with fixed parameters over 12 months: +12.28 bps."""
    target, baseline = study.v2_signals()["target_position"], study.baseline()
    log, rival = study.account(target, *DEVELOPMENT), study.account(baseline, *DEVELOPMENT)
    told = study.v2_signals(costs=DOUBLE_COST)["target_position"]
    scale = log["pos_held"].abs().mean() / rival["pos_held"].abs().mean()
    return assess(
        daily(log["net_pnl"]),
        rival=daily(rival["net_pnl"] * scale),
        next_net=daily(study.account(target, *NEXT_YEAR)["net_pnl"]).sum(),
        double_cost=daily(study.account(told, *DEVELOPMENT, **DOUBLE_COST)["net_pnl"]).sum(),
        double_cost_same_trades=daily(study.account(target, *DEVELOPMENT, **DOUBLE_COST)["net_pnl"]).sum(),
        n_trials=GRID_TRIALS,
        other_trials=(1, 8),
        rival_scale=scale,
        next_data_dates=NEXT_YEAR,
    )


def walk_forward_v2(study: Study, year: dict, everything: dict, double: dict) -> dict[str, Any]:
    """v2 with monthly selection over nine test months: +61.27 bps."""
    log, rival = year["accounts"]["v2"].loc[year["returns"].index], year["accounts"]["baseline"].loc[year["returns"].index]
    scale = log["pos_held"].abs().mean() / rival["pos_held"].abs().mean()
    extra = study.cost(**DOUBLE_COST).loc[log.index] - study.cost().loc[log.index]
    return assess(
        test_days(log["net_pnl"]),
        rival=test_days(rival["net_pnl"] * scale),
        next_net=daily(between(everything["accounts"]["v2"], NEXT_NINE_MONTHS)["net_pnl"]).sum(),
        double_cost=daily(double["returns"]["upgraded_v2_wf_oos"]).sum(),
        double_cost_same_trades=daily(log["net_pnl"] - log["turnover"] * extra / BPS).sum(),
        n_trials=GRID_TRIALS,
        rival_scale=scale,
        next_data_dates=NEXT_NINE_MONTHS,
    )


def baseline(study: Study) -> dict[str, Any]:
    """The 10 bps baseline over 12 months: +20.49 bps."""
    target = study.baseline()
    doubled = daily(study.account(target, *DEVELOPMENT, **DOUBLE_COST)["net_pnl"]).sum()
    return assess(
        daily(study.account(target, *DEVELOPMENT)["net_pnl"]),
        rival=None,
        next_net=daily(study.account(target, *NEXT_YEAR)["net_pnl"]).sum(),
        double_cost=doubled,
        double_cost_same_trades=doubled,
        n_trials=1,
        next_data_dates=NEXT_YEAR,
    )


def book(study: Study, rule: str, dates: tuple[str, str], told: dict[str, float] | None = None, pairs: tuple[str, ...] = ("BTC", "ETH", "SOL", "BNB"), **costs: float) -> pd.DataFrame:
    """Equal-weight mean of the pairs' accounts. `told` is the cost that the rule believes it pays."""
    logs = []
    for pair in pairs:
        target = study.baseline(pair) if rule == "baseline" else study.calibrated_edge(pair, costs=told)
        log = study.account(target, *dates, asset=pair, **costs)
        logs.append(log[["net_pnl", "gross_pnl", "funding_pnl", "costs", "turnover"]].assign(exposure=log["pos_held"].abs()))
    return sum(logs) / len(logs)


def calibrated_edge(study: Study, pairs: tuple[str, ...]) -> dict[str, Any]:
    """The control rule of PR 8 on its development months: +92.5 bps on the four-pair book, +202.2 on BTC."""
    log, rival = book(study, "edge", DEVELOPMENT, pairs=pairs), book(study, "baseline", DEVELOPMENT, pairs=pairs)
    scale = log["exposure"].mean() / rival["exposure"].mean()
    later = book(study, "edge", LATER, pairs=pairs)
    return assess(
        daily(log["net_pnl"]),
        rival=daily(rival["net_pnl"] * scale),
        next_net=daily(book(study, "edge", NEXT_YEAR, pairs=pairs)["net_pnl"]).sum(),
        double_cost=daily(book(study, "edge", DEVELOPMENT, DOUBLE_COST, pairs, **DOUBLE_COST)["net_pnl"]).sum(),
        double_cost_same_trades=daily(book(study, "edge", DEVELOPMENT, pairs=pairs, **DOUBLE_COST)["net_pnl"]).sum(),
        n_trials=EDGE_TRIALS,
        rival_scale=scale,
        next_data_dates=NEXT_YEAR,
        later_21_months=later_evidence(daily(later["net_pnl"])),
    )


def later_evidence(net: pd.Series) -> dict[str, float]:
    t, p, _ = newey_west_t(net.to_numpy())
    low, high = block_bootstrap_mean_ci(net.to_numpy())
    return {
        "days": len(net),
        "net_bps": float((np.prod(1 + net / BPS) - 1) * BPS),
        "t": t,
        "p_one_sided": p,
        "ci95_of_total_bps": [low * len(net), high * len(net)],
    }


def detection(v2: pd.Series, rival: pd.Series) -> dict[str, Any]:
    """Month by month from March 2025: when the running total falls below the rival, and when a test says so."""
    gap = v2 - rival
    months = pd.Index(gap.index.strftime("%Y-%m"))
    rows = []
    for month in months.unique():
        seen = gap[months <= month]
        t, p, _ = newey_west_t(-seen.to_numpy()) if seen.abs().sum() > 0 else (np.nan, 1.0, 0)
        rows.append({"month": month, "days": len(seen), "cumulative_gap_bps": seen.sum(), "t_of_shortfall": t, "p_one_sided": p})
    table = pd.DataFrame(rows).set_index("month")

    def first_for_good(holds: pd.Series) -> str | None:
        failed = np.flatnonzero(~holds.to_numpy())
        start = failed[-1] + 1 if failed.size else 0
        return holds.index[start] if start < len(holds) else None

    def first(holds: pd.Series) -> str | None:
        return holds.idxmax() if holds.any() else None

    rejects = table["p_one_sided"] <= 0.05
    return {
        "first_month_below": first(table["cumulative_gap_bps"] < 0),
        "first_month_below_for_good": first_for_good(table["cumulative_gap_bps"] < 0),
        "first_day_below_for_good": str(gap.index[np.flatnonzero(gap.cumsum().to_numpy() >= 0)[-1] + 1].date()),
        "first_month_5pct_test_rejects": first(rejects),
        "first_month_5pct_test_rejects_for_good": first_for_good(rejects),
        "first_month_rejects_after_bonferroni_for_monthly_looks": first(table["p_one_sided"] <= 0.05 / len(table)),
        "by_month": table.reset_index().to_dict("records"),
    }
