"""Rebuild results/premia_kf49.json from public data and the commits of premia-lab.

    python run.py          needs the ledgers of simulate.py and seeds.py; with --simulate it makes them first
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

import seeds
import simulate
from census import census
from inference import mean_break, monthly
from jones import french_one_side, one_way_cost
from simulate import LEDGERS, PANELS, PREMIA_LAB, ROOT, costs_of, data_loader, jones_multiple

sys.path.insert(0, str(ROOT))
from battery import best_block_share, block_bootstrap_mean_ci, decay_ratio, newey_west_t, run_battery  # noqa: E402
from premia_lab.metrics import (  # noqa: E402
    annualized_sharpe, deflated_sharpe_ratio, factor_regression_hac, lo_sharpe_stats, max_drawdown_stats,
    paired_sharpe_bootstrap,
)

Floats = NDArray[np.float64]
Json = dict[str, Any]
CLAIM, CORRECTION, FIRST_PUBLISHED = "aa2c2b0", "c70945b", "15e321a"
TRIALS = 14
YEAR = 252
PERIODS = {
    "1975-1995": (1975, 1995), "1996-2025": (1996, 2025), "1975-1985": (1975, 1985), "1986-1995": (1986, 1995),
    "1996-2005": (1996, 2005), "2006-2015": (2006, 2015), "2016-2025": (2016, 2025), "1975-2015": (1975, 2015),
    "1975-2025": (1975, 2025),
}


class Ledger:
    """One saved replay, with its series cut by calendar years."""

    def __init__(self, panel: str, policy: str, variant: str = "1x") -> None:
        with np.load(LEDGERS / f"{panel}__{policy}__{variant}.npz") as file:
            self.series = {k: file[k] for k in file.files}
        self.years = self.series["dates"].astype("U4").astype(int)

    def cut(self, name: str, first: int = 0, last: int = 9999) -> Floats:
        return self.series[name][(self.years >= first) & (self.years <= last)]


def published(commit: str, name: str = "benchmark_summary") -> Json:
    text = subprocess.run(["git", "-C", str(PREMIA_LAB), "show", f"{commit}:results/{name}.json"],
                          capture_output=True, text=True, check=True).stdout
    return json.loads(text)


def describe(ledger: Ledger, first: int, last: int) -> Json:
    net, gross, held = (ledger.cut(k, first, last) for k in ("net", "gross", "exposure"))
    if held.mean() < 1e-9:
        return {"days": net.size, "never_trades": True, "largest_gross_exposure": held.max()}
    lo, (t, _, _) = lo_sharpe_stats(net), newey_west_t(net)
    return {
        "days": net.size, "net_sharpe": lo["sharpe"], "net_sharpe_se_lo": lo["se"], "lo_t": lo["t_stat"],
        "newey_west_t": t, "gross_sharpe": annualized_sharpe(gross), "net_bps_per_year": net.mean() * YEAR * 1e4,
        "gross_bps_per_year": gross.mean() * YEAR * 1e4,
        "cost_bps_per_year": ledger.cut("cost", first, last).mean() * YEAR * 1e4, "mean_gross_exposure": held.mean(),
        "breakeven_cost_multiple_fixed_path": gross.mean() / ledger.cut("cost", first, last).mean(),
        "max_drawdown_pct": 100 * max_drawdown_stats(net)["max_drawdown"],
    }


def by_period(ledger: Ledger) -> Json:
    return {name: describe(ledger, *span) for name, span in PERIODS.items()}


def reproduction(v2: Ledger, factors: dict[str, Floats]) -> Json:
    runs = published(CLAIM)["results"]["kf49"]["runs"]["1x"]["premia_v2_full"]
    first = published(FIRST_PUBLISHED)["results"]["kf49"]["runs"]["1x"]["premia_v2_full"]
    net = v2.cut("net")
    alpha = factor_regression_hac(net, factors)
    growth = np.log1p(net)
    mine = {
        "net_sharpe": annualized_sharpe(net), "oos_net_sharpe": annualized_sharpe(v2.cut("net", 2016)),
        "lo_t_stat": lo_sharpe_stats(net)["t_stat"], "dsr": deflated_sharpe_ratio(net, TRIALS)["dsr"],
        "ff_alpha_ann_pct": alpha["alpha_ann_pct"], "ff_alpha_t_nw": alpha["alpha_t_nw"],
    }
    return {
        "rerun_of_claim_commit": mine,
        "published_at_claim_commit": {**{k: runs["all"][k] for k in mine if k in runs["all"]},
                                      "oos_net_sharpe": runs["oos"]["net_sharpe"]},
        "published_first_2026_12_08": {"net_sharpe": first["all"]["net_sharpe"], "lo_t_stat": first["all"]["lo_t_stat"],
                                       "oos_net_sharpe": first["oos"]["net_sharpe"],
                                       "dev_val_net_sharpe": first["dev_val"]["net_sharpe"]},
        "share_of_log_growth": {p: growth[(v2.years >= a) & (v2.years <= b)].sum() / growth.sum()
                                for p, (a, b) in PERIODS.items()},
        "sharpe_by_sampling": {f"every_{k}_days": annualized_sharpe(
            net[: net.size // k * k].reshape(-1, k).sum(axis=1), YEAR / k) for k in (1, 5, 21, 42, 63, 252)},
        "sharpe_by_sampling_1975_1995": {f"every_{k}_days": annualized_sharpe(
            x[: x.size // k * k].reshape(-1, k).sum(axis=1), YEAR / k)
            for x in [v2.cut("net", 1975, 1995)] for k in (1, 5, 21, 42, 63, 252)},
        "autocorrelation_of_daily_net": {p: float(np.corrcoef(x[1:], x[:-1])[0, 1])
                                         for p, s in PERIODS.items() for x in [v2.cut("net", *s)]},
        "lo_t_by_lag": {str(lag): lo_sharpe_stats(net, max_lag=lag)["t_stat"] for lag in (0, 11, 21, 63, 126, 252)},
    }


def when_did_it_stop(v2: Ledger) -> Json:
    dates, net, gross, held = (v2.series[k] for k in ("dates", "net", "gross", "exposure"))
    active = held > 0  # the first scored day earns nothing, its book was opened from cash
    per_unit = gross[active] / held[active]
    rolling = {}
    for end in range(1979, 2026):
        x, g = v2.cut("net", end - 4, end), v2.cut("gross", end - 4, end)
        rolling[str(end)] = {"net": annualized_sharpe(x), "gross": annualized_sharpe(g),
                             "se_lo": lo_sharpe_stats(x)["se"], "exposure": v2.cut("exposure", end - 4, end).mean()}
    breaks: Json = {}
    for name, (months, y) in {
        "net": monthly(dates, net), "gross": monthly(dates, gross),
        "gross_per_unit_of_exposure": monthly(dates[active], per_unit, "mean"),
        "log_exposure": monthly(dates[active], np.log(held[active]), "mean"),
    }.items():
        breaks[name] = mean_break(y, months)
    months, y = monthly(dates, net)
    at = int(np.searchsorted(months, breaks["net"]["first_month_of_new_regime"]))
    breaks["net_before_the_break"], breaks["net_after_the_break"] = (mean_break(y[:at], months[:at]),
                                                                     mean_break(y[at:], months[at:]))
    early, late = v2.years <= 1995, v2.years >= 1996
    unit = np.divide(gross, held, out=np.zeros_like(gross), where=active)
    e0, e1, u0, u1 = held[early].mean(), held[late].mean(), unit[early].mean(), unit[late].mean()
    g0, g1 = gross[early].mean(), gross[late].mean()
    return {
        "test": "sup-F for one shift in the mean of monthly sums (Andrews 1993), 15% trimming; p-value from a block "
                "wild bootstrap; 95% interval of the date from a residual block bootstrap within regimes",
        "rolling_five_years": rolling, "breaks": breaks,
        "five_year_windows_with_net_sharpe_above_1": [e for e, r in rolling.items() if r["net"] > 1],
        "sharpe_at_constant_exposure": {p: annualized_sharpe(unit[(v2.years >= a) & (v2.years <= b)])
                                        for p, (a, b) in PERIODS.items()},
        "fall_of_gross_return_bps_per_year": {
            "from": g0 * YEAR * 1e4, "to": g1 * YEAR * 1e4,
            "lower_return_per_unit": (u0 - u1) * (e0 + e1) / 2 * YEAR * 1e4,
            "lower_exposure": (e0 - e1) * (u0 + u1) / 2 * YEAR * 1e4,
            "timing_covariance": ((g0 - e0 * u0) - (g1 - e1 * u1)) * YEAR * 1e4,
            "exposure": [e0, e1], "return_per_unit_bps_per_day": [u0 * 1e4, u1 * 1e4],
        },
    }


def tradable(panel: Any) -> Json:
    base, late, features, week = (Ledger("kf49", "premia_v2_full", v) for v in (
        "1x", "late_1x", "features_1x", "late5_1x"))
    costs = costs_of(panel)
    window = (1975, 1995)
    gross, cost = base.cut("gross", *window), base.cut("cost", *window)

    # Fixed path: the published trades of 1975-1995, charged the cost of their year.
    days = np.isin(panel.dates, base.cut("dates", *window))
    in_years = panel.dates[days].astype("U4").astype(int)
    jones, totals = (jones_multiple(panel, costs, totals_only=t)[days] for t in (False, True))
    medians = one_way_cost(in_years) / jones
    fixed_path = {}
    for name, multiple in {"jones": jones, "jonestotals": totals, "joneshalf": jones / 2,
                           "french_one_side": french_one_side(in_years) / medians}.items():
        net = gross - cost * multiple
        fixed_path[name] = {"mean_multiple": multiple.mean(), "net_sharpe": annualized_sharpe(net),
                            "traded_value_weighted_multiple": (cost * multiple).sum() / cost.sum(),
                            "net_bps_per_year": net.mean() * YEAR * 1e4}
    aware = {name: describe(Ledger("kf49_early", "premia_v2_full", f"{name}_1x"), *window)
             for name in ("jones", "joneshalf", "late_jones")}
    grid = {m: describe(Ledger("kf49" if m < 3 else "kf49_early", "premia_v2_full", f"{m}x"), *window)
            for m in (1, 2, 3, 4, 6)}

    years = np.arange(1975, 2001)
    delay = {}
    for period, span in PERIODS.items():
        net, gross_ = ([x.cut(k, *span) for x in (base, late, week, features)] for k in ("net", "gross"))
        test = paired_sharpe_bootstrap(net[1], net[0])
        delay[period] = {
            "net_sharpe": [annualized_sharpe(x) for x in net], "gross_sharpe": [annualized_sharpe(x) for x in gross_],
            "net_bps_per_year": [x.mean() * YEAR * 1e4 for x in net],
            "gross_bps_per_year": [x.mean() * YEAR * 1e4 for x in gross_],
            "share_of_net_return_that_survives": [x.mean() / net[0].mean() for x in net],
            "share_of_gross_return_that_survives": [x.mean() / gross_[0].mean() for x in gross_],
            "one_day_net_sharpe_change_and_ci95": [test[k] for k in ("diff", "ci_low", "ci_high")],
            "one_day_gross_change_bps_per_year_ci95": [
                x * YEAR * 1e4 for x in block_bootstrap_mean_ci(gross_[1] - gross_[0], block=21)],
        }
    rank = {p: [annualized_sharpe(Ledger("kf49", "rank_ls", v).cut("gross", *s)) for v in ("1x", "late_1x")]
            for p, s in PERIODS.items()}
    return {
        "jones_2002_one_way_cost_bps": {str(y): [a * 1e4, b * 1e4] for y, a, b in zip(
            years.tolist(), one_way_cost(years), one_way_cost(years, totals_only=True), strict=True)},
        "repository_cost_bps_median": {y: float(np.median(costs[panel.dates.astype("U4") == y]) * 1e4)
                                       for y in ("1975", "1985", "1995", "2005", "2015", "2025")},
        "repository_cost_bps_median_1975_1995": float(np.median(costs[days]) * 1e4),
        "repository_cost_bps_median_2016_2025": float(np.median(costs[panel.dates >= "2016"]) * 1e4),
        "costs_of_the_time_1975_1995": {"published_trades": fixed_path, "policy_sees_the_costs": aware},
        "breakeven_multiple_1975_1995_fixed_path": gross.mean() / cost.mean(),
        "breakeven_one_way_bps_1975_1995_fixed_path": gross.sum() / base.cut("turnover", *window).sum() * 1e4,
        "policy_sees_flat_multiple_1975_1995": {str(m): g for m, g in grid.items()},
        "delay_order": ["published", "all inputs one day late", "all inputs five days late",
                        "characteristics one day late, premia refitted"],
        "delay": delay,
        "one_day_delay_rank_ls_gross_sharpe": rank,
        "first_order_autocorrelation": autocorrelation(panel),
    }


def autocorrelation(panel: Any) -> Json:
    """Lag-one autocorrelation of the 49 daily industry returns, raw and net of the equal-weighted market."""
    years = panel.dates.astype("U4").astype(int)
    out = {}
    for first, last in ((1975, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2025)):
        r = panel.returns[(years >= first) & (years <= last)]
        row = {}
        for name, x in (("raw", r), ("net_of_market", r - r.mean(axis=1, keepdims=True))):
            z = (x - x.mean(axis=0)) / x.std(axis=0)
            rho = (z[1:] * z[:-1]).mean(axis=0)
            row[name] = {"mean": rho.mean(), "min": rho.min(), "max": rho.max(),
                         "industries_above_two_standard_errors": int((rho > 2 / math.sqrt(len(x))).sum())}
        out[f"{first}-{last}"] = row
    return out


def aggregation(v2: Ledger, factors: dict[str, Floats]) -> Json:
    rows = {}
    for start in range(1975, 2016):
        keep = v2.years >= start
        x = v2.series["net"][keep]
        lo, alpha = lo_sharpe_stats(x), factor_regression_hac(x, {k: f[keep] for k, f in factors.items()})
        rows[str(start)] = {"net_sharpe": lo["sharpe"], "lo_t": lo["t_stat"], "newey_west_t": newey_west_t(x)[0],
                            "dsr": deflated_sharpe_ratio(x, TRIALS)["dsr"], "alpha_t": alpha["alpha_t_nw"],
                            "alpha_pct": alpha["alpha_ann_pct"]}
    first = {f"{key}_below_{level}": next((y for y, r in rows.items() if r[key] < level), None)
             for key in ("lo_t", "newey_west_t", "alpha_t") for level in (1.96, 1.645)}
    first["dsr_below_0.95"] = next((y for y, r in rows.items() if r["dsr"] < 0.95), None)
    return {"sample_from_year_to_2025": rows, "first_start_year": first}


def rival(policy: Ledger, other: Ledger, first: int, last: int, column: str = "net") -> tuple[Floats, float]:
    scale = policy.cut("exposure", first, last).mean() / other.cut("exposure", first, last).mean()
    return other.cut(column, first, last) * scale, scale


def difference(x: Floats, y: Floats) -> Json:
    low, high = block_bootstrap_mean_ci(x - y)
    return {"mean_bps_per_year": (x - y).mean() * YEAR * 1e4, "ci95_bps_per_year": [low * YEAR * 1e4, high * YEAR * 1e4],
            "flag": low <= 0}


def one_battery(panel: str, first: int, last: int, next_data_net: float, rf: Floats | None = None) -> Json:
    v2 = Ledger(panel, "premia_v2_full")
    doubled, rank, legacy, passive = (Ledger(panel, p, v) for p, v in (
        ("premia_v2_full", "2x"), ("rank_ls", "1x"), ("legacy_n0", "1x"), ("equal_weight", "1x")))
    net = v2.cut("net", first, last)
    simplest, scale = rival(v2, rank, first, last)
    checks = run_battery(
        net, n_trials=TRIALS, net_double_cost=float(doubled.cut("net", first, last).sum()), rival=simplest,
        next_data_net=next_data_net,
        not_applicable={"C1": "no passive fills: the simulator trades at the close and charges a proportional cost"})
    excess = passive.series["net"] - (rf if rf is not None else 0.0)
    keep = (passive.years >= first) & (passive.years <= last)
    passive_scale = v2.cut("exposure", first, last).mean() / passive.cut("exposure", first, last).mean()
    return {
        "inputs": {"first_year": first, "last_year": last, "days": net.size, "net_total": net.sum(), "n_trials": TRIALS,
                   "rival": "rank_ls", "rival_scale": scale, "next_data_net": next_data_net},
        "checks": checks, "flags": [k for k, c in checks.items() if c["flag"]],
        "exploratory": {
            "C6_equal_weight_minus_cash": difference(net, excess[keep] * passive_scale),
            "C6_legacy_n0": difference(net, rival(v2, legacy, first, last)[0]),
            "C7_double_cost_on_the_published_path": float((net - v2.cut("cost", first, last)).sum()),
            "C7_net_sharpe_at_double_cost": annualized_sharpe(doubled.cut("net", first, last)),
        },
        "processor_seconds_of_the_replays": {
            "forecast": float(v2.series["forecast_seconds"]), "replay_1x": float(v2.series["replay_seconds"]),
            "replay_2x_for_C7": float(doubled.series["replay_seconds"]),
            "rank_ls_for_C6": float(rank.series["replay_seconds"])},
    }


def batteries(kf49: Any, us: Any) -> Json:
    v2, back, ahead = (Ledger(p, "premia_v2_full") for p in ("kf49", "kf49_back", "kf49_next"))
    rf = {name: panel.rf[np.isin(panel.dates, Ledger(name, "premia_v2_full").series["dates"])]
          for name, panel in (("kf49", kf49), ("us", us))}
    oos = float(v2.cut("net", 2016).sum())
    published_oos = published(FIRST_PUBLISHED)["results"]["kf49"]["runs"]["1x"]["premia_v2_full"]["oos"]
    out = {
        "kf49_full_sample": one_battery("kf49", 1975, 2025, oos, rf["kf49"]),
        "kf49_dev_val_only_exploratory": one_battery("kf49", 1975, 2015, oos, rf["kf49"]),
        "us_locked_oos": one_battery("us", 2022, 2025, float(Ledger("us_back", "premia_v2_full").cut("net").sum()),
                                     rf["us"]),
    }
    out["kf49_full_sample"] |= {"truth": "failed", "truth_reason": (
        "The claim that failed is that the policy earns. That it earned in the archive of 1975-1995 reproduces. The later "
        "evidence, the Locked OOS, was printed in the same bullet as the headline, and PR 7 confirmed it over 1996-2025.")}
    out["us_locked_oos"] |= {"truth": "failed", "truth_reason": (
        "The claim that failed is that the policy beats legacy_n0 at 2x and 3x costs: PR 7 reverses it on 2010-2025. The "
        "level, +0.523, is not reversed by any later sample, and none distinguishes it from zero.")}
    out["kf49_full_sample"]["exploratory"]["C8_first_publication_oos_net_pct_per_year"] = published_oos[
        "ann_net_return_pct"]
    out["kf49_full_sample"]["exploratory"]["C8_other_readings_net_total"] = {
        "1927-1974, the unused years just before, almost as long": float(back.cut("net").sum()),
        "2026-01 to 2026-10, the unused months just after": float(ahead.cut("net", 2026).sum())}
    return out


def unused_data() -> Json:
    """The frozen rules on data that no commit of the repository had touched. Each was run once."""
    out: Json = {}
    for sample, panel, first, last in (("kf49_1927_1974", "kf49_back", 1927, 1974), ("kf49_2026", "kf49_next", 2026, 2026),
                                       ("us_2005_2008", "us_back", 2005, 2008), ("us_2026", "us_next", 2026, 2026)):
        out[sample] = {f"{policy} {variant}": describe(Ledger(panel, policy, variant), first, last)
                       for policy, variant in simulate.JOBS[panel]}
    replay, now = Ledger("kf49_next", "premia_v2_full"), Ledger("kf49", "premia_v2_full")
    out["kf49_book_opened_in_january_2020"] = {str(y): {
        "correlation_with_the_book_opened_in_1975": float(np.corrcoef(*(
            x.cut("net", y, y)[: now.cut("net", y, y).size] for x in (replay, now)))[0, 1]),
        "mean_gross_exposure": replay.cut("exposure", y, y).mean(),
        "mean_gross_exposure_opened_in_1975": now.cut("exposure", y, y).mean()} for y in range(2020, 2026)}
    return out


def us_equities() -> Json:
    record = published(CLAIM)["results"]["us_equities"]["runs"]
    out: Json = {"published": {}, "rerun_on_todays_yahoo_data": {}, "v2_minus_legacy_sharpe": {}}
    for multiple in ("1x", "2x", "3x"):
        v2, legacy = Ledger("us", "premia_v2_full", multiple), Ledger("us", "legacy_n0", multiple)
        for name, ledger in (("premia_v2_full", v2), ("legacy_n0", legacy)):
            out["published"][f"{name} {multiple}"] = {s: record[multiple][name][s]["net_sharpe"] for s in ("oos", "all")}
            out["rerun_on_todays_yahoo_data"][f"{name} {multiple}"] = {
                "oos": annualized_sharpe(ledger.cut("net", 2022)), "all": annualized_sharpe(ledger.cut("net"))}
        for sample, first in (("oos", 2022), ("all", 2010)):
            test = paired_sharpe_bootstrap(v2.cut("net", first), legacy.cut("net", first))
            out["v2_minus_legacy_sharpe"][f"{sample} {multiple}"] = {
                k: test[k] for k in ("diff", "ci_low", "ci_high", "p_value_two_sided")}
    return out


def ratios() -> Json:
    """Published reductions, and the same reductions at equal gross exposure or equal account size."""
    results = published(CLAIM)["results"]
    null = results["synthetic"]["scenarios"]["pure_null"]["policies"]
    oos = {p: results["us_equities"]["runs"]["1x"][p]["oos"] for p in ("legacy_n0", "premia_v2_full")}
    old, new = null["legacy_n0"], null["premia_v2_full"]

    def reduction(cost_old: float, cost_new: float, held_old: float, held_new: float) -> Json:
        return {"published": cost_old / cost_new, "smaller_book": held_old / held_new,
                "per_unit_of_exposure": cost_old / cost_new / (held_old / held_new)}

    fields = ("ann_cost_bps_mean", "mean_gross_exposure_mean")
    capacity = published(CLAIM, "v3_study_summary")["experiments"]["capacity"]["policies"]
    curve = {(p, s): {c["aum_millions"]: c for c in capacity[p][s]["curve"]}
             for p in ("premia_v2_full", "premia_v3_impact_aware", "legacy_n0") for s in ("all", "oos")}
    peak = {(p, s): capacity[p][s]["peak_ann_dollar_pnl_millions"] for p, s in curve}
    v2, v3 = "premia_v2_full", "premia_v3_impact_aware"
    exposure = {f"{p} at {a} million": {s: Ledger("us", p, f"aum{a}_1x").cut("exposure", y).mean()
                                        for s, y in (("all", 2010), ("oos", 2022))} for p in (v2, v3) for a in (500, 1000)}
    kf = {p: results["kf49"]["runs"]["1x"][p]["oos"] for p in ("legacy_n0", v2)}
    return {
        "pure_null_fee": reduction(*(d[f] for f in fields for d in (old, new))),
        "pure_null_drawdown_pct": {
            "published": [d["max_drawdown_pct_mean"] for d in (old, new)],
            "per_unit_of_exposure": [d["max_drawdown_pct_mean"] / d[fields[1]] for d in (old, new)]},
        "us_oos_fee": reduction(*(oos[p][f] for f in ("ann_cost_bps", "mean_gross_exposure") for p in oos)),
        "kf49_oos_drawdown_pct": {
            "published": [kf[p]["max_drawdown_pct"] for p in kf],
            "per_unit_of_exposure": [kf[p]["max_drawdown_pct"] / kf[p]["mean_gross_exposure"] for p in kf]},
        "capacity_peak_pnl": {
            "published_full_sample": peak[v3, "all"] / peak[v2, "all"],
            "accounts_compared_millions": [capacity[p]["all"]["peak_pnl_aum_millions"] for p in (v3, v2)],
            "full_sample_at_500_million": curve[v3, "all"][500.0]["ann_dollar_pnl_millions"]
            / curve[v2, "all"][500.0]["ann_dollar_pnl_millions"],
            "locked_oos_at_500_million": curve[v3, "oos"][500.0]["ann_dollar_pnl_millions"]
            / curve[v2, "oos"][500.0]["ann_dollar_pnl_millions"],
            "locked_oos_at_1000_million": curve[v3, "oos"][1000.0]["ann_dollar_pnl_millions"]
            / curve[v2, "oos"][1000.0]["ann_dollar_pnl_millions"],
            "v2_largest_trade_over_daily_volume_at_500_million": curve[v2, "all"][500.0]["max_adv_participation"],
            "over_legacy_n0": {s: peak[v3, s] / peak["legacy_n0", s] for s in ("all", "oos")},
            "impact_reduction_at_1000_million": {
                s: curve[v2, s][1000.0]["ann_impact_bps"] / curve[v3, s][1000.0]["ann_impact_bps"] for s in ("all", "oos")},
            "half_sharpe_capacity_above_grid_in_oos": {p: capacity[p]["oos"]["aum_50pct_above_max_tested"]
                                                       for p in (v2, v3)},
            "mean_gross_exposure_rerun": exposure,
        },
    }


def published_oos() -> Json:
    """Numbers of the claim commit that the census quotes as later evidence."""
    results = published(CLAIM)["results"]
    ladder = ("baseline_ols", "premia_v2_base", "premia_v2_eb", "premia_v2_full")
    hybrid = published(CLAIM, "v3_study_summary")["experiments"]["hybrid_risk"]["us_equities"]["runs"]
    pair = [hybrid[f"hybrid_pca_k{k}"] for k in (0, 5)]
    return {
        "2x_t": lo_sharpe_stats(Ledger("kf49", "premia_v2_full", "2x").cut("net", 2016))["t_stat"],
        "us_oos_t": results["us_equities"]["runs"]["1x"]["premia_v2_full"]["oos"]["lo_t_stat"],
        "kf49_ablation_oos": [results["kf49"]["runs"]["1x"][p]["oos"]["net_sharpe"] for p in ladder],
        "us_ablation_dev_val": [results["us_equities"]["runs"]["1x"][p]["dev_val"]["net_sharpe"] for p in ladder],
        "hybrid_vol_ratio_oos": [h["oos"]["risk_calibration"]["vol_ratio"] for h in pair],
        "hybrid_qlike_all": [h["all"]["risk_calibration"]["qlike"] for h in pair],
        "hybrid_qlike_oos": [h["oos"]["risk_calibration"]["qlike"] for h in pair],
    }


def gap(v2: Ledger) -> Json:
    """The published mean net return, split into parts that add up (bps per year over all 12,857 days)."""
    total_days, scale = v2.series["net"].size, YEAR * 1e4
    window = (1975, 1995)

    def contribution(panel: str, variant: str) -> float:
        return Ledger(panel, "premia_v2_full", variant).cut("net", *window).sum() / total_days * scale

    base, late = contribution("kf49", "1x"), contribution("kf49", "late_1x")
    jones, both = contribution("kf49_early", "jones_1x"), contribution("kf49_early", "late_jones_1x")
    recent = v2.cut("net", 1996).sum() / total_days * scale
    return {
        "published_mean_net": v2.series["net"].mean() * scale,
        "delay_first": {"lost_to_a_one_day_delay": base - late, "lost_to_costs_of_the_time": late - both,
                        "left_from_1975_1995": both, "earned_1996_2025": recent},
        "costs_first": {"lost_to_costs_of_the_time": base - jones, "lost_to_a_one_day_delay": jones - both,
                        "left_from_1975_1995": both, "earned_1996_2025": recent},
    }


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [clean(v) for v in value]
    if isinstance(value, np.bool_ | np.integer | np.floating):
        value = value.item()
    return float(f"{value:.6g}") if isinstance(value, float) and math.isfinite(value) else value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true", help="make the missing ledgers first (45 minutes)")
    if parser.parse_args().simulate:
        LEDGERS.mkdir(parents=True, exist_ok=True)
        for name in simulate.JOBS:
            simulate.simulate(name)
        seeds.main()
    kf49, us = PANELS["kf49"](), PANELS["us"]()
    v2 = Ledger("kf49", "premia_v2_full")
    scored = np.isin(kf49.dates, v2.series["dates"])
    factors = {k: f[scored] for k, f in kf49.factors.items()}
    report: Json = {
        "claim": {
            "repository": "premia-lab", "file": "README.md", "commit": CLAIM, "date": "2026-12-24",
            "quote": "Full-sample Net Sharpe **`+1.028`** (Lo $t = +5.56$, Deflated SR = `1.000` at "
                     "$N_{\\text{trials}} = 14$, **FF5+Mom $\\alpha = +1.29\\%$/yr, NW $t = +5.08$**)",
            "correction": CORRECTION, "first_published": f"{FIRST_PUBLISHED}, 2026-12-08, as +0.993"},
        "data": {"kf49_sha256": data_loader.panel_content_sha256(kf49), "us_sha256": data_loader.panel_content_sha256(us),
                 "published_sha256": {p: published(CLAIM)["results"][p]["data"]["content_sha256"]
                                      for p in ("kf49", "us_equities")}},
        "reproduction": reproduction(v2, factors),
        "policies_by_period": {f"{p} {v}": by_period(Ledger("kf49", p, v)) for p, v in (
            ("premia_v2_full", "1x"), ("premia_v2_full", "2x"), ("legacy_n0", "1x"), ("rank_ls", "1x"))},
        "v2_minus_rivals_sharpe": {
            f"{other} {period}": {k: test[k] for k in ("diff", "ci_low", "ci_high", "p_value_two_sided")}
            for other in ("legacy_n0", "rank_ls") for period, span in PERIODS.items()
            for test in [paired_sharpe_bootstrap(v2.cut("net", *span), Ledger("kf49", other).cut("net", *span))]},
        "when": when_did_it_stop(v2), "tradable": tradable(kf49), "gap_bps_per_year": gap(v2),
        "aggregation": aggregation(v2, factors), "battery": batteries(kf49, us), "unused_data": unused_data(),
        "us_equities": us_equities(), "ratios": ratios(), "fresh_synthetic_seeds": seeds.summary(),
        "published_oos": published_oos(),
        "halves": {"best_block_share": best_block_share(v2.series["net"]), "decay": decay_ratio(v2.series["net"]),
                   "split_date": str(v2.series["dates"][v2.series["net"].size // 2])},
    }
    report["census"] = census(clean(report))
    path = ROOT / "results" / "premia_kf49.json"
    path.write_text(json.dumps(clean(report), indent=1) + "\n")
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
