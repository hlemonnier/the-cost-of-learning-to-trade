"""Rebuild results/cross_quote.json from the public Binance archive and the repository's commits.

    python fetch.py && python run.py

Long computations are stored under work/cq_cache and reused. Delete that folder to start again.
"""

from __future__ import annotations

import json
import math
import subprocess
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
import requests

import census
import claims
import diagnose
import fetch
import repo
import stages
import tail
from cscv import probability_of_overfitting
from diagnose import DEVELOPMENT, LATER, PERIODS
from stages import ALL, AUDITED, FIRST, FIXED, YEAR, YEAR_FIRST, cached
from study import Study, by_month, daily, summary

OUTPUT = repo.ROOT / "results/cross_quote.json"
FEES = np.round(np.arange(0.0, 3.0001, 0.1), 2)
FEES_CLOSE_UP = np.round(np.arange(0.90, 1.1001, 0.01), 2)


def readme_signs() -> dict[str, dict[str, str]]:
    """Warnings that the audited README already printed, each checked against the file."""
    quotes = {
        "v2 earned less than the baseline over 12 months": "earned less than the baseline (+12.28 vs. +20.49 bps)",
        "interval of the walk-forward difference spans zero": "The 95% bootstrap interval for the difference spans zero (−68.17 to +126.06 bps).",
        "deflated Sharpe ratio at 36 trials": "**`0.278` (36)**",
        "t statistic of the walk-forward": "**`+1.02` (`0.310`)**",
        "a lower fee makes v2 lose": "| 0.5 | +66.8 | −32.9 | −67.7 | −103.8 | +103.0 | 92 |",
        "five more minutes of delay make v2 lose": "| **1.0** | +76.2 | **+12.3** | −17.1 | −40.8 | **+20.5** | **52** |",
        "no drawdown difference from the gate": "The gate alone made no difference on the 12-month panel.",
    }
    return {name: census._quoted(AUDITED, quote) for name, quote in quotes.items()}


def reproduction(old: Study, year: dict[str, Any], first: dict[str, Any]) -> dict[str, Any]:
    """Published values next to the values that the code of their time gives today."""

    def table(sha: str, path: str, key: str) -> pd.DataFrame:
        return pd.read_csv(StringIO(repo.show(sha, path))).set_index(key)

    fixed_rules = table(AUDITED, "reports/tables/binance_usdm_2024_2025_5m/ablation_metrics.csv", "variant")["cum_return_bps"]
    v2, base = old.v2_signals()["target_position"], old.baseline()
    result: dict[str, Any] = {
        "fixed_12_months": {
            "commit": AUDITED,
            "v2": {"published": fixed_rules["05_upgraded_v2"], "reproduced": summary(old.account(v2, *DEVELOPMENT))["net"]},
            "baseline": {"published": fixed_rules["01_naive_2leg"], "reproduced": summary(old.account(base, *DEVELOPMENT))["net"]},
        }
    }
    for name, sha, run in (("walk_forward_audited", AUDITED, year), ("walk_forward_first_publication", FIRST, first)):
        published = table(sha, "reports/tables/walkforward_oos_summary.csv", "strategy")
        delta = table(sha, "reports/tables/walkforward_oos_bootstrap.csv", "comparison").loc["wf_oos_v2_vs_naive"]
        ours = run["bootstrap"].loc["wf_oos_v2_vs_naive"]
        columns = ["cum_return_bps", "sharpe_ann", "se_sharpe_ann", "lrv_ratio", "dsr"]
        es = ["delta_es95_bps", "delta_es95_ci_low_bps", "delta_es95_ci_high_bps"]
        result[name] = {
            "commit": sha,
            **{
                rule: {"published": published.loc[row, columns].to_dict(), "reproduced": run["summary"].loc[row, columns].to_dict()}
                for rule, row in (("v2", "upgraded_v2_wf_oos"), ("baseline", "naive_2leg_oos"))
            },
            "delta_es95": {"published": delta[es].tolist(), "reproduced": ours[es].tolist()},
        }
    holdout = table(FIXED, "reports/tables/holdout/fixed_rules.csv", "rule")
    btc = holdout[(holdout["window"] == "holdout") & (holdout["pair"] == "BTC") & (holdout["fee_bps_per_leg"] == 1.0) & (holdout["execution_delay_bars"] == 1)]
    result["later_21_months"] = {
        "v2_published_code": {"published": census._quoted(FIXED, "lost 290.0 bps on BTC"), "reproduced": summary(old.account(v2, *LATER))["net"]},
        "baseline": {"published": btc.loc["naive_2leg", "net_return_bps"], "reproduced": summary(old.account(base, *LATER))["net"]},
        "v2_corrected_code_published": btc.loc["upgraded_v2", "net_return_bps"],
    }
    pairs = holdout[(holdout["fee_bps_per_leg"] == 1.0) & (holdout["execution_delay_bars"] == 1)].loc["calibrated_edge"]
    pairs = pairs[pairs["pair"].isin(["BTC", "book"])]
    result["calibrated_edge_published"] = dict(zip(pairs["window"] + "/" + pairs["pair"], pairs["net_return_bps"], strict=True))
    return result


def between_publications() -> dict[str, Any]:
    """Why the walk-forward moved from +63.10 on 2026-12-08 to +61.27 on 2026-12-24."""
    returns = {name: stages.walk_forward(name)["summary"]["cum_return_bps"].to_dict() for name in ("first_year", "before_entry_charge", "after_entry_charge", "audited_year")}
    prices = [pd.read_parquet(path / "prices.parquet") for path in (YEAR_FIRST, YEAR)]
    return {
        "walk_forward_net_bps": returns,
        "commits": {"first_year": FIRST, "before_entry_charge": "27fc636", "after_entry_charge": "9b0395a", "audited_year": AUDITED},
        "subject_of_9b0395a": "Charge walk-forward accounts for entries and parameter switches",
        "panels_identical_under_both_ingestions": bool(prices[0].equals(prices[1])),
    }


def availability() -> dict[str, Any]:
    """How much unused data was already public on the day of the first publication."""
    published = subprocess.run(["git", "-C", str(repo.REPO), "show", "-s", "--format=%cI", FIRST], check=True, capture_output=True, text=True).stdout.strip()
    archive = f"{fetch.MIRROR}/futures/um/monthly/klines/BTCUSDC/1m/BTCUSDC-1m-{{}}.zip"
    stored = {month: requests.head(archive.format(month), timeout=45).headers["Last-Modified"] for month in ("2025-03", "2025-07", "2026-11")}
    return {
        "first_publication": published,
        "sample_end": DEVELOPMENT[1],
        "days_between": (pd.Timestamp(published) - pd.Timestamp(DEVELOPMENT[1], tz="UTC")).days,
        "archive_last_modified": stored,
    }


def twelve_month_bridge(fixes: dict[str, Any]) -> dict[str, float]:
    net = {name: runs["development"]["net"] for name, runs in fixes.items()}
    persistence, time_stop = net["persistence_only"] - net["published"], net["time_stop_only"] - net["published"]
    return {
        "published": net["published"],
        "persistence_fix_alone": persistence,
        "time_stop_fix_alone": time_stop,
        "interaction": net["both"] - net["published"] - persistence - time_stop,
        "corrected": net["both"],
    }


def without_carry(study: Study) -> dict[str, dict[str, float]]:
    """v2 with its funding term switched off, to see how much of the loss that term brings. A diagnosis, not a new rule."""
    target = study.v2_signals(carry_weight=0.0)["target_position"]
    return {period: summary(study.account(target, *dates)) for period, dates in PERIODS.items()}


def later_loss(accounts: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """v2's 21-month loss against the baseline, by component and month. Components are sums, so they add up exactly."""
    tables = {rule: diagnose.monthly(log) for rule, log in accounts.items()}
    gap = tables["v2"] - tables["baseline"]
    return {
        "totals": {rule: table.sum().to_dict() for rule, table in tables.items()},
        "v2_minus_baseline": gap.sum().to_dict(),
        "months_where_v2_trails": int((gap["net_pnl"] < 0).sum()),
        "months_where_v2_loses": int((tables["v2"]["net_pnl"] < 0).sum()),
        "months": len(gap),
        "by_month": {rule: table.reset_index(names="month").to_dict("records") for rule, table in tables.items()},
    }


def overfitting(grids: dict[str, pd.DataFrame]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, grid in grids.items():
        year = grid.loc[grid.index < pd.Timestamp(DEVELOPMENT[1], tz="UTC")]
        totals = year.sum()
        result[name] = {
            "configurations": year.shape[1],
            "distinct_configurations": int(year.round(9).T.drop_duplicates().shape[0]),
            "days": len(year),
            "net_of_worst_median_best_bps": [totals.min(), totals.median(), totals.max()],
            "configurations_with_positive_net": int((totals > 0).sum()),
            **{f"{blocks}_blocks": probability_of_overfitting(year, blocks) for blocks in (12, 16)},
        }
    return result


def tail_claim(tail_now: dict[str, Any], tail_next: dict[str, Any]) -> dict[str, Any]:
    """The battery tests a daily net PnL. The tail claim is about another statistic, so only analogues of C6 and C8 exist."""
    reason = "the claim is a difference of expected shortfalls per bar, not a net profit"
    interval = tail_now["ci95"]["equal_exposure_published_estimator_and_blocks"]
    following = tail_next["delta_es95_as_traded"]["published_estimator"]
    return {
        "claim": "delta ES95 +0.474 [+0.383, +0.574]",
        "label": "failed",
        "why": "The advantage reverses when the baseline is scaled to v2's average absolute position, which PR 8 found.",
        "battery": {f"C{i}": {"flag": None, "reason": reason} for i in range(1, 9)},
        "exploratory": {
            "C6_on_es95": {"flag": interval[0] <= 0, "difference": tail_now["delta_es95_at_equal_exposure"]["published_estimator"], "ci95": interval},
            "C8_on_es95": {"flag": following <= 0, "next_273_days": following},
        },
    }


def order_against_volume(study: Study, log: pd.DataFrame) -> dict[str, float]:
    """Size of each order against the dollar volume of its bar in the thinner leg."""
    volume = study.prices[["BTCUSDC_quote_volume", "BTCUSDT_quote_volume"]].min(axis=1).loc[log.index]
    ratio = (log["turnover"] * study.backtest_cfg.order_notional_usd / volume)[log["turnover"] > 0]
    return {"orders": len(ratio), "median": ratio.median(), "max": ratio.max(), "share_above_whole_bar": float((ratio > 1).mean())}


def readable(value: Any) -> Any:
    """Plain JSON types, floats at six significant digits, no NaN."""
    if isinstance(value, dict):
        return {str(k): readable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [readable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.6g}") if math.isfinite(value) else str(value)
    return value


def main() -> None:
    download = fetch.fetch()
    published, fixed = repo.load(AUDITED), repo.load(FIXED)
    old, new = Study(published, ALL), Study(fixed, ALL)
    walks = {name: stages.walk_forward(name) for name in stages.WALK_FORWARDS}
    year, everything = walks["audited_year"], walks["audited_all"]

    signals, base_target = old.v2_signals(), old.baseline()
    accounts = {
        period: {"v2": old.account(signals["target_position"], *dates), "baseline": old.account(base_target, *dates)}
        for period, dates in PERIODS.items()
    }
    fixes = cached("corrections", lambda: diagnose.corrections(old, fixed))
    grid = cached("fee_grid", lambda: diagnose.fee_grid(Study(published, YEAR), FEES))
    close_up = cached("fee_grid_close_up", lambda: diagnose.fee_grid(Study(published, YEAR), FEES_CLOSE_UP))
    scenarios = cached("later_scenarios", lambda: census.later_scenarios(old, fixed))

    oos = year["returns"].index
    walk_logs = {rule: log.loc[oos] for rule, log in year["accounts"].items()}
    walk_later = {rule: claims.between(log, LATER) for rule, log in everything["accounts"].items()}
    tails = {
        "walk_forward_9_months": cached("tail", lambda: tail.decompose(walk_logs["v2"], walk_logs["baseline"], published, fixed, n_boot=1000)),
        "walk_forward_next_273_days": tail.decompose(
            *(claims.between(everything["accounts"][rule], claims.NEXT_NINE_MONTHS) for rule in ("v2", "baseline")), published, fixed, n_boot=0
        ),
        "fixed_v2_12_months": tail.decompose(*accounts["development"].values(), published, fixed, n_boot=0),
        "fixed_v2_later_21_months": tail.decompose(*accounts["later"].values(), published, fixed, n_boot=0),
    }

    later_daily = {rule: daily(log["net_pnl"]) for rule, log in accounts["later"].items()}
    walk_forward_later = {f"{rule}_net": summary(log)["net"] for rule, log in walk_later.items()}
    facts = {
        "later_scenarios": scenarios,
        "corrections": fixes,
        "tail": tails["walk_forward_9_months"],
        "walk_forward_later": walk_forward_later,
        "baseline_later": claims.later_evidence(later_daily["baseline"]),
    }

    trade_tables = {
        period: {rule: diagnose.trade_summary(diagnose.trades(old, log, signals)) for rule, log in logs.items()} for period, logs in accounts.items()
    }

    battery = {
        "v2_fixed_12_months": {
            "claim": "+12.28 bps",
            "label": "failed",
            "why": "Corrected code reverses the sign on the same months, and the published code loses on the later ones.",
            **claims.fixed_v2(old),
            "later_21_months": claims.later_evidence(later_daily["v2"]),
        },
        "v2_walk_forward_9_months": {
            "claim": "+61.27 bps against +32.38",
            "label": "failed",
            "why": "The same procedure and code loses over the 21 later months while the baseline earns. With the corrected code it is flat.",
            **claims.walk_forward_v2(old, year, everything, walks["audited_year_double_cost"]),
            "later_21_months": {
                "published_code": {rule: claims.later_evidence(daily(log["net_pnl"])) for rule, log in walk_later.items()},
                "corrected_code": {
                    rule: claims.later_evidence(daily(claims.between(log, LATER)["net_pnl"])) for rule, log in walks["fixed_all"]["accounts"].items() if rule == "v2"
                },
                "months_without_any_position_published_code": int((by_month(walk_later["v2"]["pos_held"].abs()) == 0).sum()),
            },
        },
        "baseline_12_months": {
            "claim": "+20.49 bps",
            "label": "held",
            "why": "Weak: only the sign held on BTC, without significance, and no rule was written in advance for the baseline. It lost on SOL and BNB.",
            **claims.baseline(old),
            "later_21_months": claims.later_evidence(later_daily["baseline"]),
        },
        "calibrated_edge_book_12_months": {
            "claim": "+92.5 bps",
            "label": "held",
            "why": "The book was the secondary criterion of a test written in advance and run once. The primary criterion, on BTC, failed.",
            **cached("edge_book", lambda: claims.calibrated_edge(new, ("BTC", "ETH", "SOL", "BNB"))),
        },
        "calibrated_edge_btc_12_months": {
            "claim": "+202.2 bps",
            "label": "failed",
            "why": "Primary criterion written in advance: positive on BTC and above both other rules. It earned less than the baseline.",
            **cached("edge_btc", lambda: claims.calibrated_edge(new, ("BTC",))),
        },
        "tail_walk_forward_9_months": tail_claim(tails["walk_forward_9_months"], tails["walk_forward_next_273_days"]),
    }

    results = {
        "case": "cross_quote",
        "repository": "Crypto-Premium-Regime-Gating",
        "commits": {"first_publication": FIRST, "audited": AUDITED, "corrected": FIXED},
        "units": "basis points of the notional of one leg, unless a key says otherwise",
        "download": download,
        "reproduction": reproduction(old, year, walks["first_year"]),
        "between_publications": between_publications(),
        "availability": cached("availability", availability),
        "corrections_one_at_a_time": fixes,
        "bridge_12_months": twelve_month_bridge(fixes),
        "accounts": {period: {rule: summary(log) for rule, log in logs.items()} for period, logs in accounts.items()},
        "later_loss": later_loss(accounts["later"]),
        "premium": cached("premium", lambda: diagnose.premium(old)),
        "trades": trade_tables,
        "per_trade_bridge_v2": diagnose.per_trade_bridge(trade_tables["development"]["v2"], trade_tables["later"]["v2"]),
        "without_carry_term": {
            "published_code": without_carry(old),
            "corrected_code": without_carry(new),
        },
        "readme_signs": readme_signs(),
        "fee_grid": {
            "step_0.1": grid.to_dict("records"),
            "step_0.01": close_up.to_dict("records"),
            "noise_0_to_3": diagnose.fee_noise(grid, 0.0, 3.0),
            "noise_0.5_to_1.5": diagnose.fee_noise(grid, 0.5, 1.5),
            "noise_0.9_to_1.1": diagnose.fee_noise(close_up, 0.9, 1.1),
            "extra_trades": [diagnose.extra_trades(grid, fee) for fee in (0.0, 0.5)],
        },
        "tail": tails,
        "overfitting": overfitting({"published_code": year["grid_daily"], "corrected_code": walks["fixed_year"]["grid_daily"]}),
        "detection": {
            "fixed_v2_against_baseline": claims.detection(later_daily["v2"], later_daily["baseline"]),
            "fixed_v2_against_zero": claims.detection(later_daily["v2"], later_daily["v2"] * 0.0),
            "walk_forward_against_baseline": claims.detection(*(daily(walk_later[rule]["net_pnl"]) for rule in ("v2", "baseline"))),
        },
        "order_size_against_bar_volume": {period: order_against_volume(old, logs["v2"]) for period, logs in accounts.items()},
        "battery": battery,
        "walk_forward_later": walk_forward_later,
        "later_scenarios": scenarios,
        "census": census.rows(FIRST, AUDITED, FIXED, facts),
        "wall_seconds": stages.seconds(),
    }
    OUTPUT.write_text(json.dumps(readable(results), indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
