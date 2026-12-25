"""Turn the replays and the committed results into the numbers of queue_fill.json."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from battery import newey_west_t, run_battery, sharpe

Json = dict[str, Any]
REPOSITORY = Path(__file__).resolve().parents[3]
PUBLISHED, CORRECTED = "9bf335c", "c413237"
OPTIMISTIC = "results/market/multi_regime_daily_optimistic.csv"
CONSERVATIVE = "results/market/multi_regime_daily_conservative.csv"
B0, B3 = "B0_StaticTouch", "B3_AdaptiveEWMA_CJ"
M1, M3, M4, M5 = "M1_PublicHMM_CJ", "M3_LeadLagHMM_CJ", "M4_AsymSkewLeadLagHMM_CJ", "M5_FillEdge"
STUDIED = (M1, M3, M4)
CLIP_USD, CLIPS, CAPITAL_USD = 10_000.0, 10, 100_000.0
CHOSEN_DATE, CHOSEN_SYMBOLS = "2023-08-16", ("BTCUSDT", "SOLUSDT")


def committed(commit: str, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY), "show", f"{commit}:{path}"], check=True, capture_output=True, text=True
    ).stdout


def committed_csv(commit: str, path: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(committed(commit, path)))


def committed_json(commit: str, path: str) -> Json:
    return json.loads(committed(commit, path))


def daily(rows: pd.DataFrame, column: str = "net_pnl_bps_day") -> pd.Series:
    """The repository's portfolio: the plain mean of the three symbols on each day."""
    by_day = rows.groupby("date")[column].agg(["mean", "size"])
    if not (by_day["size"] == 3).all():
        raise ValueError("a day does not have exactly three symbols")
    return by_day["mean"]


def per_dollar(rows: pd.DataFrame) -> float:
    return float(1e4 * rows["net_pnl_usd"].sum() / rows["traded_notional_usd"].sum())


def summary(rows: pd.DataFrame) -> Json:
    series = daily(rows)
    t, p, _ = newey_west_t(series)
    return {
        "bps_day": series.mean(),
        "bps_per_dollar": per_dollar(rows),
        "traded_usd_per_asset_day": rows["traded_notional_usd"].mean(),
        "t": t,
        "p_one_sided": p,
        "positive_days": int((series > 0).sum()),
        "days": series.size,
    }


class Replays:
    """The rows of replay.py for the 32 OOS days and the 32 holdout days."""

    def __init__(self, folder: Path) -> None:
        def read(kind: str) -> pd.DataFrame:
            parts = [
                pd.read_csv(folder / f"{engine}_{split}{kind}.csv").assign(split=split)
                for split in ("oos", "holdout")
                for engine in ("published", "switches")
            ]
            return pd.concat(parts, ignore_index=True)

        self.rows, self.bins, days = read(""), read("_bins"), read("_days")
        self.days = days.drop_duplicates(["symbol", "date"])

    def of(self, engine: str, strategy: str, split: str = "oos", clip: float = CLIP_USD) -> pd.DataFrame:
        r = self.rows
        return r[(r.engine == engine) & (r.strategy == strategy) & (r.split == split) & (r.clip_usd == clip)]


def reproduction(replays: Replays) -> Json:
    """Largest gap between each replay and the row the repository committed for it."""
    holdout = committed_csv(CORRECTED, "results/market/holdout_daily.csv")
    targets = {
        "published engine, 32 OOS days": ("published", "oos", committed_csv(PUBLISHED, OPTIMISTIC)),
        "both switches off, 32 OOS days": ("neither", "oos", committed_csv(PUBLISHED, OPTIMISTIC)),
        "corrected engine, 32 OOS days": ("corrected", "oos", committed_csv(CORRECTED, OPTIMISTIC)),
        "corrected engine, 32 holdout days": ("corrected", "holdout", holdout[holdout.fill_model == "optimistic"]),
    }
    out = {}
    for name, (engine, split, target) in targets.items():
        r = replays.rows
        mine = r[(r.engine == engine) & (r.split == split) & (r.clip_usd == CLIP_USD)]
        both = mine.merge(target, on=["symbol", "date", "strategy"], suffixes=("", "_committed"), validate="1:1")
        if len(both) != len(mine):
            raise ValueError(f"{name}: some replays have no committed row")
        gap = (both["net_pnl_usd"] - both["net_pnl_usd_committed"]).abs().max()
        out[name] = {"replays": len(both), "strategies": both.strategy.nunique(), "largest_gap_usd": gap}
    published = replays.of("published", M4), replays.of("published", M3)
    out["mean_bps_day"] = {"M4": daily(published[0]).mean(), "M3": daily(published[1]).mean()}
    return out


def conservation(rows: pd.DataFrame) -> Json:
    """Check C1 in the units of the question: fills against the print that caused them, and two lenient readings."""
    total, fills = rows["traded_notional_usd"].sum(), rows["fills"].sum()
    out: Json = {"fills": int(fills), "filled_usd": total}
    for name in ("print", "same_ms", "step"):
        out[name] = {
            "share_of_fills_larger": rows[f"{name}_fills_above"].sum() / fills,
            "filled_over_available_total": total / rows[f"{name}_usd"].sum(),
            "largest_ratio": rows[f"{name}_max_ratio"].max(),
            "share_of_filled_usd_without_volume": rows[f"{name}_excess_usd"].sum() / total,
            "fills_without_any_print": int(rows[f"{name}_fills_without"].sum()),
        }
    return out


def mechanism(replays: Replays) -> Json:
    chosen = {}
    for engine in ("published", "corrected"):
        for strategy in STUDIED:
            rows = replays.of(engine, strategy)
            for symbol in CHOSEN_SYMBOLS:
                day = rows[(rows.date == CHOSEN_DATE) & (rows.symbol == symbol)]
                chosen[f"{engine} {strategy[:2]} {symbol}"] = conservation(day)
    everywhere = {
        f"{engine} {strategy[:2]} {split}": conservation(replays.of(engine, strategy, split))
        for engine in ("published", "cap_only", "corrected")
        for strategy in STUDIED
        for split in ("oos", "holdout")
    }
    b = replays.bins[(replays.bins.engine == "published") & (replays.bins.split == "oos")]
    bins = {}
    for strategy in STUDIED:
        g = b[b.strategy == strategy].groupby(["ratio_from", "ratio_to"])[["fills", "fill_usd", "edge_usd"]].sum()
        bins[strategy[:2]] = [
            {
                "ratio_from": low,
                "ratio_to": None if np.isinf(high) else high,
                "share_of_filled_usd": row.fill_usd / g.fill_usd.sum(),
                "edge_5s_bps": 1e4 * row.edge_usd / row.fill_usd if row.fill_usd else None,
            }
            for (low, high), row in g.iterrows()
        ]
    reweighted = {}
    for strategy in STUDIED:
        rows = replays.of("published", strategy)
        reweighted[strategy[:2]] = {
            "edge_5s_bps_as_filled": 1e4 * rows.edge_usd.sum() / rows.traded_notional_usd.sum(),
            "edge_5s_bps_if_each_fill_is_cut_to_its_print": 1e4 * rows.capped_edge_usd.sum() / rows.capped_usd.sum(),
            "share_of_filled_usd_left": rows.capped_usd.sum() / rows.traded_notional_usd.sum(),
        }
    cpu = replays.rows[(replays.rows.engine == "published") & (replays.rows.split == "oos")]["check_cpu_seconds"]
    return {
        "chosen_day": chosen,
        "all_days": everywhere,
        "exploratory_edge_by_fill_over_print": bins,
        "exploratory_published_fills_cut_to_their_print": reweighted,
        "check_cpu_seconds_per_replay": cpu.dropna().mean(),
    }


def size_response(replays: Replays) -> Json:
    sizes = sorted(replays.rows.clip_usd.unique())
    out: Json = {}
    for engine in ("published", "corrected"):
        for strategy in STUDIED:
            for split in ("oos", "holdout"):
                table = {f"{usd:g}": summary(replays.of(engine, strategy, split, usd)) for usd in sizes}
                out[f"{engine} {strategy[:2]} {split}"] = table
            for symbol in CHOSEN_SYMBOLS:
                rows = {usd: replays.of(engine, strategy, clip=usd) for usd in sizes}
                day = {u: r[(r.date == CHOSEN_DATE) & (r.symbol == symbol)].iloc[0] for u, r in rows.items()}
                out[f"{engine} {strategy[:2]} {symbol} {CHOSEN_DATE}"] = {
                    f"{u:g}": {
                        "bps_day": r.net_pnl_bps_day, "bps_per_dollar": 1e4 * r.net_pnl_usd / r.traded_notional_usd
                    }
                    for u, r in day.items()
                }
    return out


def decomposition(replays: Replays) -> Json:
    """Published minus corrected, split between the two fill rules, then between turnover and edge."""
    old, new = (committed_json(c, "results/market/multi_regime_summary.json") for c in (PUBLISHED, CORRECTED))
    unchanged = ("calibrations", "frozen_strategy_params", "frozen_alpha_params", "base_config")
    out: Json = {
        "identical_in_both_commits": {key: old[key] == new[key] for key in unchanged},
        "validation_choice": {
            name: {k: s["validation_selection"][k] for k in ("frozen_gamma", "frozen_dir_pull_alpha_z")}
            for name, s in (("published", old), ("corrected", new))
        },
    }
    for strategy in STUDIED:
        for split in ("oos", "holdout"):
            engines = ("published", "neither", "cross_only", "cap_only", "corrected")
            rows = {e: replays.of(e, strategy, split) for e in engines}
            mean = {e: daily(r).mean() for e, r in rows.items()}
            # Turnover in units of capital per day turns an edge per dollar into bps per day
            turnover = {e: r.traded_notional_usd.mean() / CAPITAL_USD for e, r in rows.items()}
            edge = {e: per_dollar(r) for e, r in rows.items()}
            out[f"{strategy[:2]} {split}"] = {
                "bps_day": mean,
                "bps_per_dollar": edge,
                "turnover": turnover,
                "total_change": mean["corrected"] - mean["neither"],
                "volume_cap_first": mean["cap_only"] - mean["neither"],
                "quote_crossing_second": mean["corrected"] - mean["cap_only"],
                "quote_crossing_first": mean["cross_only"] - mean["neither"],
                "volume_cap_second": mean["corrected"] - mean["cross_only"],
                "volume_cap_average": (mean["cap_only"] - mean["neither"] + mean["corrected"] - mean["cross_only"]) / 2,
                "quote_crossing_average": (mean["cross_only"] - mean["neither"] + mean["corrected"] - mean["cap_only"]) / 2,
                "m2_likelihood_and_other_parts": 0.0,
                "of_which_less_volume_at_the_old_edge": (turnover["corrected"] - turnover["neither"]) * edge["neither"],
                "of_which_worse_edge_on_what_is_left": turnover["corrected"] * (edge["corrected"] - edge["neither"]),
            }
    return out


def published_hints(replays: Replays) -> Json:
    """What the numbers committed on the day of publication already showed, next to the exchange's volume."""
    tape = replays.days[replays.days.split == "oos"]
    out: Json = {"filled_over_market_volume": {}, "prints": {}}
    for commit, path in ((PUBLISHED, OPTIMISTIC), (PUBLISHED, CONSERVATIVE), (CORRECTED, OPTIMISTIC)):
        rows = committed_csv(commit, path).merge(tape, on=["symbol", "date"], validate="m:1")
        rows["share"] = rows.traded_notional_usd / rows.tape_usd
        rows["above"] = rows.share > 1
        table = rows.groupby(["strategy", "symbol"]).agg(mean=("share", "mean"), max=("share", "max"), above=("above", "sum"))
        out["filled_over_market_volume"][f"{commit} {'front' if path == OPTIMISTIC else 'back'}"] = {
            f"{s} {symbol}": {"mean": r["mean"], "max": r["max"], "days_above_1": int(r["above"])}
            for (s, symbol), r in table.iterrows()
        }
    for symbol, g in tape.groupby("symbol"):
        out["prints"][symbol] = {
            "median_print_usd": g.median_print_usd.median(),
            "share_of_prints_below_one_clip": g.prints_below_clip.mean(),
            "share_of_volume_in_prints_below_one_clip": g.volume_in_prints_below_clip.mean(),
        }
    summary_json = committed_json(PUBLISHED, "results/market/multi_regime_summary.json")
    bounds = {
        s[:2]: {
            b: next(x for x in summary_json[f"portfolio_oos_{b}"] if x["strategy"] == s) for b in ("conservative", "optimistic")
        }
        for s in (B0, B3, M1, M3, M4)
    }
    out["published_bounds"] = {
        s: {
            "back_bps_day": b["conservative"]["mean_net_pnl_bps_day"],
            "front_bps_day": b["optimistic"]["mean_net_pnl_bps_day"],
            "front_fills_over_back_fills": b["optimistic"]["total_maker_fills"] / b["conservative"]["total_maker_fills"],
        }
        for s, b in bounds.items()
    }
    return out


def claim(
    rows: pd.DataFrame,
    rival: pd.DataFrame,
    *,
    trials: int,
    next_net: float,
    max_ratio: float | None,
    other_trials: int,
    baseline: pd.DataFrame,
) -> Json:
    """Inputs and output of the battery for one published daily series, plus the other readings of PLAN.md."""
    net = daily(rows)
    exposure = rows.mean_abs_inventory_clips.mean() / rival.mean_abs_inventory_clips.mean()
    turnover = rows.traded_notional_usd.mean() / rival.traded_notional_usd.mean()
    doubled = daily(rows.assign(x=(rows.net_pnl_usd - rows.fees_usd - rows.liquidation_cost_usd) * 1e4 / CAPITAL_USD), "x")
    options: Json = {"n_trials": trials, "net_double_cost": doubled.mean(), "next_data_net": next_net}
    if max_ratio is None:
        options["not_applicable"] = {
            "C1": "the repository commits no fills for M5, and its replay belongs to another thread of the project"
        }
    battery = run_battery(net, rival=daily(rival) * exposure, max_fill_over_volume=max_ratio, **options)
    kwargs = options | {"max_fill_over_volume": max_ratio}
    return {
        "mean_bps_day": net.mean(),
        "daily_bps": {date: value for date, value in net.items()},
        "annualized_sharpe": sharpe(net, 365),
        "rival_daily_bps": (daily(rival) * exposure).tolist(),
        "exposure_ratio": exposure,
        "battery": battery,
        "exploratory": {
            "C3 with the other trial count": run_battery(net, **kwargs | {"n_trials": other_trials}, rival=daily(rival))["C3"],
            "C6 with B0 scaled to equal turnover": run_battery(net, rival=daily(rival) * turnover, **kwargs)["C6"],
            "C6 with B3, scaled to equal exposure": run_battery(
                net,
                rival=daily(baseline) * (rows.mean_abs_inventory_clips.mean() / baseline.mean_abs_inventory_clips.mean()),
                **kwargs,
            )["C6"],
            "C7 with a maker fee of 1 bps instead of 0": net.mean() - rows.traded_notional_usd.mean() / CAPITAL_USD,
            "breakeven_maker_fee_bps": net.mean() * CAPITAL_USD / rows.traded_notional_usd.mean(),
        },
    }


def claims(replays: Replays) -> Json:
    old, new = committed_csv(PUBLISHED, OPTIMISTIC), committed_csv(CORRECTED, OPTIMISTIC)
    holdout = committed_csv(CORRECTED, "results/market/holdout_daily.csv").query("fill_model == 'optimistic'")
    cells = {c: committed_json(c, "results/market/breakeven_frontier.json")["n_frontier_cells"] for c in (PUBLISHED, CORRECTED)}

    def pick(table: pd.DataFrame, strategy: str) -> pd.DataFrame:
        return table[table.strategy == strategy]

    out: Json = {}
    for name in (M4, M3):
        out[f"{name[:2]} front of queue, {PUBLISHED}"] = {"label": "failed"} | claim(
            pick(old, name), pick(old, B0), baseline=pick(old, B3), trials=cells[PUBLISHED],
            other_trials=2 * old.strategy.nunique(),
            next_net=daily(replays.of("published", name, "holdout")).mean(),
            max_ratio=replays.of("published", name)["print_max_ratio"].max(),
        ) | {
            "corrected_bps_day": daily(pick(new, name)).mean(),
            "corrected_holdout_bps_day": daily(pick(holdout, name)).mean(),
        }
    out[f"M5 front of queue, {CORRECTED}"] = {"label": "held"} | claim(
        pick(new, M5), pick(new, B0), baseline=pick(new, B3), trials=cells[CORRECTED],
        other_trials=2 * new.strategy.nunique(), next_net=daily(pick(holdout, M5)).mean(), max_ratio=None,
    )
    return out


def new_data(replays: Replays) -> Json:
    """The published engine on the 32 holdout days: does more data expose the error?"""
    out: Json = {"rule": "all 32 days of holdout_dates() at c413237, fixed in PLAN.md before any replay"}
    rival = replays.of("published", B0, "holdout")
    for strategy in STUDIED:
        rows, true = replays.of("published", strategy, "holdout"), replays.of("corrected", strategy, "holdout")
        out[strategy[:2]] = {
            "published_engine": summary(rows),
            "corrected_engine": summary(true),
            "published_engine_on_the_study_days": summary(replays.of("published", strategy)),
            "published_engine_by_symbol": rows.groupby("symbol").net_pnl_bps_day.mean().to_dict(),
            "corrected_engine_by_symbol": true.groupby("symbol").net_pnl_bps_day.mean().to_dict(),
            "corrected_engine_by_symbol_on_the_study_days": (
                replays.of("corrected", strategy).groupby("symbol").net_pnl_bps_day.mean().to_dict()
            ),
        }
        if strategy != M1:
            exposure = rows.mean_abs_inventory_clips.mean() / rival.mean_abs_inventory_clips.mean()
            out[strategy[:2]]["exploratory_battery_on_these_days"] = run_battery(
                daily(rows),
                n_trials=1,
                rival=daily(rival) * exposure,
                max_fill_over_volume=rows.print_max_ratio.max(),
                not_applicable={"C7": "no cost is charged but the closing trade", "C8": "these are the new days"},
            )
    out["daily_bps_M4_published_engine"] = daily(replays.of("published", M4, "holdout")).to_dict()
    return out
