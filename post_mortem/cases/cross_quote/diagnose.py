"""What v2 does wrong: the fixes one at a time, the fee grid, the premium itself and v2's trades."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from study import BPS, FLOWS, Study, by_month, day, replaced, summary

DEVELOPMENT = ("2024-03-01", "2025-03-01")
LATER = ("2025-03-01", "2026-11-30")
PERIODS = {"development": DEVELOPMENT, "later": LATER}
HOUR = 12  # bars
HORIZON = 72 * HOUR  # v2's longest holding horizon


# ---------------------------------------------------------------- PR 8, one correction at a time
def corrections(study: Study, fixed: SimpleNamespace) -> dict[str, dict[str, dict[str, float]]]:
    """v2 with the published or corrected persistence estimate, inside the published or corrected position loop."""
    published = study.src
    result = {}
    for name, persistence, loop in (
        ("published", published, published),
        ("persistence_only", fixed, published),
        ("time_stop_only", published, fixed),
        ("both", fixed, fixed),
    ):
        study.src = loop
        with replaced(loop.strategy, "estimate_causal_ou_params", persistence.strategy.estimate_causal_ou_params):
            target = study.v2_signals()["target_position"]
        study.src = published
        result[name] = {period: summary(study.account(target, *dates)) for period, dates in PERIODS.items()}
    return result


# ---------------------------------------------------------------- the fee as a perturbation
def fee_grid(study: Study, fees: np.ndarray) -> pd.DataFrame:
    """Twelve-month net return at each fee: v2, v2's trades at 1 bp repriced, and the baseline."""
    trades_at_one = study.v2_signals()["target_position"]
    baseline = study.baseline()
    rows = []
    for fee in fees:
        charge = {"fee_bps_per_leg": round(float(fee), 4)}
        v2 = summary(study.account(study.v2_signals(costs=charge)["target_position"], *DEVELOPMENT, **charge))
        rows.append(
            {
                "fee": charge["fee_bps_per_leg"],
                "v2": v2["net"],
                "v2_entries": v2["entries"],
                "v2_turnover": v2["turnover"],
                "v2_same_trades": summary(study.account(trades_at_one, *DEVELOPMENT, **charge))["net"],
                "baseline": summary(study.account(baseline, *DEVELOPMENT, **charge))["net"],
            }
        )
    return pd.DataFrame(rows)


def fee_noise(grid: pd.DataFrame, low: float, high: float) -> dict[str, float]:
    """Spread of the 12-month results over a window of fees."""
    window = grid[(grid["fee"] >= low - 1e-9) & (grid["fee"] <= high + 1e-9)]
    return {
        "fees": len(window),
        "v2_min": window["v2"].min(),
        "v2_median": window["v2"].median(),
        "v2_max": window["v2"].max(),
        "share_of_fees_with_v2_above_zero": float((window["v2"] > 0).mean()),
        "share_of_fees_with_v2_above_baseline": float((window["v2"] > window["baseline"]).mean()),
        "steps_where_a_higher_fee_pays_more_v2": int((window["v2"].diff() > 0).sum()),
        "steps_where_a_higher_fee_pays_more_baseline": int((window["baseline"].diff() > 0).sum()),
        "steps": len(window) - 1,
        "sd_of_v2": float(window["v2"].std(ddof=1)),
        "rank_of_v2_at_1bp_from_the_top": int((window["v2"] > window.loc[(window["fee"] - 1.0).abs().idxmin(), "v2"]).sum() + 1),
    }


def extra_trades(grid: pd.DataFrame, fee: float) -> dict[str, float]:
    """What v2 gains or loses, at a fee below 1 bp, on the trades that only the lower threshold lets in."""
    low, one = (grid.loc[(grid["fee"] - f).abs().idxmin()] for f in (fee, 1.0))
    count = low["v2_entries"] - one["v2_entries"]
    return {
        "fee": fee,
        "v2": low["v2"],
        "trades_of_1bp_at_this_fee": low["v2_same_trades"],
        "extra_entries": count,
        "net_of_extra_trades": low["v2"] - low["v2_same_trades"],
        "net_per_extra_entry": (low["v2"] - low["v2_same_trades"]) / count,
        # One unit of the pair pays the fee on two legs. Both numbers were in the README.
        "same_trades_from_return_and_turnover_at_1bp": one["v2"] + 2 * (1.0 - fee) * one["v2_turnover"],
    }


# ---------------------------------------------------------------- the premium
def _closed(now: np.ndarray, later: np.ndarray) -> float:
    """Share of a gap from zero that closes on average over the horizon (regression through the origin)."""
    return float(1.0 - now @ later / (now @ now))


def _closed_interval(now: np.ndarray, later: np.ndarray, block: int = 10, samples: int = 5000) -> list[float]:
    """95% interval of `_closed` from a circular block bootstrap of days."""
    n = now.size
    starts = np.random.default_rng(0).integers(0, n, (samples, -(-n // block)))
    rows = ((starts[:, :, None] + np.arange(block)) % n).reshape(samples, -1)[:, :n]
    ratios = 1.0 - (now[rows] * later[rows]).sum(axis=1) / (now[rows] ** 2).sum(axis=1)
    return [float(q) for q in np.quantile(ratios, [0.025, 0.975])]


def premium(study: Study) -> dict[str, dict[str, object]]:
    """Size, persistence and funding of the BTC premium in each period, next to what v2 assumes."""
    parts = study.decomposition()
    index = parts.index
    ou = study.src.strategy.estimate_causal_ou_params
    fx = ou(parts["fx_hat"], bar_minutes=5.0, cfg=study.strategy_cfg)
    rates = study.funding
    funding = (rates["BTCUSDC_funding"] - rates["BTCUSDT_funding"]).dropna() * BPS
    carry = study.funding_difference() * BPS
    # Funding actually paid over the next 72 hours, against nine times the latest settlement
    paid = funding.reindex(index).fillna(0.0).cumsum()
    realised_carry = paid.shift(-HORIZON) - paid
    series = {"premium": parts["p_raw"] * BPS, "stablecoin": parts["fx_hat"] * BPS, "btc_basis": parts["basis_smooth"] * BPS}

    result = {}
    for period, (start, end) in PERIODS.items():
        inside = (index > day(start)) & (index <= day(end))
        midnight = inside & (index.hour == 0) & (index.minute == 0)
        settled = funding[(funding.index > day(start)) & (funding.index <= day(end))]
        row: dict[str, object] = {}
        for name, values in series.items():
            now, later = values[midnight].to_numpy(), values.shift(-HORIZON)[midnight].to_numpy()
            both = np.isfinite(now) & np.isfinite(later)
            week_mean = values.rolling(7 * 24 * HOUR).mean()
            gap, gap_later = (values - week_mean)[midnight].to_numpy(), (values.shift(-HORIZON) - week_mean)[midnight].to_numpy()
            gap_ok = np.isfinite(gap) & np.isfinite(gap_later)
            row[name] = {
                "mean_bps": values[inside].mean(),
                "sd_bps": values[inside].std(),
                "sd_of_72h_change_bps": (values.shift(-HORIZON) - values)[midnight].std(),
                "daily_autocorrelation": values[midnight].autocorr(1),
                "gap_to_zero_closed_in_72h": _closed(now[both], later[both]),
                "gap_to_zero_closed_in_72h_ci95": _closed_interval(now[both], later[both]),
                "gap_to_7day_mean_closed_in_72h": _closed(gap[gap_ok], gap_later[gap_ok]),
            }
        assumed = fx["reversion_fraction"][inside]
        ok = midnight & realised_carry.notna().to_numpy()
        predicted = 9.0 * carry[ok].to_numpy()
        row |= {
            "share_of_bars_beyond_10bps": float((series["premium"][inside].abs() > 10).mean()),
            "v2_assumed_reversion_of_stablecoin_gap": {
                "p05": assumed.quantile(0.05),
                "median": assumed.median(),
                "p95": assumed.quantile(0.95),
                "median_horizon_hours": fx["horizon_bars"][inside].median() / HOUR,
                "share_of_bars_at_the_persistence_cap": float((fx["ou_phi"][inside] >= study.strategy_cfg.ou_phi_max).mean()),
            },
            "funding_difference_per_settlement": {
                "mean_bps": settled.mean(),
                "sd_bps": settled.std(),
                "autocorrelation_1": settled.autocorr(1),
                "autocorrelation_9": settled.autocorr(9),
                "paid_over_72h_per_unit_extrapolated": float(predicted @ realised_carry[ok].to_numpy() / (predicted @ predicted)),
            },
            "round_trip_cost_bps": 2 * study.cost()[inside].mean(),
            "depeg_gate_bars": int(study.regimes()["depeg_flag"][inside].sum()),
        }
        result[period] = row
    return result


# ---------------------------------------------------------------- v2's own trades
def trades(study: Study, log: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """One row per trade in bps: what v2 expected when it gave the order, and what it got."""
    parts, cfg = study.decomposition(), study.strategy_cfg
    ou = study.src.strategy.estimate_causal_ou_params
    expected = pd.DataFrame(
        {
            "stablecoin": parts["fx_hat"] * ou(parts["fx_hat"], bar_minutes=5.0, cfg=cfg)["reversion_fraction"] * BPS,
            "basis": parts["basis_smooth"] * ou(parts["basis_smooth"], bar_minutes=5.0, cfg=cfg)["reversion_fraction"] * BPS,
            "carry": signals["carry_edge_bps"],
        }
    ).shift(study.backtest_cfg.execution_delay_bars)
    spot = parts["fx_spot"].fillna(parts["fx_hat"])
    moves = pd.DataFrame({"stablecoin": spot.diff(), "basis": (parts["p_raw"] - spot).diff()}).loc[log.index]

    side = np.sign(log["pos_exec"])
    opened = (side != 0) & (side != side.shift(1, fill_value=0.0))
    trade = opened.cumsum()
    held = log["pos_held"]
    first = opened.to_numpy()
    size = log["pos_exec"][first].to_numpy()
    table = pd.DataFrame(
        {
            "size": np.abs(size),
            "expected_stablecoin": size * expected["stablecoin"].loc[log.index][first].to_numpy(),
            "expected_basis": size * expected["basis"].loc[log.index][first].to_numpy(),
            "expected_carry": size * expected["carry"].loc[log.index][first].to_numpy(),
        },
        index=log.index[first],
    )
    flows = pd.DataFrame(
        {
            "realised_stablecoin": -held * moves["stablecoin"] * BPS,
            "realised_basis": -held * moves["basis"] * BPS,
            **{name.removesuffix("_pnl"): log[name] * BPS for name in FLOWS},
            "hours_held": (held != 0.0) / HOUR,
        }
    ).groupby(trade.to_numpy()).sum()
    flows = flows[flows.index > 0].set_index(table.index)
    return table.join(flows)


def trade_summary(table: pd.DataFrame) -> dict[str, float]:
    net = table["net"]
    return {
        "trades": len(table),
        "share_of_winning_trades": float((net > 0).mean()),
        "t_of_net_per_trade": float(net.mean() / net.std(ddof=1) * np.sqrt(len(net))),
        **{f"mean_{name}": float(value) for name, value in table.mean().items()},
    }


def per_trade_bridge(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """Change of the mean net per trade between two periods, by source. The parts add up."""
    change = {name: after[f"mean_{name}"] - before[f"mean_{name}"] for name in ("realised_stablecoin", "realised_basis", "gross", "funding", "costs", "net")}
    return {
        "before": before["mean_net"],
        "stablecoin": change["realised_stablecoin"],
        "btc_basis": change["realised_basis"],
        "second_order": change["gross"] - change["realised_stablecoin"] - change["realised_basis"],
        "funding": change["funding"],
        "costs": -change["costs"],
        "after": after["mean_net"],
    }


def monthly(log: pd.DataFrame) -> pd.DataFrame:
    """Gross, funding, costs and net per month in bps, with the number of entries."""
    table = by_month(log[FLOWS]) * BPS
    side = np.sign(log["pos_exec"])
    table["entries"] = by_month(((side != 0) & (side != side.shift(1, fill_value=0.0))).astype(int))
    return table

