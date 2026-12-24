"""Institutional market-making performance metrics and Newey-West HAC inference.

Implements:
  * Daily PnL statistics in bps/day (on risk capital) and bps/notional (edge/fill).
  * Annualized Sharpe (365d crypto convention) with Lo (2002) GMM Newey-West HAC
    standard errors accounting for serial correlation, skewness, and kurtosis.
  * Sortino ratio, max drawdown (bps), fill rate, turnover, holding time, and
    breakeven maker-fee computation.
  * Paired strategy contrasts with Bartlett-kernel Newey-West HAC standard errors,
    Student-t confidence intervals, and equal-weight calendar-day portfolio
    clustering across multi-asset panels (never falsely treating cross-sectionally
    correlated asset-days as independent samples).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.stats import t as student_t

from .replay import ReplayResult

CRYPTO_DAYS_PER_YEAR = 365.0


def newey_west_mean_var(x: np.ndarray, max_lags: int | None = None) -> float:
    """Bartlett-kernel Newey-West HAC variance of the sample mean ``mean(x)``."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return 0.0
    centered = arr - float(np.mean(arr))
    if max_lags is None:
        lags = min(int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))), max(1, n - 2))
    else:
        lags = min(max(0, int(max_lags)), n - 1)

    gamma0 = float(np.dot(centered, centered)) / n
    long_run = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma_l = float(np.dot(centered[lag:], centered[:-lag])) / n
        long_run += 2.0 * weight * gamma_l

    # Finite-sample degrees-of-freedom adjustment n / (n - 1) and PSD floor
    dof_scale = n / max(n - 1.0, 1.0)
    naive_var = float(np.var(arr, ddof=1)) / n
    hac_var = max(long_run * dof_scale / n, 0.0)
    # Never report negative or numerically collapsed HAC variance when spread > 0
    return max(hac_var, 0.25 * naive_var) if naive_var > 0.0 else 0.0


def newey_west_sharpe_se(
    x: np.ndarray,
    *,
    annualization: float = CRYPTO_DAYS_PER_YEAR,
    max_lags: int | None = None,
) -> tuple[float, float]:
    """Annualized Sharpe ratio and Lo (2002) GMM Newey-West HAC standard error."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 3:
        return 0.0, float("nan")
    mu = float(np.mean(arr))
    centered = arr - mu
    var = float(np.var(arr, ddof=1))
    if var <= 1e-18:
        return 0.0, float("nan")
    sd = float(np.sqrt(var))
    ann_sqrt = float(np.sqrt(annualization))
    sharpe = ann_sqrt * mu / sd

    # GMM moment vector g_t = [r_t - mu, (r_t - mu)^2 - var]
    g = np.column_stack([centered, centered * centered - var])
    if max_lags is None:
        lags = min(int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))), max(1, n - 2))
    else:
        lags = min(max(0, int(max_lags)), n - 1)

    omega = (g.T @ g) / n
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        cov_l = (g[lag:].T @ g[:-lag]) / n
        omega = omega + w * (cov_l + cov_l.T)

    # Delta method gradient of h(mu, var) = sqrt(A) * mu / sqrt(var)
    grad = np.array(
        [ann_sqrt / sd, -0.5 * ann_sqrt * mu / (var * sd)], dtype=np.float64
    )
    dof_scale = n / max(n - 1.0, 1.0)
    sr_var = float(grad @ omega @ grad) * dof_scale / n
    # Fallback floor at standard IID Lo (2002) asymptotic variance if tiny sample
    iid_var = annualization * (1.0 + 0.5 * (mu / sd) ** 2) / n
    sr_se = float(np.sqrt(max(sr_var, 0.25 * iid_var)))
    return sharpe, sr_se


def compute_max_drawdown_bps(daily_pnl_bps: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (positive bps) of cumulative daily PnL."""
    arr = np.asarray(daily_pnl_bps, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    cum = np.concatenate(([0.0], np.cumsum(arr)))
    peaks = np.maximum.accumulate(cum)
    dd = peaks - cum
    return float(np.max(dd))


def compute_sortino(
    daily_pnl_bps: np.ndarray, *, annualization: float = CRYPTO_DAYS_PER_YEAR
) -> float:
    """Annualized Sortino ratio using downside semi-deviation below 0."""
    arr = np.asarray(daily_pnl_bps, dtype=np.float64)
    if len(arr) < 2:
        return 0.0
    downside = np.minimum(arr, 0.0)
    down_rms = float(np.sqrt(np.mean(downside * downside)))
    if down_rms <= 1e-12:
        return float("inf") if float(np.mean(arr)) > 0.0 else 0.0
    return float(np.sqrt(annualization) * float(np.mean(arr)) / down_rms)


@dataclass(frozen=True)
class StrategySummary:
    """Aggregated OOS metrics across a set of chronological replay days."""

    scope: str
    strategy: str
    n_days: int
    mean_net_pnl_bps_day: float
    hac_se_bps_day: float
    ci95_low_bps_day: float
    ci95_high_bps_day: float
    total_net_pnl_bps: float
    net_pnl_bps_notional: float
    spread_capture_bps_notional: float
    markout_bps_notional: float
    residual_inventory_bps_notional: float
    fees_bps_notional: float
    liquidation_bps_notional: float
    breakeven_maker_fee_bps: float
    annualized_sharpe: float
    sharpe_hac_se: float
    annualized_sortino: float
    max_drawdown_bps: float
    mean_daily_turnover_usd: float
    total_maker_fills: int
    total_taker_fills: int
    total_pickoff_fills: int
    mean_fill_rate: float
    mean_abs_inventory_clips: float
    max_abs_inventory_clips: float
    mean_holding_time_s: float
    max_reconciliation_err_bps_day: float
    markout_curve_bps: dict[int, float]


@dataclass(frozen=True)
class PairedContrast:
    """Calendar-day paired comparison (strategy_a - strategy_b) with HAC CI."""

    scope: str
    strategy_a: str
    strategy_b: str
    n_days: int
    mean_diff_bps_day: float
    hac_se_bps_day: float
    ci95_low_bps_day: float
    ci95_high_bps_day: float
    t_stat_hac: float
    p_value_two_sided: float
    win_rate: float
    diff_bps_notional: float
    sharpe_diff: float


def summarize_strategy_results(
    results: Iterable[ReplayResult],
    *,
    scope: str,
    cluster_by_date: bool = False,
) -> StrategySummary:
    """Aggregate ReplayResults into institutional metrics with HAC SEs.

    When ``cluster_by_date=True`` (for multi-asset panels), daily PnL is averaged
    across assets on each calendar date into an equal-weight portfolio before
    computing Sharpe, Sortino, drawdown, and Newey-West HAC standard errors.
    """
    res_list = sorted(results, key=lambda r: (r.date, r.symbol))
    if not res_list:
        raise ValueError("summarize_strategy_results requires at least one result")
    strat_name = res_list[0].strategy

    if cluster_by_date:
        by_date: dict[str, list[ReplayResult]] = defaultdict(list)
        for r in res_list:
            by_date[r.date].append(r)
        dates = sorted(by_date)
        daily_bps = np.array(
            [np.mean([r.net_pnl_bps_day for r in by_date[d]]) for d in dates],
            dtype=np.float64,
        )
        n_days = len(dates)
    else:
        daily_bps = np.array([r.net_pnl_bps_day for r in res_list], dtype=np.float64)
        n_days = len(res_list)

    mean_day = float(np.mean(daily_bps))
    se_day = float(np.sqrt(newey_west_mean_var(daily_bps)))
    crit = float(student_t.ppf(0.975, df=max(n_days - 1, 1))) if n_days > 1 else 0.0
    ci_lo = mean_day - crit * se_day
    ci_hi = mean_day + crit * se_day

    sharpe, sharpe_se = newey_west_sharpe_se(daily_bps)
    sortino = compute_sortino(daily_bps)
    max_dd = compute_max_drawdown_bps(daily_bps)

    tot_notional = float(sum(r.traded_notional_usd for r in res_list))
    not_scale = 1e4 / tot_notional if tot_notional > 0.0 else 0.0

    tot_net_usd = float(sum(r.net_pnl_usd for r in res_list))
    tot_spr_usd = float(sum(r.spread_capture_usd for r in res_list))
    tot_mk_usd = float(sum(r.markout_pnl_usd for r in res_list))
    tot_inv_usd = float(sum(r.residual_inventory_pnl_usd for r in res_list))
    tot_fee_usd = float(sum(r.fees_usd for r in res_list))
    tot_liq_usd = float(sum(r.liquidation_cost_usd for r in res_list))

    # Breakeven maker fee (bps): maker fee at which total net USD PnL equals 0
    maker_not = 0.0
    maker_fees_paid = 0.0
    maker_split_known = True
    for r in res_list:
        if not r.fills and r.maker_fills > 0:
            # Without per-fill records, totals are maker-only if no taker traded.
            maker_split_known = maker_split_known and r.taker_fills == 0
            maker_not += r.traded_notional_usd
            maker_fees_paid += r.fees_usd
        for f in r.fills:
            if f.is_maker:
                maker_not += f.qty * f.price
                maker_fees_paid += f.fee_usd
    pnl_ex_maker_fees = tot_net_usd + maker_fees_paid
    breakeven_mk_bps = 1e4 * pnl_ex_maker_fees / maker_not if maker_not > 0.0 else 0.0
    if not maker_split_known:
        breakeven_mk_bps = float("nan")

    # Filled-size-weighted markout curve across all days
    horizons = res_list[0].config.markout_horizons_ms
    mk_curve: dict[int, float] = {}
    for h in horizons:
        num = 0.0
        den = 0.0
        for r in res_list:
            if r.maker_clips > 0.0:
                num += r.markout_curve_bps[h] * r.maker_clips
                den += r.maker_clips
        mk_curve[h] = num / den if den > 0.0 else 0.0

    tot_sub = sum(r.submitted_sides for r in res_list)
    tot_mk_fills = sum(r.maker_fills for r in res_list)
    tot_mk_clips = sum(r.maker_clips for r in res_list)

    return StrategySummary(
        scope=scope,
        strategy=strat_name,
        n_days=n_days,
        mean_net_pnl_bps_day=mean_day,
        hac_se_bps_day=se_day,
        ci95_low_bps_day=ci_lo,
        ci95_high_bps_day=ci_hi,
        total_net_pnl_bps=float(np.sum(daily_bps)),
        net_pnl_bps_notional=tot_net_usd * not_scale,
        spread_capture_bps_notional=tot_spr_usd * not_scale,
        markout_bps_notional=tot_mk_usd * not_scale,
        residual_inventory_bps_notional=tot_inv_usd * not_scale,
        fees_bps_notional=tot_fee_usd * not_scale,
        liquidation_bps_notional=tot_liq_usd * not_scale,
        breakeven_maker_fee_bps=breakeven_mk_bps,
        annualized_sharpe=sharpe,
        sharpe_hac_se=sharpe_se,
        annualized_sortino=sortino,
        max_drawdown_bps=max_dd,
        mean_daily_turnover_usd=tot_notional / max(len(res_list), 1),
        total_maker_fills=tot_mk_fills,
        total_taker_fills=sum(r.taker_fills for r in res_list),
        total_pickoff_fills=sum(r.latency_pickoff_fills for r in res_list),
        mean_fill_rate=(tot_mk_clips / tot_sub) if tot_sub > 0 else 0.0,
        mean_abs_inventory_clips=float(
            np.mean([r.mean_abs_inventory_clips for r in res_list])
        ),
        max_abs_inventory_clips=max(r.max_abs_inventory_clips for r in res_list),
        mean_holding_time_s=float(np.mean([r.avg_holding_time_s for r in res_list])),
        max_reconciliation_err_bps_day=max(
            abs(r.reconciliation_error_bps_day) for r in res_list
        ),
        markout_curve_bps=mk_curve,
    )


def turnover_edge_split(
    results_a: Iterable[ReplayResult], results_b: Iterable[ReplayResult]
) -> dict[str, float]:
    """Split the mean daily PnL gap ``a - b`` into a turnover and an edge effect.

    Per symbol, with edge ``e`` in bps per traded notional and daily turnover
    ``n`` in multiples of capital::

        e_a n_a - e_b n_b = e_b (n_a - n_b) + (e_a - e_b) n_a

    A strategy that loses money per trade improves its daily PnL just by trading
    less; only the second term says it trades better.
    """
    map_a = {(r.symbol, r.date): r for r in results_a}
    map_b = {(r.symbol, r.date): r for r in results_b}
    if set(map_a) != set(map_b) or not map_a:
        raise ValueError("turnover_edge_split needs the same non-empty (symbol, date) keys")
    turnover = edge = 0.0
    symbols = sorted({sym for sym, _ in map_a})
    for sym in symbols:
        stats = []
        for m in (map_a, map_b):
            rows = [r for (s, _), r in m.items() if s == sym]
            notional = sum(r.traded_notional_usd for r in rows)
            pnl = sum(r.net_pnl_usd for r in rows)
            stats.append(
                (
                    1e4 * pnl / notional if notional > 0.0 else 0.0,
                    notional / sum(r.capital_usd for r in rows),
                )
            )
        (e_a, n_a), (e_b, n_b) = stats
        turnover += e_b * (n_a - n_b) / len(symbols)
        edge += (e_a - e_b) * n_a / len(symbols)
    return {"turnover_effect_bps_day": turnover, "edge_effect_bps_day": edge}


def paired_strategy_contrast(
    results_a: Iterable[ReplayResult],
    results_b: Iterable[ReplayResult],
    *,
    scope: str,
    cluster_by_date: bool = False,
) -> PairedContrast:
    """Paired calendar-day HAC contrast ``strategy_a - strategy_b``."""
    map_a = {(r.symbol, r.date): r for r in results_a}
    map_b = {(r.symbol, r.date): r for r in results_b}
    common_keys = sorted(set(map_a) & set(map_b))
    if not common_keys:
        raise ValueError("No overlapping (symbol, date) pairs for contrast")

    first_a = map_a[common_keys[0]]
    first_b = map_b[common_keys[0]]

    if cluster_by_date:
        by_date_a: dict[str, list[float]] = defaultdict(list)
        by_date_b: dict[str, list[float]] = defaultdict(list)
        for key in common_keys:
            _, dt_str = key
            by_date_a[dt_str].append(map_a[key].net_pnl_bps_day)
            by_date_b[dt_str].append(map_b[key].net_pnl_bps_day)
        dates = sorted(by_date_a)
        arr_a = np.array([np.mean(by_date_a[d]) for d in dates], dtype=np.float64)
        arr_b = np.array([np.mean(by_date_b[d]) for d in dates], dtype=np.float64)
    else:
        arr_a = np.array(
            [map_a[k].net_pnl_bps_day for k in common_keys], dtype=np.float64
        )
        arr_b = np.array(
            [map_b[k].net_pnl_bps_day for k in common_keys], dtype=np.float64
        )

    diff = arr_a - arr_b
    n = len(diff)
    mean_d = float(np.mean(diff))
    se_d = float(np.sqrt(newey_west_mean_var(diff)))
    df = max(n - 1, 1)
    crit = float(student_t.ppf(0.975, df=df)) if n > 1 else 0.0
    t_stat = mean_d / se_d if se_d > 1e-12 else 0.0
    pval = float(2.0 * student_t.sf(abs(t_stat), df=df)) if n > 1 else 1.0

    sr_a, _ = newey_west_sharpe_se(arr_a)
    sr_b, _ = newey_west_sharpe_se(arr_b)

    tot_not_a = sum(map_a[k].traded_notional_usd for k in common_keys)
    tot_not_b = sum(map_b[k].traded_notional_usd for k in common_keys)
    bps_not_a = (
        1e4 * sum(map_a[k].net_pnl_usd for k in common_keys) / tot_not_a
        if tot_not_a > 0.0
        else 0.0
    )
    bps_not_b = (
        1e4 * sum(map_b[k].net_pnl_usd for k in common_keys) / tot_not_b
        if tot_not_b > 0.0
        else 0.0
    )

    return PairedContrast(
        scope=scope,
        strategy_a=first_a.strategy,
        strategy_b=first_b.strategy,
        n_days=n,
        mean_diff_bps_day=mean_d,
        hac_se_bps_day=se_d,
        ci95_low_bps_day=mean_d - crit * se_d,
        ci95_high_bps_day=mean_d + crit * se_d,
        t_stat_hac=t_stat,
        p_value_two_sided=pval,
        win_rate=float(np.mean(diff > 0.0)),
        diff_bps_notional=bps_not_a - bps_not_b,
        sharpe_diff=sr_a - sr_b,
    )
