"""The eight checks of PROTOCOL.md, on a claim's daily net PnL.

Every case script imports this module, so that all claims face the same definitions.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

EULER_GAMMA = 0.5772156649015329
Flag = dict[str, Any]


def _series(values: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite 1-D series of at least two days")
    return x


def newey_west_t(values: ArrayLike, lags: int | None = None) -> tuple[float, float, int]:
    """t statistic, one-sided p-value (Student, n - 1) and lag of the mean, with Bartlett weights."""
    x = _series(values)
    n = x.size
    lag = min(math.floor(4 * (n / 100) ** (2 / 9)), n - 1) if lags is None else lags
    e = x - x.mean()
    variance = e @ e / n
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    if variance <= 0:
        return math.nan, math.nan, lag
    t = float(x.mean() / math.sqrt(variance / n))
    return t, float(stats.t.sf(t, n - 1)), lag


def sharpe(values: ArrayLike, periods_per_year: float = 1.0) -> float:
    x = _series(values)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else math.nan


def deflated_sharpe(values: ArrayLike, n_trials: int) -> float:
    """Bailey and Lopez de Prado (2014), with the variance across trials set to its value under the null."""
    x = _series(values)
    n = x.size
    sr = x.mean() / x.std()
    skew, kurt = stats.skew(x), stats.kurtosis(x, fisher=False)
    sr0 = 0.0
    if n_trials > 1:
        z1, z2 = stats.norm.ppf([1 - 1 / n_trials, 1 - 1 / (n_trials * math.e)])
        sr0 = ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2) / math.sqrt(n - 1)
    spread = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n - 1) / spread))


def best_block_share(values: ArrayLike, blocks: int = 10) -> float:
    """Share of the total earned in the best of `blocks` equal consecutive blocks (inf if the total is not positive)."""
    x = _series(values)
    sums = [part.sum() for part in np.array_split(x, min(blocks, x.size))]
    total = x.sum()
    return float(max(sums) / total) if total > 0 else math.inf


def decay_ratio(values: ArrayLike) -> float:
    """Sharpe ratio of the later half over the earlier half (nan if the earlier half does not earn)."""
    x = _series(values)
    half = x.size // 2
    first, last = sharpe(x[:half]), sharpe(x[half:])
    return last / first if first > 0 else math.nan


def block_bootstrap_mean_ci(
    values: ArrayLike, block: int | None = None, samples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of the mean from a circular block bootstrap, with blocks of about n^(1/3) days."""
    x = _series(values)
    n = x.size
    size = max(1, round(n ** (1 / 3))) if block is None else block
    rng = np.random.default_rng(seed)
    cumulative = np.concatenate([[0.0], np.cumsum(np.concatenate([x, x]))])
    count = math.ceil(n / size)
    sizes = np.full(count, size)
    sizes[-1] = n - size * (count - 1)
    starts = rng.integers(0, n, (samples, count))
    means = (cumulative[starts + sizes] - cumulative[starts]).sum(axis=1) / n
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _timed(check: Callable[[], Flag]) -> Flag:
    start = time.process_time()
    result = check()
    result["cpu_seconds"] = time.process_time() - start
    return result


def run_battery(
    net: ArrayLike,
    *,
    n_trials: int,
    net_double_cost: float | None = None,
    rival: ArrayLike | None = None,
    next_data_net: float | None = None,
    max_fill_over_volume: float | None = None,
    not_applicable: dict[str, str] | None = None,
) -> dict[str, Flag]:
    """Run C1 to C8. `rival` is the simplest rule's daily net PnL, already scaled to the same average exposure."""
    x = _series(net)
    reasons = not_applicable or {}

    def missing(check: str) -> Flag:
        if check not in reasons:
            raise ValueError(f"{check} has no input: pass it, or say why it does not apply")
        return {"flag": None, "reason": reasons[check]}

    def c1() -> Flag:
        if max_fill_over_volume is None:
            return missing("C1")
        return {"flag": max_fill_over_volume > 1 + 1e-9, "max_fill_over_volume": max_fill_over_volume}

    def c2() -> Flag:
        t, p, lag = newey_west_t(x)
        return {"flag": not p <= 0.05, "t": t, "p_one_sided": p, "lags": lag, "days": x.size}

    def c3() -> Flag:
        dsr = deflated_sharpe(x, n_trials)
        return {"flag": dsr < 0.95, "dsr": dsr, "n_trials": n_trials}

    def c4() -> Flag:
        share = best_block_share(x)
        return {"flag": share > 0.5, "best_block_share": share}

    def c5() -> Flag:
        ratio = decay_ratio(x)
        return {"flag": not ratio >= 0.5, "later_over_earlier_sharpe": ratio}

    def c6() -> Flag:
        if rival is None:
            return missing("C6")
        difference = x - _series(rival)
        low, high = block_bootstrap_mean_ci(difference)
        return {"flag": low <= 0, "mean_difference": float(difference.mean()), "ci95": [low, high]}

    def c7() -> Flag:
        if net_double_cost is None:
            return missing("C7")
        return {"flag": net_double_cost <= 0, "net_at_double_cost": net_double_cost}

    def c8() -> Flag:
        if next_data_net is None:
            return missing("C8")
        return {"flag": bool(np.sign(next_data_net) != np.sign(x.sum())), "net_on_next_data": next_data_net}

    checks = {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5, "C6": c6, "C7": c7, "C8": c8}
    return {name: _timed(check) for name, check in checks.items()}
