"""Single break in the mean of a monthly series, and its date (Andrews 1993; Bai 1997; Hansen 2000 bootstrap)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
DRAWS = 5_000


def _f_statistics(y: Floats, trim: int) -> tuple[Floats, NDArray[np.int_]]:
    """F statistic of a mean shift before each candidate month, for one series per row of `y`."""
    n = y.shape[1]
    splits = np.arange(trim, n - trim + 1)
    centred = y - y.mean(axis=1, keepdims=True)
    before = np.cumsum(centred, axis=1)[:, splits - 1]
    explained = before**2 * n / (splits * (n - splits))
    residual = (centred**2).sum(axis=1, keepdims=True) - explained
    return explained / (residual / (n - 2)), splits


def _block_index(rng: np.random.Generator, first: int, last: int, block: int) -> NDArray[np.int_]:
    """Circular block resampling of the rows first..last-1."""
    size = last - first
    starts = rng.integers(0, size, -(-size // block))
    return first + ((starts[:, None] + np.arange(block)).ravel()[:size] % size)


def mean_break(y: Floats, months: NDArray[np.str_], seed: int = 0) -> dict[str, object]:
    """sup-F test (15% trimming), p-value from a block wild bootstrap, 95% interval of the date from a block bootstrap.

    Blocks are n^(1/3) months long. The date bootstrap resamples residuals within each regime, so it lets the
    variance differ between them.
    """
    rng = np.random.default_rng(seed)
    n = y.size
    trim, block = int(0.15 * n), max(1, round(n ** (1 / 3)))
    stats, splits = _f_statistics(y[None, :], trim)
    best = int(stats[0].argmax())
    split = int(splits[best])
    fitted = np.where(np.arange(n) < split, y[:split].mean(), y[split:].mean())
    errors = y - fitted

    multipliers = np.repeat(rng.standard_normal((DRAWS, -(-n // block))), block, axis=1)[:, :n]
    null = _f_statistics(errors * multipliers, trim)[0].max(axis=1)
    moved = np.empty(DRAWS, dtype=int)
    for i in range(DRAWS):
        index = np.concatenate([_block_index(rng, 0, split, block), _block_index(rng, split, n, block)])
        moved[i] = splits[_f_statistics((fitted + errors[index])[None, :], trim)[0][0].argmax()]
    low, high = np.quantile(moved, [0.025, 0.975], method="nearest")
    return {
        "first_month_of_new_regime": str(months[split]), "ci95": [str(months[low]), str(months[min(high, n - 1)])],
        "sup_f": float(stats[0, best]), "p_bootstrap": float((1 + (null >= stats[0, best]).sum()) / (1 + DRAWS)),
        "mean_before": float(y[:split].mean()), "mean_after": float(y[split:].mean()),
        "months": n, "block_months": block,
    }


def monthly(dates: NDArray[np.str_], daily: Floats, how: str = "sum") -> tuple[NDArray[np.str_], Floats]:
    """Sum or mean of a daily series per calendar month."""
    months, index = np.unique(dates.astype("U7"), return_inverse=True)
    total = np.bincount(index, weights=daily)
    return months, total if how == "sum" else total / np.bincount(index)
