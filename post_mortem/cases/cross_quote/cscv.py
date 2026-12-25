"""Probability of backtest overfitting by combinatorially symmetric cross-validation.

Bailey, Borwein, Lopez de Prado and Zhu (2017), "The probability of backtest overfitting", Journal of
Computational Finance 20(4). The sample is cut into S equal blocks. Each choice of S/2 blocks is a training
half and the other blocks its test half. The PBO is the share of splits where the configuration with the best
training Sharpe ratio ranks at or below the median of the test half.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import rankdata


def _sharpes(sums: NDArray[np.float64], squares: NDArray[np.float64], days: int) -> NDArray[np.float64]:
    mean = sums / days
    variance = squares / days - mean**2
    # A configuration that never trades has no variance and earns nothing: a Sharpe ratio of zero
    return np.divide(mean, np.sqrt(np.maximum(variance, 0.0)), out=np.zeros_like(mean), where=variance > 1e-18)


def probability_of_overfitting(returns: ArrayLike, blocks: int = 16) -> dict[str, float]:
    """PBO of a days x configurations matrix. The oldest days that do not fill a block are left out."""
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2 or blocks % 2 or x.shape[0] < 2 * blocks:
        raise ValueError("expected days x configurations and an even number of blocks")
    size = x.shape[0] // blocks
    parts = x[x.shape[0] - size * blocks :].reshape(blocks, size, x.shape[1])
    sums, squares = parts.sum(axis=1), (parts**2).sum(axis=1)

    splits = list(combinations(range(blocks), blocks // 2))
    train = np.zeros((len(splits), blocks))
    train[np.arange(len(splits))[:, None], splits] = 1.0
    half = size * blocks // 2
    inside = _sharpes(train @ sums, train @ squares, half)
    outside = _sharpes((1 - train) @ sums, (1 - train) @ squares, half)

    best = inside.argmax(axis=1)
    rows = np.arange(len(splits))
    rank = rankdata(outside, axis=1)[rows, best] / (x.shape[1] + 1)
    slope = np.polyfit(inside[rows, best], outside[rows, best], 1)[0]
    return {
        "pbo": float(np.mean(rank <= 0.5)),
        "splits": len(splits),
        "blocks": blocks,
        "days_per_block": size,
        "median_test_rank_of_selected": float(np.median(rank)),
        "share_of_splits_where_selected_loses_in_test": float(np.mean(outside[rows, best] < 0.0)),
        "mean_daily_sharpe_of_selected_in_training": float(inside[rows, best].mean()),
        "mean_daily_sharpe_of_selected_in_test": float(outside[rows, best].mean()),
        "slope_test_on_training_sharpe": float(slope),
    }
