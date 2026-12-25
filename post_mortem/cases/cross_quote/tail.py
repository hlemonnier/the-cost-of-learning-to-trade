"""The claim that v2 has smaller tail losses: how much is exposure, how much is the estimator, what is left."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from study import BPS

BAR_MINUTES = 5.0


def _es_deltas(v2: pd.Series, baseline: pd.Series, published: SimpleNamespace, fixed: SimpleNamespace) -> dict[str, float]:
    """ES95 of v2 minus ES95 of the baseline in bps per bar. Positive means that v2 loses less."""
    return {
        name: (src.stats.expected_shortfall(v2.to_numpy()) - src.stats.expected_shortfall(baseline.to_numpy())) * BPS
        for name, src in (("published_estimator", published), ("corrected_estimator", fixed))
    }


def decompose(v2: pd.DataFrame, baseline: pd.DataFrame, published: SimpleNamespace, fixed: SimpleNamespace, n_boot: int) -> dict[str, object]:
    """Both ES95 estimators, against the baseline as published and scaled to v2's average absolute position."""
    scale = v2["pos_held"].abs().mean() / baseline["pos_held"].abs().mean()
    a, b = v2["net_pnl"], baseline["net_pnl"]
    raw, equal = _es_deltas(a, b, published, fixed), _es_deltas(a, b * scale, published, fixed)
    result: dict[str, object] = {
        "v2_mean_abs_position": v2["pos_held"].abs().mean(),
        "baseline_mean_abs_position": baseline["pos_held"].abs().mean(),
        "scale_applied_to_baseline": scale,
        "v2_share_of_bars_in_market": float((v2["pos_held"] != 0).mean()),
        "baseline_share_of_bars_in_market": float((baseline["pos_held"] != 0).mean()),
        "delta_es95_as_traded": raw,
        "delta_es95_at_equal_exposure": equal,
        "parts_of_published": {
            "published": raw["published_estimator"],
            "exposure": raw["published_estimator"] - equal["published_estimator"],
            "estimator": equal["published_estimator"] - equal["corrected_estimator"],
            "left_at_equal_exposure_with_corrected_estimator": equal["corrected_estimator"],
        },
        "parts_in_the_other_order": {
            "estimator_first": raw["published_estimator"] - raw["corrected_estimator"],
            "exposure_second": raw["corrected_estimator"] - equal["corrected_estimator"],
            "left": equal["corrected_estimator"],
        },
    }
    if n_boot:
        year = 365.25 * 24 * 60 / BAR_MINUTES
        old = published.stats.stationary_block_bootstrap_delta
        block = fixed.evaluation._bootstrap_block_bars(len(a), BAR_MINUTES, fixed.strategy.StrategyConfig())
        new = fixed.stats.stationary_block_bootstrap_deltas(
            a, {"as_traded": b, "equal_exposure": b * scale}, periods_per_year=year, n_boot=n_boot, avg_block_len=block, seed=42
        )
        result["ci95"] = {
            "as_traded_published_estimator_and_blocks": _interval(old(a, b, periods_per_year=year, n_boot=n_boot, seed=42)),
            "equal_exposure_published_estimator_and_blocks": _interval(old(a, b * scale, periods_per_year=year, n_boot=n_boot, seed=42)),
            "as_traded_corrected_estimator_and_blocks": _interval(new["as_traded"]),
            "equal_exposure_corrected_estimator_and_blocks": _interval(new["equal_exposure"]),
            "corrected_block_bars": block,
        }
    return result


def _interval(delta: dict[str, float]) -> list[float]:
    return [delta["delta_es95_ci_low_bps"], delta["delta_es95_ci_high_bps"]]
