"""Public market loaders must not silently replay a different day or instrument."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from trade_learning.market.data import load_binance_um_day, load_tardis_l2_day


@pytest.mark.parametrize("provider", ["binance_um", "tardis_l2"])
@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("symbol", "ETHUSDT"),
        ("date", "2024-02-01"),
        ("source", "different_feed"),
        ("tick_size", 0.01),
        ("quote_grid_ms", 250),
    ],
)
def test_mismatched_day_is_rejected_before_it_reaches_the_replay(
    tmp_path: Path, provider: str, field: str, wrong: object
) -> None:
    binance = provider == "binance_um"
    name = ("" if binance else "binance-futures_") + "BTCUSDT_2024-01-01_g100"
    cache = tmp_path / "parsed" / provider
    cache.mkdir(parents=True)
    metadata = {
        "schema_version": "v1",
        "source": "binance_vision_um" if binance else "tardis_binance-futures_l2",
        "symbol": "BTCUSDT",
        "date": "2024-01-01",
        "tick_size": 0.1,
        "provenance": {"checksum_verified": True, "quote_grid_ms": 100},
    }
    t = np.array([1704067200000, 1704067200100])
    np.savez(
        cache / f"{name}.npz",
        quote_ts_ms=t, bid_px=[100, 100], bid_qty=[2, 1], ask_px=[101, 101], ask_qty=[1, 2],
        trade_ts_ms=t, trade_px=[100, 101], trade_qty=[1, 1], trade_side=[-1, 1],
    )
    path = cache / f"{name}.json"
    path.write_text(json.dumps(metadata))
    load = load_binance_um_day if binance else load_tardis_l2_day
    assert load("BTCUSDT", "2024-01-01", cache_dir=tmp_path).symbol == "BTCUSDT"
    if field == "quote_grid_ms":
        metadata["provenance"][field] = wrong
    else:
        metadata[field] = wrong
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=field):
        load("BTCUSDT", "2024-01-01", cache_dir=tmp_path)
