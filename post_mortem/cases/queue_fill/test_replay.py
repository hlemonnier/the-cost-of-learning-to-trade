"""The volume count behind check C1, against a direct loop. Run with `python -m pytest`."""

from types import SimpleNamespace

import numpy as np

from replay import conservation, eligible_volume, ratio_bins


def test_eligible_volume_matches_a_direct_loop() -> None:
    rng = np.random.default_rng(3)
    n = 400
    tape = SimpleNamespace(
        trade_ts_ms=np.sort(rng.integers(0, 150, n)),
        trade_px=rng.integers(98, 103, n).astype(float),
        trade_qty=rng.exponential(1.0, n),
        trade_side=rng.choice([-1, 1], n),
    )
    orders = {
        "ts_ms": rng.integers(0, 150, 80),
        "side": rng.choice([-1, 1], 80),
        "price": rng.integers(98, 103, 80).astype(float),
    }
    until = orders["ts_ms"] + rng.integers(0, 20, 80)
    first, total = eligible_volume(tape, orders, until)
    for i, (ts, side, price) in enumerate(zip(*orders.values())):
        hits = [
            tape.trade_qty[j] * price
            for j in range(n)
            if ts <= tape.trade_ts_ms[j] <= until[i]
            and tape.trade_side[j] == -side
            and (tape.trade_px[j] <= price if side > 0 else tape.trade_px[j] >= price)
        ]
        assert np.isclose(first[i], hits[0] if hits else 0.0)
        assert np.isclose(total[i], sum(hits))


def test_conservation_and_bins_on_three_fills() -> None:
    table = {
        "fill_usd": np.array([10.0, 10.0, 10.0]),
        "edge_usd": np.array([1.0, 2.0, 4.0]),
        "print_usd": np.array([20.0, 2.0, 0.0]),
        "same_ms_usd": np.array([20.0, 10.0, 0.0]),
        "step_usd": np.array([20.0, 40.0, 0.0]),
    }
    out = conservation(table)
    assert (out["print_fills_above"], out["print_fills_without"], out["print_max_ratio"]) == (2, 1, 5.0)
    assert (out["print_excess_usd"], out["same_ms_excess_usd"], out["step_excess_usd"]) == (18.0, 10.0, 10.0)
    assert np.isclose(out["capped_usd"], 12.0) and np.isclose(out["capped_edge_usd"], 1.0 + 2.0 * 0.2)
    assert [b["fills"] for b in ratio_bins(table)] == [1, 0, 1, 0, 0, 0, 0, 1]
