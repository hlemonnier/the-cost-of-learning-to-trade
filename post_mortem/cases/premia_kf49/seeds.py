"""The two synthetic headline claims on ten market seeds that the repository never used.

The repository used seeds 20260101-20260103, 100-104, 1-19 and 20261030. The rules and the generator are unchanged.
"""

from __future__ import annotations

import json
import time

import numpy as np

import simulate  # noqa: F401  (puts the repository on the path)
from benchmarks.synthetic import generate_synthetic_scenario
from premia_lab.backtest import run_backtest
from premia_lab.metrics import summarize_backtest

SEEDS = tuple(range(200, 210))
SCENARIOS = ("pure_null", "crisis_high_cost")
POLICIES = ("legacy_n0", "premia_v2_full")
FIELDS = ("net_sharpe", "ann_cost_bps", "mean_gross_exposure", "max_drawdown_pct", "gross_sharpe")
PATH = simulate.OUT / "fresh_seeds.json"


def main() -> None:
    rows = json.loads(PATH.read_text()) if PATH.exists() else {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            missing = [p for p in POLICIES if f"{scenario} {p} {seed}" not in rows]
            if not missing:
                continue
            clock = time.process_time()
            panel = generate_synthetic_scenario(scenario, days=2520, stocks=100, seed=seed)
            for policy in missing:
                run = run_backtest(panel.returns, panel.characteristics, panel.costs, simulate.FACTORIES[policy](), 252,
                                   market_returns=panel.market_returns)
                scores = summarize_backtest(run)
                rows[f"{scenario} {policy} {seed}"] = {f: scores[f] for f in FIELDS}
            PATH.write_text(json.dumps(rows))
            print(scenario, seed, f"{time.process_time() - clock:.0f} s", flush=True)


def summary() -> dict[str, object]:
    rows = json.loads(PATH.read_text())
    out: dict[str, object] = {"seeds": list(SEEDS)}
    for scenario in SCENARIOS:
        table = {p: {f: np.array([rows[f"{scenario} {p} {s}"][f] for s in SEEDS]) for f in FIELDS} for p in POLICIES}
        old, new = (table[p] for p in POLICIES)
        gain = new["net_sharpe"] - old["net_sharpe"]
        fees = old["ann_cost_bps"].mean() / new["ann_cost_bps"].mean()
        size = old["mean_gross_exposure"].mean() / new["mean_gross_exposure"].mean()
        out[scenario] = {
            **{p: {f: float(v.mean()) for f, v in t.items()} for p, t in table.items()},
            "net_sharpe_gain": {"mean": float(gain.mean()), "standard_error": float(gain.std(ddof=1) / len(gain) ** 0.5),
                                "seeds_with_a_gain": int((gain > 0).sum())},
            "fee_reduction": {"raw": float(fees), "smaller_book": float(size), "per_unit_of_exposure": float(fees / size)},
        }
    return out


if __name__ == "__main__":
    main()
