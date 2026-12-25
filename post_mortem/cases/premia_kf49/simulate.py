"""Daily ledgers of the published policies, with the repository's own code at the claim commit.

Each ledger is saved once to `work/premia_kf49/ledgers/<panel>__<policy>__<variant>.npz` and holds, per scored day:
gross and net return, cost, turnover, gross exposure at the previous close (which earned the return) and market return.

A variant is a cost multiple with optional flags in front, for example `late_jones_1x`:

    late         every input of the policy is one trading day older, holdings and costs are current
    late5        the same with five trading days
    features     only the characteristics are one day older, and the premia are estimated again on them
    jones        costs follow Jones (2002) until 2000, see jones.py; the policy sees them and trades less
    joneshalf    half of `jones`
    aum500       impact of a 500 million dollar account (US equities only)
"""

from __future__ import annotations

import one_thread  # noqa: F401  (before numpy)
import dataclasses
import inspect
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from jones import one_way_cost

ROOT = Path(__file__).resolve().parents[2]
PREMIA_LAB = ROOT.parents[1] / "premia-lab"
REPO = ROOT / "work" / "premia_aa2c2b0"
OUT = ROOT / "work" / "premia_kf49"
LEDGERS = OUT / "ledgers"
if not REPO.exists():
    subprocess.run(["git", "clone", "-q", str(PREMIA_LAB), str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "checkout", "-q", "aa2c2b0"], check=True)
sys.path[:0] = [str(REPO), str(REPO / "src")]

from benchmarks import baselines, data_loader, features  # noqa: E402
from benchmarks.data_loader import MarketPanel  # noqa: E402
from premia_lab import PremiaPolicy  # noqa: E402
from premia_lab.backtest import run_backtest  # noqa: E402

LAST_DAY = "2026-10-30"  # last day served by both Ken French files on 2026-12-25; books of kf49_next open in 2020


class Late:
    """The published policy, except that every input it uses is `days` trading days older.

    At close t it solves the problem it would have solved at close t - days, from the holdings and costs of close t.
    """

    def __init__(self, policy: Any, days: int) -> None:
        self.policy, self.days = policy, days
        self.rebalance = self._premia if isinstance(policy, PremiaPolicy) else self._baseline

    def forecast(self, returns: np.ndarray, characteristics: np.ndarray) -> Any:
        made = self.policy.forecast(returns, characteristics)
        return np.vstack([made[: self.days], made[: -self.days]]) if isinstance(made, np.ndarray) else made

    def _premia(self, step_idx: int, bundle: Any, returns: np.ndarray, chars: np.ndarray, held: np.ndarray,
                costs: np.ndarray) -> np.ndarray:
        d = self.days
        return self.policy.rebalance(step_idx - d, bundle, returns[:-d], chars[:-d], held, costs)

    def _baseline(self, held: np.ndarray, expected: np.ndarray, returns: np.ndarray, chars: np.ndarray,
                  costs: np.ndarray) -> np.ndarray:
        return self.policy.rebalance(held, expected, returns[: -self.days], chars[: -self.days], costs)


FACTORIES: dict[str, Callable[[], Any]] = {
    "premia_v2_full": lambda: PremiaPolicy.from_preset("premia_v2_full"),
    "premia_v3_impact_aware": lambda: PremiaPolicy.from_preset("premia_v3_impact_aware"),
    "legacy_n0": baselines.make_legacy_n0_baseline,
    "rank_ls": baselines.RankLongShortBaseline,
    "equal_weight": baselines.EqualWeightMarketBaseline,
}


def kf49_panel(first: str, last: str, scored_from: str) -> MarketPanel:
    """Any window of the Ken French file, without the industries that miss a day in it."""
    cache = OUT / "49_Industry_Portfolios_daily.npz"
    if not cache.exists():
        dates, names, values = data_loader._parse_ken_french_first_table(
            data_loader._download_bytes(data_loader.KF_IND49_URL))
        np.savez_compressed(cache, dates=dates, names=names, values=values)
    with np.load(cache) as file:
        dates, names, values = file["dates"], file["names"], file["values"]
    window = (dates >= first) & (dates <= last)
    dates, values = dates[window], values[window]
    complete = np.isfinite(values).all(axis=0)
    returns = values[:, complete]
    return MarketPanel(name="kf49_industries", dates=dates, tickers=list(names[complete]), returns=returns, factors={},
                       rf=np.zeros(len(dates)), market_returns=returns.mean(axis=1), splits={"dev": (scored_from, last)})


def us_panel(first_year: int, last: str) -> MarketPanel:
    """The repository's loader on another window. Its first year is written in the source as "2009-01-01"."""
    source = inspect.getsource(data_loader.load_us_equities_panel).replace("2009-01-01", f"{first_year}-01-01")
    scope = dict(vars(data_loader))
    exec(compile(source, "load_us_equities_panel", "exec"), scope)
    panel = scope["load_us_equities_panel"](cache_dir=OUT / f"us_{first_year}_{last}", end_date=last,
                                            start_date=f"{first_year - 1}-12-26")
    return dataclasses.replace(panel, splits={"dev": (f"{first_year + 1}-01-01", last)})


PANELS: dict[str, Callable[[], MarketPanel]] = {
    "kf49": data_loader.load_kf49_panel,
    "kf49_early": lambda: kf49_panel("1974-01-01", "1996-01-02", "1975-01-01"),
    "kf49_back": lambda: kf49_panel("1926-07-01", "1974-12-31", "1927-07-01"),
    "kf49_next": lambda: kf49_panel("1974-01-01", LAST_DAY, "2020-01-01"),
    "us": data_loader.load_us_equities_panel,
    "us_back": lambda: us_panel(2004, "2008-12-31"),
    "us_next": lambda: us_panel(2009, LAST_DAY),
}

_PLAIN = [(p, v) for p in ("premia_v2_full", "legacy_n0", "rank_ls") for v in ("1x", "2x", "3x")]
JOBS: dict[str, list[tuple[str, str]]] = {
    "kf49": [("premia_v2_full", v) for v in ("1x", "2x", "late_1x", "features_1x", "late5_1x")]
            + [("rank_ls", "1x"), ("rank_ls", "late_1x"), ("equal_weight", "1x"), ("legacy_n0", "1x")],
    "kf49_early": [("premia_v2_full", v) for v in ("jones_1x", "late_jones_1x", "joneshalf_1x", "3x", "4x", "6x")],
    "kf49_next": [("premia_v2_full", v) for v in ("1x", "2x", "3x")] + [("legacy_n0", "1x"), ("rank_ls", "1x")],
    "kf49_back": [("premia_v2_full", "1x"), ("premia_v2_full", "late_1x")],
    "us": _PLAIN + [("equal_weight", "1x")] + [(p, v) for p in ("premia_v2_full", "premia_v3_impact_aware")
                                              for v in ("aum500_1x", "aum1000_1x")],
    "us_back": _PLAIN,
    "us_next": _PLAIN,
}


def costs_of(panel: MarketPanel) -> np.ndarray:
    build = features.estimate_kf49_costs if panel.name == "kf49_industries" else features.estimate_equity_costs
    return build(panel)


def jones_multiple(panel: MarketPanel, costs: np.ndarray, *, totals_only: bool = False) -> np.ndarray:
    """Per day, the factor that lifts the year's median cost to the published estimate (1 after 2000)."""
    years = panel.dates.astype("U4").astype(int)
    medians = {y: np.median(costs[years == y]) for y in np.unique(years)}
    target = one_way_cost(years, totals_only=totals_only)
    return np.where(np.isfinite(target), target / np.array([medians[y] for y in years]), 1.0)


def simulate(name: str) -> None:
    panel = PANELS[name]()
    kf49 = panel.name == "kf49_industries"
    chars = features.build_kf49_features(panel) if kf49 else features.build_equity_features(panel)
    base_costs = costs_of(panel)
    start = max(252, int(np.searchsorted(panel.dates, panel.splits["dev"][0])) - 1)
    print(name, panel.returns.shape, panel.dates[start + 1], panel.dates[-2], flush=True)
    bundles: dict[bool, Any] = {}
    for policy_name, variant in JOBS[name]:
        path = LEDGERS / f"{name}__{policy_name}__{variant}.npz"
        if path.exists():
            continue
        *flags, multiple = variant.split("_")
        lagged = "features" in flags
        x = np.concatenate([chars[:1], chars[:-1]]) if lagged else chars
        costs = base_costs
        if any(f.startswith("jones") for f in flags):
            scale = jones_multiple(panel, base_costs)
            costs = base_costs * np.where(scale == 1.0, 1.0, scale * (0.5 if "joneshalf" in flags else 1.0))[:, None]
        delay = {"late": 1, "late5": 5}
        days_late = next((delay[f] for f in flags if f in delay), 0)
        aum = next((1e6 * float(f[3:]) for f in flags if f.startswith("aum")), 0.0)
        impact = {"aum": aum, "adv": data_loader.compute_causal_adv(panel),
                  "sigma": data_loader.compute_causal_vol(panel)} if aum else {}
        policy = FACTORIES[policy_name]()
        clock = time.process_time()
        if isinstance(policy, PremiaPolicy) and lagged not in bundles:
            bundles[lagged] = policy.forecast(panel.returns, x)
        forecast_seconds = time.process_time() - clock
        bundle = bundles[lagged] if isinstance(policy, PremiaPolicy) else None
        clock = time.process_time()
        run = run_backtest(panel.returns, x, costs, Late(policy, days_late) if days_late else policy, start,
                           cost_multiplier=float(multiple[:-1]), dates=panel.dates, market_returns=panel.market_returns,
                           precomputed_forecast=bundle, **impact)
        replay_seconds = time.process_time() - clock
        np.savez_compressed(path, dates=run.scored_dates, gross=run.gross_returns, net=run.net_returns, cost=run.costs,
                            turnover=run.turnover, exposure=np.abs(run.all_weights).sum(axis=1)[:-1],
                            market=run.market_returns, forecast_seconds=forecast_seconds, replay_seconds=replay_seconds)
        print(f"  {policy_name} {variant}: {forecast_seconds:.0f} + {replay_seconds:.0f} s", flush=True)


if __name__ == "__main__":
    LEDGERS.mkdir(parents=True, exist_ok=True)
    for wanted in sys.argv[1:] or JOBS:
        simulate(wanted)
