"""One market panel under the code of one commit: signals, accounts and daily series."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

PAIRS = ("BTC", "ETH", "SOL", "BNB")
FLOWS = ["gross_pnl", "funding_pnl", "costs", "net_pnl"]
BPS = 1e4


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


class Study:
    """Every method uses the repository's own functions, from the commit held in `src`."""

    def __init__(self, src: SimpleNamespace, dataset: Path) -> None:
        self.src = src
        data = src.pipeline.load_dataset(dataset)
        self.prices, self.funding, self.freq = data["prices"], data["funding"], data["bar_freq"]
        self.config = src.pipeline.load_config(src.path / "configs/config.yaml")
        self.decomp_cfg, regime_cfg, self.strategy_cfg, self.backtest_cfg = src.pipeline._extract_configs(self.config)
        self.regime_cfg = replace(regime_cfg, enable_ingarch=False, enable_hawkes=False)

    @cache
    def decomposition(self, asset: str = "BTC") -> pd.DataFrame:
        cfg = replace(self.decomp_cfg, target_asset=asset, proxy_assets=tuple(a for a in PAIRS if a != asset))
        return self.src.decomposition.decompose_premium(self.prices, cfg=cfg, bar_freq=self.freq)

    @cache
    def regimes(self, asset: str = "BTC") -> pd.DataFrame:
        return self.src.regimes.build_regime_frame(self.decomposition(asset), cfg=self.regime_cfg, bar_freq=self.freq)

    def backtest_config(self, asset: str = "BTC", **changes: float):
        return replace(self.backtest_cfg, target_asset=asset, **changes)

    @cache
    def cost(self, asset: str = "BTC", **changes: float) -> pd.Series:
        """One-way cost in bps for one unit of the pair."""
        return self.src.backtest.compute_portfolio_one_way_cost_bps(self.prices, self.backtest_config(asset, **changes))

    @cache
    def funding_difference(self, asset: str = "BTC") -> pd.Series:
        return self.src.backtest.compute_funding_differential(self.prices.index, self.funding, self.backtest_config(asset))[1]

    def v2_signals(self, asset: str = "BTC", costs: dict[str, float] | None = None, **settings: float) -> pd.DataFrame:
        """v2's full signal table. `costs` changes what the rule believes it pays."""
        return self.src.strategy.build_strategy_signals(
            self.decomposition(asset),
            self.regimes(asset),
            one_way_cost_bps=self.cost(asset, **(costs or {})),
            funding_diff_8h=self.funding_difference(asset),
            bar_freq=self.freq,
            cfg=replace(self.strategy_cfg, use_depeg_gate=True, use_regime_gate=True, use_self_exciting_gate=False, **settings),
        )

    def baseline(self, asset: str = "BTC") -> pd.Series:
        cfg = self.backtest_cfg
        return self.src.strategy.build_naive_signals(
            self.decomposition(asset)["p_raw"], entry_bps=cfg.naive_entry_bps, exit_bps=cfg.naive_exit_bps
        )["target_position"]

    def calibrated_edge(self, asset: str = "BTC", costs: dict[str, float] | None = None) -> pd.Series:
        """The control rule of PR 8. It exists only in the later commit."""
        cfg = self.src.pipeline._build_dataclass(self.src.strategy.CalibratedEdgeConfig, self.config["calibrated_edge"])
        return self.src.strategy.build_calibrated_edge_signals(
            self.decomposition(asset),
            self.regimes(asset),
            one_way_cost_bps=self.cost(asset, **(costs or {})),
            funding_diff_8h=self.funding_difference(asset),
            bar_freq=self.freq,
            cfg=cfg,
        )["target_position"]

    def account(self, target: pd.Series, start: str, end: str, asset: str = "BTC", scale: float = 1.0, **changes: float) -> pd.DataFrame:
        """Bar log of an account that is flat until `start` and stops at `end` (exclusive days, UTC)."""
        index = self.prices.index
        inside = (index > day(start)) & (index <= day(end))
        log, _, _ = self.src.backtest.run_tradeable_backtest(
            self.prices,
            target.where(inside, 0.0) * scale,
            usdc_usdt_rate=self.decomposition(asset)["usdc_usdt_rate"],
            cfg=self.backtest_config(asset, **changes),
            funding=self.funding,
            one_way_cost_bps=self.cost(asset, **changes),
            bar_freq=self.freq,
        )
        return log.loc[inside]


@contextmanager
def replaced(module, name: str, value):
    """Swap one function of a module, to put a single correction into the published code."""
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def daily(net: pd.Series) -> pd.Series:
    """Compounded return per UTC day in bps. The bar that closes at midnight belongs to the day before."""
    days = (net.index - pd.Timedelta(1, "ns")).floor("D")
    return ((1.0 + net).groupby(days).prod() - 1.0) * BPS


def by_month(values: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Sum of bar values per calendar month, in the unit of the input."""
    months = (values.index - pd.Timedelta(1, "ns")).strftime("%Y-%m")
    return values.groupby(months).sum()


def entries(log: pd.DataFrame) -> int:
    side = np.sign(log["pos_exec"].to_numpy())
    return int(np.sum((side != 0) & (side != np.concatenate([[0.0], side[:-1]]))))


def summary(log: pd.DataFrame) -> dict[str, float]:
    """Totals of an account in bps. The net return compounds; gross, funding and costs are sums."""
    net = log["net_pnl"].to_numpy()
    equity = np.concatenate([[1.0], np.cumprod(1.0 + net)])
    totals = log[["gross_pnl", "funding_pnl", "costs"]].sum() * BPS
    return {
        "net": (equity[-1] - 1.0) * BPS,
        "gross": totals["gross_pnl"],
        "funding": totals["funding_pnl"],
        "costs": totals["costs"],
        "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1.0).min() * BPS),
        "entries": entries(log),
        "turnover": log["turnover"].sum(),
        "mean_abs_position": log["pos_held"].abs().mean(),
        "share_of_bars_in_market": float((log["pos_held"] != 0.0).mean()),
    }
