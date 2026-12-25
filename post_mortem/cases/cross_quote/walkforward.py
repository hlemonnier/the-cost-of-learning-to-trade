"""The repository's own purged walk-forward, with the account and grid logs that it does not return."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from study import Study, daily, replaced

GRID_SIZE = 36
ACCOUNT_COLUMNS = ["pos_held", "pos_exec", "turnover", "gross_pnl", "funding_pnl", "costs", "net_pnl"]


def run(src: SimpleNamespace, dataset: Path, n_boot: int = 2, **costs: float) -> dict[str, object]:
    """Tables of `run_purged_walkforward`, plus the daily net of each grid configuration and both accounts.

    `costs` changes the backtest settings that the rules see and pay.
    """
    study = Study(src, dataset)
    grid_daily: list[pd.Series] = []
    accounts: list[pd.DataFrame] = []
    engine = "build_trade_log" if hasattr(src.evaluation, "build_trade_log") else "run_tradeable_backtest"
    simulate = getattr(src.evaluation, engine)

    def recording(*args, **kwargs):
        result = simulate(*args, **kwargs)
        log = result if isinstance(result, pd.DataFrame) else result[0]
        if len(grid_daily) < GRID_SIZE:
            grid_daily.append(daily(log["net_pnl"]))
        else:
            accounts.append(log[ACCOUNT_COLUMNS].copy())
        return result

    section = study.config["walkforward"]
    with replaced(src.evaluation, engine, recording):
        tables = src.evaluation.run_purged_walkforward(
            study.prices,
            funding=study.funding,
            decomp_cfg=study.decomp_cfg,
            regime_cfg=study.regime_cfg,
            strategy_cfg=study.strategy_cfg,
            backtest_cfg=replace(study.backtest_cfg, **costs),
            grid_spec=section["grid"],
            min_train_months=section["min_train_months"],
            embargo_hours=section["embargo_hours"],
            min_train_trades=section["min_train_trades"],
            bar_freq=study.freq,
            n_boot=n_boot,
        )
    return {
        "summary": tables["stitched_summary"].set_index("strategy"),
        "folds": tables["fold_metrics"],
        "bootstrap": tables["bootstrap"].set_index("comparison"),
        "returns": tables["stitched_returns"],
        "grid_daily": pd.concat(grid_daily, axis=1),
        # Later commits run one account per strategy. The first publication only cut a full-sample log.
        "accounts": dict(zip(("v2", "baseline"), accounts, strict=False)),
    }
