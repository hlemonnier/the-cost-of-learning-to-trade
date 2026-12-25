"""Every claim in the README that a strategy or method earns, improves or beats something, with its later fate."""

from __future__ import annotations

from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
from typing import Any

import pandas as pd

import repo
from diagnose import DEVELOPMENT, LATER
from study import Study, summary


def later_scenarios(study: Study, fixed: SimpleNamespace) -> dict[str, Any]:
    """The variants of the published tables on the 21 later months, with the published code."""
    baseline = study.baseline()
    result: dict[str, Any] = {"v2": {}, "baseline": {}}
    for fee in study.config["sensitivity"]["fee_bps_per_leg_grid"]:
        charge = {"fee_bps_per_leg": fee}
        target = study.v2_signals(costs=charge)["target_position"]
        for bars in study.config["sensitivity"]["latency_bars_grid"]:
            log = study.account(target, *LATER, **charge, execution_delay_bars=bars)
            result["v2"][f"fee {fee:g}, delay {5 * bars} min"] = summary(log)
        result["baseline"][f"fee {fee:g}, delay 5 min"] = summary(study.account(baseline, *LATER, **charge))

    gated = study.src.strategy.build_naive_signals(
        study.decomposition()["p_raw"], entry_bps=10.0, exit_bps=0.0, depeg_flag=study.regimes()["depeg_flag"]
    )["target_position"]
    alarms = study.regimes()["depeg_flag"]
    result["baseline_with_depeg_gate"] = summary(study.account(gated, *LATER))
    result["days_with_a_depeg_alarm"] = sorted({str(t.date()) for t in alarms.index[alarms]})
    result["largest_stablecoin_deviation_bps"] = float(study.decomposition()["fx_spot"].abs().max() * 1e4)

    # PR 8 made the self-excitation fits faster and kept every value
    cfg = replace(study.regime_cfg, enable_ingarch=True, enable_hawkes=True)
    frame = fixed.regimes.build_regime_frame(study.decomposition(), cfg=cfg, bar_freq=study.freq)
    excited = study.src.strategy.build_strategy_signals(
        study.decomposition(),
        frame,
        one_way_cost_bps=study.cost(),
        funding_diff_8h=study.funding_difference(),
        bar_freq=study.freq,
        cfg=replace(study.strategy_cfg, use_depeg_gate=True, use_regime_gate=True, use_self_exciting_gate=True),
    )["target_position"]
    result["self_exciting"] = {"development": summary(study.account(excited, *DEVELOPMENT)), "later": summary(study.account(excited, *LATER))}
    return result


def _quoted(sha: str, quote: str) -> dict[str, str]:
    """The quote, after checking that the README of that commit prints it."""
    if quote not in repo.show(sha, "README.md"):
        raise ValueError(f"not in the README at {sha}: {quote}")
    return {"quote": quote, "commit": sha, "file": "README.md"}


def _tables(sha: str, dataset: str) -> pd.DataFrame:
    return pd.read_csv(StringIO(repo.show(sha, f"reports/tables/{dataset}/ablation_metrics.csv"))).set_index("variant")


def rows(first: str, audited: str, fixed: str, facts: dict[str, Any]) -> list[dict[str, Any]]:
    """`facts` holds the measured later evidence. Statuses follow the rule written in each row."""
    later, tail = facts["later_scenarios"], facts["tail"]
    v2, base = later["v2"]["fee 1, delay 5 min"], later["baseline"]["fee 1, delay 5 min"]
    corrected = facts["corrections"]["both"]["development"]
    episodes = {
        sha: {name: _tables(sha, f"binance_{name}_2024_1m")[["cum_return_bps", "max_drawdown_bps"]] for name in ("march_vol", "yen_unwind")}
        for sha in (audited, fixed)
    }

    def episode(name: str) -> str:
        cells = [episodes[sha][name].loc["05_upgraded_v2"] for sha in (audited, fixed)]
        return (
            f"No unused sample. On the same days v2 returned {cells[0].iloc[0]:+.2f} bps with the published code and {cells[1].iloc[0]:+.2f} with the corrected code."
        )

    def fees(key: str, rule: str = "v2") -> str:
        return f"{later[rule][key]['net']:+.1f} bps ({later[rule][key]['entries']} entries)"

    holdout = pd.read_csv(StringIO(repo.show(fixed, "reports/tables/holdout/fixed_rules.csv")))
    usual = holdout["window"].eq("holdout") & holdout["rule"].eq("naive_2leg") & holdout["fee_bps_per_leg"].eq(1.0) & holdout["execution_delay_bars"].eq(1)
    other_pairs = ", ".join(f"{row.pair} {row.net_return_bps:+.1f}" for row in holdout[usual].itertuples() if row.pair not in ("BTC", "book"))
    walk = facts["walk_forward_later"]
    excited = later["self_exciting"]
    table = [
        (audited, "Adding it to the baseline reduced maximum drawdown from 1,381.69 to 76.03 bps.", "untested",
         f"One six-day episode. In the 21 later months the gate raised an alarm on {', '.join(later['days_with_a_depeg_alarm']) or 'no day'}; the baseline earned "
         f"{base['net']:+.1f} bps without the gate and {later['baseline_with_depeg_gate']['net']:+.1f} with it. No depeg of the size of March 2023 came."),
        (audited, "The **97.6%** reduction to 32.72 bps compares the baseline with **all of v2**.", "untested",
         f"Same six-day episode, no later depeg. The corrected code gives {_tables('ac01379', 'bybit_svb_depeg_2023_1m').loc['05_upgraded_v2', 'max_drawdown_bps']:.2f} (commit ac01379)."),
        (audited, "v2 reduced maximum drawdown from 53.47 to 46.77 bps", "failed",
         f"Corrected code, same months: v2 {corrected['max_drawdown']:.1f}. Later months: v2 {v2['max_drawdown']:.1f}, baseline {base['max_drawdown']:.1f}."),
        (audited, "| **Full two-leg strategy (`05_upgraded_v2`)** | **+12.28** |", "failed",
         f"Corrected code, same months: {corrected['net']:+.2f}. Later months, published code: {v2['net']:+.1f}."),
        (audited, "v2 returned +61.27 bps over nine test months versus +32.38 bps for the baseline", "failed" if walk["v2_net"] < min(0.0, walk["baseline_net"]) else "weaker",
         f"Same procedure and published code over the 21 later months: {walk['v2_net']:+.1f} against {walk['baseline_net']:+.1f} for the baseline."),
        (audited, "(statistically significant tail-risk reduction)", "failed",
         f"At equal average exposure and with the corrected estimator the difference is {tail['delta_es95_at_equal_exposure']['corrected_estimator']:+.3f} bps, in favour of the baseline."),
        (audited, "The full strategy improved funding by 67.3 bps", "held",
         f"Later months: v2 {v2['funding']:+.1f}, baseline {base['funding']:+.1f}. It did not pay for v2's costs."),
        (audited, "Adding INGARCH/Hawkes to v2 (`06`) raised net return to +16.09 bps", "weaker" if excited["later"]["net"] > v2["net"] else "failed",
         f"Gain over v2: {excited['development']['net'] - facts['corrections']['published']['development']['net']:+.1f} bps in the 12 months, "
         f"{excited['later']['net'] - v2['net']:+.1f} later. The variant itself lost: {excited['later']['net']:+.1f}."),
        (audited, "| Baseline (`01`) | +20.49 |", "weaker",
         f"{base['net']:+.1f} bps over 21 months, t = {facts['baseline_later']['t']:.2f}. On the other pairs, from the committed table: {other_pairs}."),
        (audited, "| Binance, volatility shock (March 2024) | −2.97 | +3.94 | −27.31 | −13.06 |", "untested", episode("march_vol")),
        (audited, "| Binance, yen carry unwind (August 2024) | −35.45 | −4.69 | −54.03 | −23.32 |", "untested", episode("yen_unwind")),
        (audited, "| 2.0 | +43.5 | +12.5 | +9.9 | +1.0 | −142.6 | 15 |", "failed" if later["v2"]["fee 2, delay 5 min"]["net"] < 0 else "held",
         f"Later months at 2 bp: v2 {fees('fee 2, delay 5 min')}, baseline {fees('fee 2, delay 5 min', 'baseline')}."),
        (first, "`upgraded_v2` **automatically halts (`0` trades, `0.0 bps`)** while `naive_2leg` bleeds `-461.0 bps`",
         "held" if later["v2"]["fee 4, delay 5 min"]["net"] > later["baseline"]["fee 4, delay 5 min"]["net"] else "failed",
         f"Later months at 4 bp: v2 {fees('fee 4, delay 5 min')}, baseline {fees('fee 4, delay 5 min', 'baseline')}."),
        (first, "`upgraded_v2` earns `+242.7 bps` (`0m` delay, Ann. Sharpe `+1.16`, $p = 0.021$)",
         "failed" if later["v2"]["fee 0, delay 0 min"]["net"] <= 0 else "weaker",
         f"Later 21 months without fee or delay: v2 {fees('fee 0, delay 0 min')}. With the five-minute delay: {fees('fee 0, delay 5 min')}, baseline {fees('fee 0, delay 5 min', 'baseline')}."),
        (fixed, "Calibrated edge earned 106.6 bps on an equal-weight book of BTC, ETH, SOL and BNB over the same months.", "held",
         "Published together with its test on unused months. The book was the secondary criterion. The primary one, BTC, failed. About half of the gain came in October 2025."),
    ]
    return [{**_quoted(sha, quote), "status": status, "later_evidence": evidence} for sha, quote, status, evidence in table]
