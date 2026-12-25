"""Rebuild results/study_g.json: the battery on Study G, the SOL rebound rule that held on unused data.

Usage: python run.py <clone of microstructure-alpha-lab at 38d4672> <raw archive dir>
Needs the clone's own environment, and LOB_FORGE_BINANCE_BASE_URL if data.binance.vision is blocked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import battery  # noqa: E402

MINUTES_PER_DAY = 1_440


def main(tree: Path, raw: Path) -> None:
    sys.path.insert(0, str(tree / "scripts"))
    import run_rebound_study as study

    committed = json.loads((tree / "docs/rebound_study.json").read_text())
    archives = study.Archives(raw)

    def series(period: tuple[str, str], trigger: study.Trigger) -> dict[str, np.ndarray]:
        first = str(np.datetime64(period[0]) - 1) if period[0] == study.TEST[0] else period[0]
        bars = study.read_bars(archives.fetch(study.period_keys("klines", study.SYMBOL, first[:8] + "01", period[1], "1m")))
        signals = study.signal_bars(bars, trigger)
        decisions = bars.ts_ms[signals] + study.MINUTE_MS
        inside = (decisions >= study.epoch_ms(period[0])) & (
            decisions < study.epoch_ms(period[1]) + study.DAY_MS
        )
        gross = study.bar_returns(bars, signals)[inside]
        # Constant long: the bps of holding SOL from each day's first open to the next one.
        starts = np.arange(study.epoch_ms(period[0]), study.epoch_ms(period[1]) + 1, study.DAY_MS)
        index = np.searchsorted(bars.ts_ms, starts)
        opens = np.append(bars.open[np.minimum(index, bars.open.size - 1)], bars.close[-1])
        return {
            "gross": gross,
            "decisions": decisions[inside],
            "hold": (opens[1:] / opens[:-1] - 1) * 1e4,
        }

    triggers = {t.name: t for t in study.TRIGGERS}
    rule = triggers[committed["development"]["selected_rule"]]
    dev = series(study.DEV, rule)
    test = series(study.TEST, rule)
    fee = 2 * study.FEE_BPS
    net = study.daily_pnl(dev["decisions"], dev["gross"] - fee, study.DEV)
    later = study.daily_pnl(test["decisions"], test["gross"] - fee, study.TEST)
    exposure = dev["gross"].size * study.HOLD_MINUTES / (net.size * MINUTES_PER_DAY)

    published = committed["development"]["grid"][rule.name]
    mine = study.score(dev["decisions"], dev["gross"] - fee, study.DEV)
    if any(abs(mine[k] - published[k]) > 1e-9 for k in published):
        raise ValueError(f"development result not reproduced: {mine} against {published}")
    # The nearest unused stretch has fewer days than the development sample, so C8 takes all of it.
    checks = battery.run_battery(
        net,
        n_trials=len(study.TRIGGERS),
        net_double_cost=float((dev["gross"] - 2 * fee).sum()),
        rival=dev["hold"] * exposure,
        next_data_net=float(later.sum()),
        not_applicable={"C1": "the rule only takes liquidity"},
    )
    report = {
        "claim": {"rule": rule.name, "period": list(study.DEV), "trials": len(study.TRIGGERS), **mine},
        "later": {"period": list(study.TEST), **study.score(test["decisions"], test["gross"] - fee, study.TEST)},
        "later_on_real_trades": {
            k: committed["test"]["main"]["cells"]["delay_1s_size_10k_fee_5.0"][k]
            for k in ("trades", "net_bps_per_trade", "daily_t")
        },
        "days": {"development": int(net.size), "later": int(later.size)},
        "average_exposure": exposure,
        "rival_net_bps": float((dev["hold"] * exposure).sum()),
        "net_bps": float(net.sum()),
        "input": archives.summary(),
        "battery": checks,
    }
    (ROOT / "results/study_g.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
