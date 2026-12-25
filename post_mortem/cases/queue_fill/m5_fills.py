"""Check C1 on M5, the control: replay it with recorded fills on the 32 study days.

Usage: python -I m5_fills.py <corrected tree with switches.patch> <cache dir> <dates.json> <symbol> <out.csv>

Refits M5 on the six training days, compares it with the committed model, then compares each day's profit with the
committed one before it looks at the fills.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import ENGINES, Row, Study, conservation, fill_table, write  # noqa: E402

M5 = "M5_FillEdge"


def main(tree: Path, cache: Path, dates: list[str], symbol: str, out: str) -> None:
    study = Study(tree, cache)
    from trade_learning.market import fill_edge

    committed = json.loads((tree / "results/market/multi_regime_summary.json").read_text())
    train = committed["splits"]["train"]
    head = study.models[symbol][1]
    indices = [study.replay.build_replay_index(study.tape(symbol, d), 1_000) for d in train]
    btc = None if symbol == "BTCUSDT" else [study.tape("BTCUSDT", d) for d in train]
    model = fill_edge.fit_fill_edge_model(indices, head, fill_model="optimistic", btc_train_tapes=btc)
    published = committed["fill_edge_models"][symbol]["optimistic"]
    if not np.allclose(model.coef, list(published["coef"].values()), rtol=1e-6, atol=1e-9):
        raise ValueError(f"{symbol}: the refitted M5 is not the committed one")
    model = model.with_min_edge(published["min_edge_bps"])

    rows: list[Row] = []
    for date in dates:
        index = study.replay.build_replay_index(study.tape(symbol, date), 1_000)
        lead = None if symbol == "BTCUSDT" else study.tape("BTCUSDT", date)
        design = fill_edge.build_fill_edge_design(index, head.build_features(index, btc_tape=lead))
        schedule = fill_edge.build_m5_reservation_schedule(index, model, design)
        for engine in ("corrected", "cap_only"):
            os.environ["QF_VOLUME_CAP"], os.environ["QF_QUOTE_CROSS"] = ENGINES[engine]
            config = study.replay.ReplayConfig(latency_ms=50, fill_model="optimistic")
            result = study.frontier.run_reservation_schedule(index, schedule, config, record_fills=True)
            rows.append(
                {
                    "symbol": symbol,
                    "date": date,
                    "engine": engine,
                    "strategy": M5,
                    "net_pnl_usd": result.net_pnl_usd,
                    "net_pnl_bps_day": result.net_pnl_bps_day,
                    "traded_notional_usd": result.traded_notional_usd,
                }
                | conservation(fill_table(result, index))
            )
    write(out, rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), sys.argv[4], sys.argv[5])
