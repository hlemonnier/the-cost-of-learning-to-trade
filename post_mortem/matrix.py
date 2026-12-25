"""Cross every claim with every check of the frozen battery, and count the claims of the five repositories.

Usage: python matrix.py. Reads results/*.json and results/m5_fills_*.csv, writes results/matrix.json.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CHECKS = [f"C{i}" for i in range(1, 9)]
LABELS = ("failed", "held", "unclear")
STATUSES = ("held", "weaker", "failed", "untested")
# Rows of each census that say that a strategy earns after costs on market data, in the README's own words. Comparisons
# with another strategy, forecast statistics, drawdowns and simulated markets are left out. Sorted by hand.
NET_GAINS = {
    "Queue": (0, 1, 2, 3, 4, 5, 6, 22),
    "Study F": (0, 1, 2, 3, 9),
    "Cross-quote": (3, 4, 7, 8, 11, 13, 14),
    "Industries": (0, 3, 5, 14),
}


def load(name: str) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((ROOT / "results" / f"{name}.json").read_text())
    return result


def m5_fills() -> dict[str, Any]:
    """C1 on M5: the frozen reading, then only the fills that a trade caused."""
    rows = [row for path in sorted((ROOT / "results").glob("m5_fills_*.csv")) for row in csv.DictReader(path.open())]
    report: dict[str, Any] = {}
    for engine in ("corrected", "cap_only"):
        mine = [row for row in rows if row["engine"] == engine]
        without = sum(int(row["same_ms_fills_without"]) for row in mine)
        filled = sum(float(row["traded_notional_usd"]) for row in mine)
        report[engine] = {
            "asset_days": len(mine),
            "fills": sum(int(row["fills"]) for row in mine),
            "fills_above_volume": sum(int(row["same_ms_fills_above"]) for row in mine),
            "fills_without_a_trade": without,
            "share_of_dollars_without_volume": sum(float(row["same_ms_excess_usd"]) for row in mine) / filled,
            "max_fill_over_volume": math.inf if without else max(float(row["same_ms_max_ratio"]) for row in mine),
            "net_bps_day": sum(float(row["net_pnl_bps_day"]) for row in mine) / len(mine),
        }
    return report


def flags(battery: dict[str, Any]) -> dict[str, bool | None]:
    return {check: battery[check]["flag"] for check in CHECKS}


def main() -> None:
    queue, cross, premia = load("queue_fill"), load("cross_quote"), load("premia_kf49")
    study_f, study_g = load("study_f"), load("study_g")
    m5 = m5_fills()
    m5_battery = dict(queue["q5_claims"]["M5 front of queue, c413237"]["battery"])
    m5_battery["C1"] = {"flag": m5["corrected"]["max_fill_over_volume"] > 1 + 1e-9} | m5["corrected"]

    # study, claim, label, battery. Three outcomes are unclear, and no count includes them. The US claim that failed is
    # a ranking, and the battery sees a level. The BTC edge missed a criterion fixed in advance, and still earned later.
    # The baseline earned later too, but nobody had fixed a rule for it.
    claims: list[tuple[str, str, str, dict[str, Any]]] = [
        ("Queue", "M4 at the front of the queue", "failed", queue["q5_claims"]["M4 front of queue, 9bf335c"]["battery"]),
        ("Queue", "M3 at the front of the queue", "failed", queue["q5_claims"]["M3 front of queue, 9bf335c"]["battery"]),
        ("Study F", "Study F, six days", "failed", study_f["battery"]),
        ("Cross-quote", "v2, 12 months", "failed", cross["battery"]["v2_fixed_12_months"]["battery"]),
        ("Cross-quote", "v2, walk-forward", "failed", cross["battery"]["v2_walk_forward_9_months"]["battery"]),
        ("Cross-quote", "Simpler cross-quote rule, BTC", "unclear", cross["battery"]["calibrated_edge_btc_12_months"]["battery"]),
        ("Industries", "49 industries, 51 years", "failed", premia["battery"]["kf49_full_sample"]["checks"]),
        ("Industries", "US stocks, four years", "unclear", premia["battery"]["us_locked_oos"]["checks"]),
        ("Queue", "M5 at the front of the queue", "held", m5_battery),
        ("Study G", "SOL rebound", "held", study_g["battery"]),
        ("Cross-quote", "Simpler cross-quote rule, four coins", "held", cross["battery"]["calibrated_edge_book_12_months"]["battery"]),
        ("Cross-quote", "Fixed threshold, BTC", "unclear", cross["battery"]["baseline_12_months"]["battery"]),
    ]
    rows = [{"study": s, "claim": c, "label": label, **flags(b)} for s, c, label, b in claims]

    def count(label: str, check: str) -> dict[str, int]:
        values = [row[check] for row in rows if row["label"] == label and row[check] is not None]
        return {"flagged": sum(map(bool, values)), "applicable": len(values)}

    by_check = {check: {label: count(label, check) for label in LABELS} for check in CHECKS}
    raised = {
        label: Counter(sum(row[c] is True for c in CHECKS[:7]) for row in rows if row["label"] == label)
        for label in LABELS
    }
    census = {
        "Queue": queue["census"]["rows"],
        "Study F": study_f["census"],
        "Cross-quote": cross["census"],
        "Industries": premia["census"],
    }
    gains = [census[study][i]["status"] for study, rows_ in NET_GAINS.items() for i in rows_]
    counts = {name: {s: sum(r["status"] == s for r in rows_) for s in STATUSES} for name, rows_ in census.items()}
    report = {
        "claims": rows,
        "by_check": by_check,
        "flags_without_new_data": {k: dict(sorted(v.items())) for k, v in raised.items()},
        "m5_fills": m5,
        "check_cpu_seconds": {
            check: max(b[check].get("cpu_seconds", 0.0) for *_, b in claims) for check in CHECKS
        },
        "battery_cpu_seconds_max": max(sum(b[c].get("cpu_seconds", 0.0) for c in CHECKS) for *_, b in claims),
        "census": counts | {"All": {s: sum(c[s] for c in counts.values()) for s in STATUSES}},
        "census_total": sum(len(r) for r in census.values()),
        "census_net_gains": {s: gains.count(s) for s in STATUSES} | {"all": len(gains)},
    }
    (ROOT / "results/matrix.json").write_text(json.dumps(report, indent=1) + "\n")
    for row in rows:
        marks = " ".join({True: "X", False: "-", None: "."}[row[c]] for c in CHECKS)
        print(f"{row['label']:7}{row['study']:12}{row['claim']:32}{marks}")
    print(json.dumps({k: v for k, v in report.items() if k != "claims"}, indent=1))


if __name__ == "__main__":
    main()
