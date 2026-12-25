"""Every headline of microstructure-alpha-lab's README that says a strategy or method earns, improves or beats something.

Quotes are checked against the README at the commit that published Study F. Study G came later and is the control case.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4] / "microstructure-alpha-lab"
PUBLISHED, CURRENT = "251bf58", "38d4672"

# quote at PUBLISHED, status, quote at CURRENT that decides it (or None), what the evidence is
ROWS = [
    (
        "`1.0bp`: **+125.1 bps** (`t=+2.75`)",
        "failed",
        "`1.0bp`: **-2,774 bps** (`t=-1.16`)",
        "Same protocol on 292 unused days, test fixed in advance.",
    ),
    ("`1.7bp`: **+102.0 bps** (`t=+2.28`)", "failed", "`1.7bp`: **-6,783 bps** (`t=-2.58`)", "Same replication."),
    ("`2.0bp`: **+92.2 bps** (`t=+2.07`)", "failed", "`2.0bp`: **-8,502 bps** (`t=-3.11`)", "Same replication."),
    ("**12/16** pooled BH-FDR pass", "failed", "**0/16** cells pass", "Same replication."),
    (
        "Beats daily Batch Ridge on **6/6** regime-asset holdouts",
        "weaker",
        "(`+0.14–0.63%` calm, `t = +0.4 / +1.3 / +2.9`)",
        "Lower error on all six, but two of the three calm ones are within noise. Same days, no unused sample.",
    ),
    (
        "BTC lead dominates ETH/SOL across regimes (`HAC t = +3.03 to +6.35`)",
        "weaker",
        "calm BTC is not (`t = +1.26`)",
        "The text was narrowed to ETH and SOL. Same days, no unused sample.",
    ),
    (
        "Beats `naive` & `inventory` on all 6 holdouts",
        "untested",
        "Beats `naive` & `inventory` on all 6 holdouts",
        "Still true with the corrected code on the same six days. Every variant loses money.",
    ),
    (
        "ETH/SOL Pareto cuts loss `62–80%`",
        "untested",
        "ETH/SOL Pareto cuts loss `61–80%`",
        "Corrected code, same six days.",
    ),
    (
        "`16.9% -> 11.4%`",
        "untested",
        "`16.9% -> 11.4%`",
        "Fills taken while a cancel is in flight. Corrected code, same six days.",
    ),
    (
        "Front-of-queue flips net positive at `-0.2` VIP9 rebate on BTC",
        "untested",
        "Front-of-queue flips net positive at `-0.2` VIP9 rebate on BTC",
        "Corrected code, same six days, and an assumed place in the queue.",
    ),
    (
        "**+37.6 bps** (`+7.3`) | **+48.8 bps** (`+9.5`)",
        "untested",
        "**+37.6 bps** (`+7.3`) | **+48.8 bps** (`+9.5`)",
        "Order-book depth beyond the first level improves the forecast. Same four days.",
    ),
    (
        "`$0` hedge cost beats `2 bps` BTC taker hedging (`+$11.2k`, `t = +6.95` vol)",
        "untested",
        "`$0` hedge cost beats `2 bps` BTC taker hedging (`+$10.9k`, `t = +7.79` vol)",
        "Corrected code, same six days. Both variants lose money.",
    ),
]


def readme(commit: str) -> str:
    command = ["git", "-C", str(REPO), "show", f"{commit}:README.md"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def census() -> list[dict[str, str | None]]:
    before, after = readme(PUBLISHED), readme(CURRENT)
    rows = []
    for quote, status, later, evidence in ROWS:
        if quote not in before or (later is not None and later not in after):
            raise ValueError(f"quote not found: {quote}")
        rows.append(
            {
                "quote": quote,
                "commit": PUBLISHED,
                "file": "README.md",
                "status": status,
                "later_evidence": f"{evidence} README at {CURRENT}: {later}",
            }
        )
    return rows
