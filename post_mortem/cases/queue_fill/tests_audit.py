"""Apply check C1 to the repository's own hand-written tapes, then run the same test file on an engine.

Usage: python tests_audit.py <repository tree>, prints JSON

Every `run_replay` call inside the tests is recorded without changing it. For each passive fill the size is compared
with the print that caused it, and the file is run as a whole with pytest.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

FILE = "tests/test_market_microstructure.py"
HAND_WRITTEN = ("test_latency_pickoff_queue_bounds_and_gtx_post_only", "test_l2_queue_depth_level2_behavior")


def audit(tree: Path) -> dict[str, Any]:
    sys.path[:0] = [str(tree / "src"), str(tree / "tests")]
    import test_market_microstructure as suite

    original, fills = suite.run_replay, []

    def recorded(index: Any, strategy: Any, config: Any = None, **options: Any) -> Any:
        result = original(index, strategy, config, **options)
        tape = index.tape
        for fill in result.fills:
            prints = tape.trade_qty[(tape.trade_ts_ms == fill.ts_ms) & (tape.trade_side == -fill.side)]
            fills.append(
                {
                    "test": name,
                    "strategy": strategy.name,
                    "fill_model": result.config.fill_model,
                    "print_coins": float(prints.sum()),
                    "filled_coins": fill.qty,
                    "ratio": fill.qty / float(prints.sum()),
                }
            )
        return result

    suite.run_replay = recorded
    for name in HAND_WRITTEN:
        getattr(suite, name)()  # raises if an assertion fails
    synthetic = suite.make_synthetic_tape(900, seed=202, toxic_regime_prob=0.30)  # as in test_cpp_parity.py
    usd = synthetic.trade_px * synthetic.trade_qty
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", FILE],
        cwd=tree, env={"PYTHONPATH": "src", "PATH": "/usr/bin"}, capture_output=True, text=True,
    )
    return {
        "hand_written_fills": fills,
        "synthetic_tape": {"median_print_usd": float(np.median(usd)), "share_of_prints_below_one_clip": float(np.mean(usd < 1e4))},
        "pytest": run.stdout.strip().splitlines()[-1], "exit_code": run.returncode,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()), indent=1))
