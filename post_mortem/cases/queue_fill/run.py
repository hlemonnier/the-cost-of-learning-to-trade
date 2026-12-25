"""Rebuild results/queue_fill.json from public data and the repository's commits: `python run.py`

Steps that already left their output in `work/` are skipped. From nothing it downloads 25.7 GB, keeps 2 GB of parsed
tapes, and needs about 80 minutes of processor time.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "work"
VENV, CACHE, OUT = WORK / "queue_venv", WORK / "queue_cache", WORK / "queue_out"
PYTHON = str(VENV / "bin/python")
TREES = {"published": WORK / "queue_old", "switches": WORK / "queue_switch"}
sys.path[:0] = [str(HERE), str(ROOT)]


def sh(*command: str | Path, cwd: Path = WORK, **env: str) -> str:
    settings = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"} | env
    return subprocess.run(
        [str(c) for c in command], cwd=cwd, env=settings, check=True, stdout=subprocess.PIPE, text=True
    ).stdout


def every(start: str, count: int, step: int = 1) -> list[str]:
    first = dt.date.fromisoformat(start)
    return [(first + dt.timedelta(days=step * i)).isoformat() for i in range(count)]


# The study's calibration days and 32 OOS days, then holdout_dates() of c413237
CALIBRATION, OOS, HOLDOUT = every("2023-08-08", 8), every("2023-08-16", 32), every("2023-09-17", 32, 6)


def prepare() -> None:
    """Both engines at their commits, built with the repository's own flags."""
    from analysis import CORRECTED, PUBLISHED, REPOSITORY

    if not VENV.exists():
        sh("uv", "venv", "-q", "--python", "3.12", VENV)
        packages = ("numpy==2.5.5", "scipy==1.18.1", "pandas==3.1.2", "matplotlib", "setuptools", "pytest")
        sh("uv", "pip", "install", "-q", "--python", PYTHON, *packages)
    for name, commit in (("published", PUBLISHED), ("switches", CORRECTED)):
        tree = TREES[name]
        if tree.exists():
            continue
        sh("git", "clone", "-q", REPOSITORY, tree)
        sh("git", "checkout", "-q", commit, cwd=tree)
        if name == "switches":
            sh("git", "apply", HERE / "switches.patch", cwd=tree)
        sh(PYTHON, "setup.py", "-q", "build_ext", "--inplace", cwd=tree, TCLT_REQUIRE_CPP="1")


def replay_all() -> None:
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    dates = {"all": CALIBRATION + OOS + HOLDOUT, "oos": OOS, "holdout": HOLDOUT}
    for name, days in dates.items():
        (CACHE / f"{name}.json").write_text(json.dumps(days))
    sh(PYTHON, "-I", HERE / "fetch.py", TREES["switches"], CACHE, CACHE / "all.json")
    for mode, tree in TREES.items():
        for split in ("oos", "holdout"):
            out = OUT / f"{mode}_{split}"
            if not Path(f"{out}_days.csv").exists():
                log = sh(PYTHON, "-I", HERE / "replay.py", mode, tree, CACHE, CACHE / f"{split}.json", out)
                Path(f"{out}.log").write_text(log)


def cost() -> dict[str, Any]:
    """Downloads and processor time, from the logs of the steps above."""
    fetched = [line.split(",") for line in (CACHE / "fetch_log.csv").read_text().split()]
    return {
        "asset_days": len(fetched),
        "download_gb": sum(int(size) for *_, size, _ in fetched) / 1e9,
        "parse_cpu_seconds": sum(float(seconds) for *_, seconds in fetched),
        "replay_cpu_seconds": {log.stem: int(log.read_text().split()[-1]) for log in sorted(OUT.glob("*_*.log"))},
    }


def plain(value: Any) -> Any:
    """Numbers as JSON numbers, with 10 significant digits."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    return float(f"{value:.10g}") if isinstance(value, float) else value


def main() -> None:
    prepare()
    replay_all()
    import analysis
    from census import census

    replays = analysis.Replays(OUT)
    audits = {mode: json.loads(sh(PYTHON, HERE / "tests_audit.py", tree)) for mode, tree in TREES.items()}
    result = {
        "commits": {"first_publication": "49041b9", "published": analysis.PUBLISHED, "corrected": analysis.CORRECTED},
        "reproduction": analysis.reproduction(replays),
        "q1_mechanism": analysis.mechanism(replays),
        "q2_size_response": analysis.size_response(replays),
        "q3_decomposition": analysis.decomposition(replays),
        "q4_why_the_checks_missed_it": {"tests": audits, **analysis.published_hints(replays)},
        "q5_claims": analysis.claims(replays),
        "q5_published_engine_on_new_data": analysis.new_data(replays),
        "census": census(replays),
        "cost": cost(),
    }
    (ROOT / "results/queue_fill.json").write_text(json.dumps(plain(result), indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
