"""Import the audited repository's `src` package at several commits, side by side in one process."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parents[1] / "Crypto-Premium-Regime-Gating"
WORK = ROOT / "work"
MODULES = ("backtest", "decomposition", "evaluation", "pipeline", "regimes", "stats", "strategy", "binance_data", "fetch_study_data")


def checkout(sha: str) -> Path:
    """Clone the repository at `sha` under work/ (once)."""
    path = WORK / f"cq_{sha}"
    if not path.exists():
        subprocess.run(["git", "clone", "-q", str(REPO), str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "-q", sha], check=True)
    return path


def load(sha: str) -> SimpleNamespace:
    """The modules of `src` at `sha`. Each call leaves sys.modules free for another commit."""
    path = str(checkout(sha))
    sys.path.insert(0, path)
    try:
        modules = {name: importlib.import_module(f"src.{name}") for name in MODULES}
    finally:
        sys.path.remove(path)
        for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
            del sys.modules[name]
    return SimpleNamespace(sha=sha, path=Path(path), **modules)


def show(sha: str, path: str) -> str:
    """A committed file, as text."""
    return subprocess.run(["git", "-C", str(REPO), "show", f"{sha}:{path}"], check=True, capture_output=True, text=True).stdout
