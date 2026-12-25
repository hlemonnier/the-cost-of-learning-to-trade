"""Download the study's Binance days once, check them, and keep only the parsed tapes.

Usage: python -I fetch.py <repository tree> <cache dir> <dates.json>

The repository's own loader does the parsing and the official SHA-256 check. Only its two network calls are replaced,
by curl on the public S3 bucket. Each file must also have the hash that the repository committed with its results.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/daily"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
STREAMS = ("bookTicker", "aggTrades")
PREFETCH = 5  # asset-days downloaded ahead of the parser


def _curl(url: str, *options: str) -> bytes:
    command = ["curl", "-sSf", "--retry", "4", "--retry-all-errors", *options, url]
    return subprocess.run(command, check=True, capture_output=True).stdout


def _to_file(url: str, dest: Path, **_: object) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _curl(url, "-o", str(dest))
    return dest


def main(tree: Path, cache: Path, dates: list[str]) -> None:
    sys.path.insert(0, str(tree / "src"))
    from trade_learning.market import data

    data.BINANCE_VISION_UM_BASE = BUCKET
    data._download_file = _to_file
    data._fetch_text = lambda url, **_: _curl(url).decode().strip()
    committed = json.loads((tree / "results/market/multi_regime_summary.json").read_text())["provenance_sha256"]

    def download(symbol: str, date: str) -> int:
        """Fetch both raw archives of a day ahead of the parser; return their size."""
        parsed = cache / "parsed/binance_um" / f"{symbol}_{date}_g100.json"
        if parsed.exists():
            return 0
        paths = [data.download_binance_um_archive(symbol, date, stream, cache / "raw")[0] for stream in STREAMS]
        return sum(path.stat().st_size for path in paths)

    jobs = [(symbol, date) for date in dates for symbol in SYMBOLS]
    with ThreadPoolExecutor(PREFETCH) as pool, (cache / "fetch_log.csv").open("a", buffering=1) as log:
        pending = deque()
        for i, job in enumerate(jobs):
            while i + len(pending) < len(jobs) and len(pending) < PREFETCH:
                pending.append(pool.submit(download, *jobs[i + len(pending)]))
            size = pending.popleft().result()
            start = time.process_time()
            tape = data.load_binance_um_day(*job, cache_dir=cache)
            for stream in STREAMS:
                if tape.provenance[f"{stream}_sha256"] != committed["_".join(job)][f"{stream}_sha256"]:
                    raise ValueError(f"{job} {stream} is not the file the repository used")
            if size:
                log.write(f"{job[0]},{job[1]},{size},{time.process_time() - start:.2f}\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
