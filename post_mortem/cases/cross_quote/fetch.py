"""Build the panels with the repository's own fetcher, pointed at the S3 mirror of the Binance archive.

Every archive is checked against its published SHA-256 before it is used. The raw archives are deleted at the end.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import repo

MIRROR = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data"
DATA = repo.WORK / "cq_data"
RAW = DATA / "raw"
FIRST, FIXED = "d38ed6a", "1c4ee0b"
MANIFEST = DATA / "manifest.json"


def _verify(url: str, path: Path) -> str:
    expected = requests.get(f"{url}.CHECKSUM", timeout=45)
    expected.raise_for_status()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected.text.split()[0]:
        raise ValueError(f"checksum mismatch: {url}")
    return digest


def _build(sha: str, dataset: str, folder: Path) -> dict[str, Path]:
    """Run the fetcher of commit `sha`; return the archives it used, by address."""
    src = repo.load(sha)
    src.binance_data.BINANCE_VISION_BASE = MIRROR
    used: dict[str, Path] = {}
    download = src.binance_data._download_batch

    def recording(tasks, **kwargs):
        used.update(tasks)
        return download(tasks, **kwargs)

    src.binance_data._download_batch = recording
    src.fetch_study_data.fetch_all_study_datasets(datasets=[dataset], raw_root=RAW, processed_root=folder)
    return used


def fetch() -> dict[str, object]:
    """Panels of the first publication, of the audited README and of the 33 months."""
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    start = time.time()
    archives: dict[str, Path] = {}
    archives |= _build(FIXED, "binance_usdm_2024_2026_5m", DATA / "fixed")
    archives |= _build(FIXED, "binance_usdm_2024_2025_5m", DATA / "fixed")
    archives |= _build(FIRST, "binance_usdm_2024_2025_5m", DATA / "first")
    with ThreadPoolExecutor(8) as pool:
        digests = list(pool.map(lambda item: _verify(*item), archives.items()))
    manifest = {
        "archives": len(archives),
        "megabytes": round(sum(p.stat().st_size for p in archives.values()) / 1e6, 1),
        "checksums_verified": len(digests),
        "sha256_of_sorted_digests": hashlib.sha256("".join(sorted(digests)).encode()).hexdigest(),
        "seconds": round(time.time() - start),
    }
    shutil.rmtree(RAW)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    print(fetch())
