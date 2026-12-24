"""SHA-256 verified public market microstructure data loaders.

Supports two free, no-API-key historical microstructure archives:
1. Binance Vision USD-M Futures (``data.binance.vision``): tick-by-tick L1
   ``bookTicker`` paired with aggressor-signed ``aggTrades``, verified against
   official exchange ``.zip.CHECKSUM`` SHA-256 digests.
2. Tardis.dev free first-of-month archives (``datasets.tardis.dev/v1``):
   5-level ``book_snapshot_5`` limit order books paired with tick ``trades``,
   including exchange and local receive timestamps for feed-latency audits.

Downloaded and parsed caches are written strictly to a user-specified cache
directory (default ``data/cache``) and are never committed to version control.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# The bucket behind this host serves the same files and checksums, for networks
# that refuse data.binance.vision:
#   https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/daily
BINANCE_VISION_UM_BASE = os.environ.get(
    "TCLT_BINANCE_UM_BASE", "https://data.binance.vision/data/futures/um/daily"
)
TARDIS_PUBLIC_BASE = "https://datasets.tardis.dev/v1"
CACHE_SCHEMA_VERSION = "v1"


class ChecksumVerificationError(ValueError):
    """Raised when a downloaded archive fails SHA-256 checksum verification."""


@dataclass(frozen=True, slots=True)
class AssetSpec:
    """Contract microstructure constants for a perpetual futures instrument."""

    symbol: str
    tick_size: float
    default_order_notional_usd: float = 10_000.0
    default_max_notional_usd: float = 100_000.0


ASSET_SPECS: dict[str, AssetSpec] = {
    "BTCUSDT": AssetSpec("BTCUSDT", tick_size=0.10),
    "ETHUSDT": AssetSpec("ETHUSDT", tick_size=0.01),
    "SOLUSDT": AssetSpec("SOLUSDT", tick_size=0.001),
}


def get_asset_spec(symbol: str) -> AssetSpec:
    """Return known contract specification or raise for unknown symbols."""
    sym = symbol.upper()
    if sym not in ASSET_SPECS:
        raise ValueError(
            f"Unsupported symbol {symbol!r}; expected one of {sorted(ASSET_SPECS)}"
        )
    return ASSET_SPECS[sym]


def _ro_array(arr: np.ndarray, dtype: np.dtype | type) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class DayTape:
    """Read-only, timestamp-ordered L1 (and optional L2) + signed-trade tape.

    Sign convention for ``trade_side``:
      * ``+1``: buyer-initiated aggressor trade (lifts the resting ask).
      * ``-1``: seller-initiated aggressor trade (hits the resting bid).
    """

    symbol: str
    date: str
    source: str
    tick_size: float
    quote_ts_ms: np.ndarray
    bid_px: np.ndarray
    bid_qty: np.ndarray
    ask_px: np.ndarray
    ask_qty: np.ndarray
    trade_ts_ms: np.ndarray
    trade_px: np.ndarray
    trade_qty: np.ndarray
    trade_side: np.ndarray
    provenance: dict[str, object] = field(default_factory=dict)
    l2_bid_px: np.ndarray | None = None
    l2_bid_qty: np.ndarray | None = None
    l2_ask_px: np.ndarray | None = None
    l2_ask_qty: np.ndarray | None = None
    feed_latency_ms: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name, dtype in (
            ("quote_ts_ms", np.int64),
            ("bid_px", np.float64),
            ("bid_qty", np.float64),
            ("ask_px", np.float64),
            ("ask_qty", np.float64),
            ("trade_ts_ms", np.int64),
            ("trade_px", np.float64),
            ("trade_qty", np.float64),
            ("trade_side", np.int8),
        ):
            object.__setattr__(self, name, _ro_array(getattr(self, name), dtype))
        for opt_name in (
            "l2_bid_px",
            "l2_bid_qty",
            "l2_ask_px",
            "l2_ask_qty",
            "feed_latency_ms",
        ):
            val = getattr(self, opt_name)
            if val is not None:
                object.__setattr__(self, opt_name, _ro_array(val, np.float64))

        nq = len(self.quote_ts_ms)
        if nq < 2:
            raise ValueError("DayTape requires at least 2 quote observations")
        for arr in (self.bid_px, self.bid_qty, self.ask_px, self.ask_qty):
            if arr.shape != (nq,):
                raise ValueError("Quote arrays must have identical 1D length")
        if np.any(np.diff(self.quote_ts_ms) < 0):
            raise ValueError("quote_ts_ms must be non-decreasing")
        if np.any(self.ask_px <= self.bid_px) or np.any(self.bid_px <= 0):
            raise ValueError("Quotes must satisfy 0 < bid_px < ask_px")

        nt = len(self.trade_ts_ms)
        for arr in (self.trade_px, self.trade_qty, self.trade_side):
            if arr.shape != (nt,):
                raise ValueError("Trade arrays must have identical 1D length")
        if nt > 1 and np.any(np.diff(self.trade_ts_ms) < 0):
            raise ValueError("trade_ts_ms must be non-decreasing")
        if nt > 0 and not np.all(np.isin(self.trade_side, (-1, 1))):
            raise ValueError("trade_side must be in {-1, +1}")

    @property
    def mid_px(self) -> np.ndarray:
        return 0.5 * (self.bid_px + self.ask_px)

    @property
    def spread_px(self) -> np.ndarray:
        return self.ask_px - self.bid_px

    @property
    def spread_bps(self) -> np.ndarray:
        mid = self.mid_px
        return 1e4 * (self.ask_px - self.bid_px) / mid

    @property
    def has_l2(self) -> bool:
        return self.l2_bid_px is not None and self.l2_ask_px is not None


def default_study_dates() -> dict[str, list[str]]:
    """Ex-ante chronological split spanning Aug-2023 calm and $1B flash-crash regimes.

    Split structure (11 contiguous calendar days, zero overlap, zero leakage):
      * ``train`` (3 days): 2023-08-12 .. 2023-08-14 (low-vol mean-reverting calm)
      * ``val``   (1 day):  2023-08-15 (pre-breakout validation freeze)
      * ``oos``   (7 days): 2023-08-16 .. 2023-08-22 (pre-crash buildup, Aug 17-18
        historic $1B crypto liquidation flash crash & toxic sweeps, and Aug 19-22
        post-crash normalization — 21 OOS asset-days / 1.81M decision steps)
      * ``tardis_l2`` (2 days): 2024-01-01, 2024-02-01 (free 1st-of-month 5-level
        LOB snapshots with real exchange/local receive latency, 6 L2 asset-days)
    """
    start = dt.date(2023, 8, 12)
    days = [(start + dt.timedelta(days=i)).isoformat() for i in range(11)]
    return {
        "train": days[:3],
        "val": days[3:4],
        "oos": days[4:],
        "tardis_l2": ["2024-01-01", "2024-02-01"],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(
    url: str, dest: Path, timeout: float = 60.0, retries: int = 3
) -> Path:
    """Stream-download ``url`` atomically into ``dest`` using GET (never HEAD)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".part.{os.getpid()}")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                method="GET",
                headers={"User-Agent": "trade-learning-market-loader/1.0"},
            )
            with (
                urllib.request.urlopen(req, timeout=timeout) as resp,
                tmp.open("wb") as out,
            ):
                while True:
                    block = resp.read(1 << 19)
                    if not block:
                        break
                    out.write(block)
            os.replace(tmp, dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(
        f"Failed to download {url} after {retries} attempts: {last_err}"
    ) from last_err


def _fetch_text(url: str, timeout: float = 30.0, retries: int = 3) -> str:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                method="GET",
                headers={"User-Agent": "trade-learning-market-loader/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8").strip()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err


def download_binance_um_archive(
    symbol: str,
    date: str,
    stream: str,
    raw_dir: Path,
    *,
    verify_checksum: bool = True,
) -> tuple[Path, str, str]:
    """Download a Binance Vision UM Futures daily ZIP and verify its SHA-256."""
    sym = symbol.upper()
    filename = f"{sym}-{stream}-{date}.zip"
    url = f"{BINANCE_VISION_UM_BASE}/{stream}/{sym}/{filename}"
    checksum_url = f"{url}.CHECKSUM"
    dest = raw_dir / "binance_um" / stream / sym / filename

    expected_sha: str | None = None
    if verify_checksum:
        checksum_text = _fetch_text(checksum_url)
        expected_sha = checksum_text.split()[0].lower()
        if len(expected_sha) != 64:
            raise ChecksumVerificationError(
                f"Malformed checksum file from {checksum_url}"
            )

    if not dest.exists():
        _download_file(url, dest)
    actual_sha = _sha256_file(dest)
    if expected_sha is not None and actual_sha != expected_sha:
        # A stale or truncated file: large transfers can end early without an error
        dest.unlink(missing_ok=True)
        _download_file(url, dest)
        actual_sha = _sha256_file(dest)

    if expected_sha is not None and actual_sha != expected_sha:
        dest.unlink(missing_ok=True)
        raise ChecksumVerificationError(
            f"SHA-256 mismatch for {filename}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    return dest, actual_sha, url


def _thin_quotes(
    ts_ms: np.ndarray,
    bid_px: np.ndarray,
    bid_qty: np.ndarray,
    ask_px: np.ndarray,
    ask_qty: np.ndarray,
    grid_ms: int = 100,
) -> np.ndarray:
    """Boolean mask retaining all BBO price changes plus 100ms queue heartbeats."""
    n = len(ts_ms)
    if n <= 2 or grid_ms <= 0:
        return np.ones(n, dtype=bool)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    price_changed = (bid_px[1:] != bid_px[:-1]) | (ask_px[1:] != ask_px[:-1])
    keep[1:] |= price_changed
    buckets = ts_ms // grid_ms
    keep[:-1] |= buckets[:-1] != buckets[1:]
    return keep


def _coalesce_trades(
    ts_ms: np.ndarray,
    px: np.ndarray,
    qty: np.ndarray,
    side: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coalesce consecutive prints with identical (ms, side, price) losslessly."""
    n = len(ts_ms)
    if n <= 1:
        return ts_ms, px, qty, side
    if np.any(np.diff(ts_ms) < 0):
        order = np.argsort(ts_ms, kind="mergesort")
        ts_ms, px, qty, side = ts_ms[order], px[order], qty[order], side[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = (
        (ts_ms[1:] != ts_ms[:-1]) | (side[1:] != side[:-1]) | (px[1:] != px[:-1])
    )
    idx = np.flatnonzero(is_new)
    summed_qty = np.add.reduceat(qty, idx)
    return ts_ms[idx], px[idx], summed_qty, side[idx]


def _has_csv_header(first_line: bytes) -> bool:
    first_token = first_line.decode("utf-8", errors="replace").split(",", 1)[0].strip()
    return not first_token.lstrip("-").isdigit()


def _parse_binance_book_ticker_zip(
    zip_path: Path, quote_grid_ms: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse Binance UM Futures ``bookTicker`` CSV from ZIP with bounded RAM."""
    ts_parts: list[np.ndarray] = []
    bp_parts: list[np.ndarray] = []
    bq_parts: list[np.ndarray] = []
    ap_parts: list[np.ndarray] = []
    aq_parts: list[np.ndarray] = []
    raw_rows = 0

    with zipfile.ZipFile(zip_path) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as probe:
            has_header = _has_csv_header(probe.readline())
        with zf.open(csv_name) as stream:
            reader = pd.read_csv(
                stream,
                header=0 if has_header else None,
                usecols=[1, 2, 3, 4, 5],
                names=["bid_px", "bid_qty", "ask_px", "ask_qty", "ts_ms"]
                if not has_header
                else None,
                dtype={
                    "best_bid_price": np.float64,
                    "best_bid_qty": np.float64,
                    "best_ask_price": np.float64,
                    "best_ask_qty": np.float64,
                    "transaction_time": np.int64,
                }
                if has_header
                else {
                    "bid_px": np.float64,
                    "bid_qty": np.float64,
                    "ask_px": np.float64,
                    "ask_qty": np.float64,
                    "ts_ms": np.int64,
                },
                chunksize=750_000,
                engine="c",
            )
            for chunk in reader:
                raw_rows += len(chunk)
                if has_header:
                    bp = chunk["best_bid_price"].to_numpy(dtype=np.float64, copy=False)
                    bq = chunk["best_bid_qty"].to_numpy(dtype=np.float64, copy=False)
                    ap = chunk["best_ask_price"].to_numpy(dtype=np.float64, copy=False)
                    aq = chunk["best_ask_qty"].to_numpy(dtype=np.float64, copy=False)
                    ts = chunk["transaction_time"].to_numpy(dtype=np.int64, copy=False)
                else:
                    bp = chunk["bid_px"].to_numpy(dtype=np.float64, copy=False)
                    bq = chunk["bid_qty"].to_numpy(dtype=np.float64, copy=False)
                    ap = chunk["ask_px"].to_numpy(dtype=np.float64, copy=False)
                    aq = chunk["ask_qty"].to_numpy(dtype=np.float64, copy=False)
                    ts = chunk["ts_ms"].to_numpy(dtype=np.int64, copy=False)

                valid = (bp > 0.0) & (ap > bp) & (bq > 0.0) & (aq > 0.0)
                if not np.all(valid):
                    ts, bp, bq, ap, aq = (
                        ts[valid],
                        bp[valid],
                        bq[valid],
                        ap[valid],
                        aq[valid],
                    )
                if len(ts) == 0:
                    continue
                mask = _thin_quotes(ts, bp, bq, ap, aq, grid_ms=quote_grid_ms)
                ts_parts.append(ts[mask].copy())
                bp_parts.append(bp[mask].copy())
                bq_parts.append(bq[mask].copy())
                ap_parts.append(ap[mask].copy())
                aq_parts.append(aq[mask].copy())

    ts_all = np.concatenate(ts_parts)
    bp_all = np.concatenate(bp_parts)
    bq_all = np.concatenate(bq_parts)
    ap_all = np.concatenate(ap_parts)
    aq_all = np.concatenate(aq_parts)
    if np.any(np.diff(ts_all) < 0):
        order = np.argsort(ts_all, kind="mergesort")
        ts_all = ts_all[order]
        bp_all = bp_all[order]
        bq_all = bq_all[order]
        ap_all = ap_all[order]
        aq_all = aq_all[order]
    final_mask = _thin_quotes(
        ts_all, bp_all, bq_all, ap_all, aq_all, grid_ms=quote_grid_ms
    )
    return (
        ts_all[final_mask],
        bp_all[final_mask],
        bq_all[final_mask],
        ap_all[final_mask],
        aq_all[final_mask],
        raw_rows,
    )


def _parse_binance_agg_trades_zip(
    zip_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse Binance UM Futures ``aggTrades`` CSV from ZIP."""
    ts_parts: list[np.ndarray] = []
    px_parts: list[np.ndarray] = []
    qty_parts: list[np.ndarray] = []
    side_parts: list[np.ndarray] = []
    raw_rows = 0

    with zipfile.ZipFile(zip_path) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as probe:
            has_header = _has_csv_header(probe.readline())
        with zf.open(csv_name) as stream:
            reader = pd.read_csv(
                stream,
                header=0 if has_header else None,
                usecols=[1, 2, 5, 6],
                names=["price", "quantity", "transact_time", "is_buyer_maker"]
                if not has_header
                else None,
                chunksize=750_000,
                engine="c",
            )
            for chunk in reader:
                raw_rows += len(chunk)
                px = chunk["price"].to_numpy(dtype=np.float64, copy=False)
                qty = chunk["quantity"].to_numpy(dtype=np.float64, copy=False)
                ts = chunk["transact_time"].to_numpy(dtype=np.int64, copy=False)
                raw_ibm = chunk["is_buyer_maker"]
                if raw_ibm.dtype == bool:
                    ibm = raw_ibm.to_numpy(dtype=bool, copy=False)
                else:
                    ibm = raw_ibm.astype(str).str.lower().to_numpy() == "true"
                # is_buyer_maker == True => seller initiated => hits bid (-1)
                side = np.where(ibm, -1, 1).astype(np.int8)
                valid = (px > 0.0) & (qty > 0.0)
                if not np.all(valid):
                    ts, px, qty, side = ts[valid], px[valid], qty[valid], side[valid]
                ts_parts.append(ts.copy())
                px_parts.append(px.copy())
                qty_parts.append(qty.copy())
                side_parts.append(side.copy())

    ts_all = np.concatenate(ts_parts)
    px_all = np.concatenate(px_parts)
    qty_all = np.concatenate(qty_parts)
    side_all = np.concatenate(side_parts)
    ts_c, px_c, qty_c, side_c = _coalesce_trades(ts_all, px_all, qty_all, side_all)
    return ts_c, px_c, qty_c, side_c, raw_rows


def _save_tape_npz(tape: DayTape, npz_path: Path, meta_path: Path) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "quote_ts_ms": tape.quote_ts_ms,
        "bid_px": tape.bid_px,
        "bid_qty": tape.bid_qty,
        "ask_px": tape.ask_px,
        "ask_qty": tape.ask_qty,
        "trade_ts_ms": tape.trade_ts_ms,
        "trade_px": tape.trade_px,
        "trade_qty": tape.trade_qty,
        "trade_side": tape.trade_side,
    }
    if tape.has_l2:
        assert tape.l2_bid_px is not None
        assert tape.l2_bid_qty is not None
        assert tape.l2_ask_px is not None
        assert tape.l2_ask_qty is not None
        arrays["l2_bid_px"] = tape.l2_bid_px
        arrays["l2_bid_qty"] = tape.l2_bid_qty
        arrays["l2_ask_px"] = tape.l2_ask_px
        arrays["l2_ask_qty"] = tape.l2_ask_qty
    if tape.feed_latency_ms is not None:
        arrays["feed_latency_ms"] = tape.feed_latency_ms

    tmp_npz = npz_path.with_name(f"{npz_path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_npz, **arrays)
    os.replace(tmp_npz, npz_path)

    meta = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "symbol": tape.symbol,
        "date": tape.date,
        "source": tape.source,
        "tick_size": tape.tick_size,
        "provenance": tape.provenance,
    }
    tmp_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
    tmp_meta.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp_meta, meta_path)


def _load_tape_npz(npz_path: Path, meta_path: Path) -> DayTape:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("Cache schema version mismatch")
    with np.load(npz_path, allow_pickle=False) as data:
        return DayTape(
            symbol=str(meta["symbol"]),
            date=str(meta["date"]),
            source=str(meta["source"]),
            tick_size=float(meta["tick_size"]),
            quote_ts_ms=data["quote_ts_ms"],
            bid_px=data["bid_px"],
            bid_qty=data["bid_qty"],
            ask_px=data["ask_px"],
            ask_qty=data["ask_qty"],
            trade_ts_ms=data["trade_ts_ms"],
            trade_px=data["trade_px"],
            trade_qty=data["trade_qty"],
            trade_side=data["trade_side"],
            provenance=dict(meta["provenance"]),
            l2_bid_px=data["l2_bid_px"] if "l2_bid_px" in data else None,
            l2_bid_qty=data["l2_bid_qty"] if "l2_bid_qty" in data else None,
            l2_ask_px=data["l2_ask_px"] if "l2_ask_px" in data else None,
            l2_ask_qty=data["l2_ask_qty"] if "l2_ask_qty" in data else None,
            feed_latency_ms=data["feed_latency_ms"]
            if "feed_latency_ms" in data
            else None,
        )


def load_binance_um_day(
    symbol: str,
    date: str,
    cache_dir: str | Path = "data/cache",
    *,
    quote_grid_ms: int = 100,
    verify_checksum: bool = True,
    keep_raw: bool = False,
) -> DayTape:
    """Download, verify SHA-256, parse, and cache one Binance UM Futures day."""
    spec = get_asset_spec(symbol)
    cache_root = Path(cache_dir)
    parsed_dir = cache_root / "parsed" / "binance_um"
    npz_path = parsed_dir / f"{spec.symbol}_{date}_g{quote_grid_ms}.npz"
    meta_path = parsed_dir / f"{spec.symbol}_{date}_g{quote_grid_ms}.json"
    if npz_path.exists() and meta_path.exists():
        cached = _load_tape_npz(npz_path, meta_path)
        # A cache built without verification cannot satisfy a verified request.
        if not verify_checksum or cached.provenance.get("checksum_verified"):
            return cached

    raw_dir = cache_root / "raw"
    bt_zip, bt_sha, bt_url = download_binance_um_archive(
        spec.symbol, date, "bookTicker", raw_dir, verify_checksum=verify_checksum
    )
    at_zip, at_sha, at_url = download_binance_um_archive(
        spec.symbol, date, "aggTrades", raw_dir, verify_checksum=verify_checksum
    )

    q_ts, bp, bq, ap, aq, raw_q_rows = _parse_binance_book_ticker_zip(
        bt_zip, quote_grid_ms=quote_grid_ms
    )
    t_ts, t_px, t_qty, t_side, raw_t_rows = _parse_binance_agg_trades_zip(at_zip)

    if not keep_raw:
        bt_zip.unlink(missing_ok=True)
        at_zip.unlink(missing_ok=True)

    tape = DayTape(
        symbol=spec.symbol,
        date=date,
        source="binance_vision_um",
        tick_size=spec.tick_size,
        quote_ts_ms=q_ts,
        bid_px=bp,
        bid_qty=bq,
        ask_px=ap,
        ask_qty=aq,
        trade_ts_ms=t_ts,
        trade_px=t_px,
        trade_qty=t_qty,
        trade_side=t_side,
        provenance={
            "bookTicker_url": bt_url,
            "bookTicker_sha256": bt_sha,
            "bookTicker_raw_rows": raw_q_rows,
            "bookTicker_retained_rows": int(len(q_ts)),
            "aggTrades_url": at_url,
            "aggTrades_sha256": at_sha,
            "aggTrades_raw_rows": raw_t_rows,
            "aggTrades_coalesced_rows": int(len(t_ts)),
            "quote_grid_ms": int(quote_grid_ms),
            "checksum_verified": bool(verify_checksum),
        },
    )
    _save_tape_npz(tape, npz_path, meta_path)
    return tape


def _parse_tardis_book_snapshot_5(
    gz_path: Path, quote_grid_ms: int = 100
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    """Parse Tardis ``book_snapshot_5`` gzipped CSV into L1 + 5-level L2 arrays."""
    bid_p_cols = [f"bids[{i}].price" for i in range(5)]
    bid_q_cols = [f"bids[{i}].amount" for i in range(5)]
    ask_p_cols = [f"asks[{i}].price" for i in range(5)]
    ask_q_cols = [f"asks[{i}].amount" for i in range(5)]
    usecols = [
        "timestamp",
        "local_timestamp",
        *ask_p_cols,
        *ask_q_cols,
        *bid_p_cols,
        *bid_q_cols,
    ]

    ts_list: list[np.ndarray] = []
    lat_list: list[np.ndarray] = []
    l2_bp_list: list[np.ndarray] = []
    l2_bq_list: list[np.ndarray] = []
    l2_ap_list: list[np.ndarray] = []
    l2_aq_list: list[np.ndarray] = []
    raw_rows = 0

    with gzip.open(gz_path, "rb") as stream:
        for chunk in pd.read_csv(
            stream, usecols=usecols, chunksize=500_000, engine="c"
        ):
            raw_rows += len(chunk)
            exch_us = chunk["timestamp"].to_numpy(dtype=np.int64, copy=False)
            loc_us = chunk["local_timestamp"].to_numpy(dtype=np.int64, copy=False)
            ts = exch_us // 1000
            lat = (loc_us - exch_us).astype(np.float64) / 1000.0
            l2_bp = chunk[bid_p_cols].to_numpy(dtype=np.float64, copy=False)
            l2_bq = chunk[bid_q_cols].to_numpy(dtype=np.float64, copy=False)
            l2_ap = chunk[ask_p_cols].to_numpy(dtype=np.float64, copy=False)
            l2_aq = chunk[ask_q_cols].to_numpy(dtype=np.float64, copy=False)

            valid = (
                (l2_bp[:, 0] > 0.0)
                & (l2_ap[:, 0] > l2_bp[:, 0])
                & (l2_bq[:, 0] > 0.0)
                & (l2_aq[:, 0] > 0.0)
                & np.all(np.isfinite(l2_bp), axis=1)
                & np.all(np.isfinite(l2_ap), axis=1)
            )
            if not np.all(valid):
                ts = ts[valid]
                lat = lat[valid]
                l2_bp = l2_bp[valid]
                l2_bq = l2_bq[valid]
                l2_ap = l2_ap[valid]
                l2_aq = l2_aq[valid]
            if len(ts) == 0:
                continue
            mask = _thin_quotes(
                ts,
                l2_bp[:, 0],
                l2_bq[:, 0],
                l2_ap[:, 0],
                l2_aq[:, 0],
                grid_ms=quote_grid_ms,
            )
            ts_list.append(ts[mask].copy())
            lat_list.append(lat[mask].copy())
            l2_bp_list.append(l2_bp[mask].copy())
            l2_bq_list.append(l2_bq[mask].copy())
            l2_ap_list.append(l2_ap[mask].copy())
            l2_aq_list.append(l2_aq[mask].copy())

    ts_all = np.concatenate(ts_list)
    lat_all = np.concatenate(lat_list)
    l2_bp_all = np.concatenate(l2_bp_list, axis=0)
    l2_bq_all = np.concatenate(l2_bq_list, axis=0)
    l2_ap_all = np.concatenate(l2_ap_list, axis=0)
    l2_aq_all = np.concatenate(l2_aq_list, axis=0)
    if np.any(np.diff(ts_all) < 0):
        order = np.argsort(ts_all, kind="mergesort")
        ts_all = ts_all[order]
        lat_all = lat_all[order]
        l2_bp_all = l2_bp_all[order]
        l2_bq_all = l2_bq_all[order]
        l2_ap_all = l2_ap_all[order]
        l2_aq_all = l2_aq_all[order]
    keep = _thin_quotes(
        ts_all,
        l2_bp_all[:, 0],
        l2_bq_all[:, 0],
        l2_ap_all[:, 0],
        l2_aq_all[:, 0],
        grid_ms=quote_grid_ms,
    )
    return (
        ts_all[keep],
        l2_bp_all[keep, 0],
        l2_bq_all[keep, 0],
        l2_ap_all[keep, 0],
        l2_aq_all[keep, 0],
        l2_bp_all[keep],
        l2_bq_all[keep],
        l2_ap_all[keep],
        l2_aq_all[keep],
        lat_all[keep],
        raw_rows,
    )


def _parse_tardis_trades(
    gz_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse Tardis ``trades`` gzipped CSV."""
    ts_parts: list[np.ndarray] = []
    px_parts: list[np.ndarray] = []
    qty_parts: list[np.ndarray] = []
    side_parts: list[np.ndarray] = []
    raw_rows = 0

    with gzip.open(gz_path, "rb") as stream:
        for chunk in pd.read_csv(
            stream,
            usecols=["timestamp", "side", "price", "amount"],
            chunksize=750_000,
            engine="c",
        ):
            raw_rows += len(chunk)
            ts = chunk["timestamp"].to_numpy(dtype=np.int64, copy=False) // 1000
            px = chunk["price"].to_numpy(dtype=np.float64, copy=False)
            qty = chunk["amount"].to_numpy(dtype=np.float64, copy=False)
            side_str = chunk["side"].astype(str).str.lower().to_numpy()
            side = np.where(side_str == "buy", 1, -1).astype(np.int8)
            valid = (px > 0.0) & (qty > 0.0)
            if not np.all(valid):
                ts, px, qty, side = ts[valid], px[valid], qty[valid], side[valid]
            ts_parts.append(ts.copy())
            px_parts.append(px.copy())
            qty_parts.append(qty.copy())
            side_parts.append(side.copy())

    ts_c, px_c, qty_c, side_c = _coalesce_trades(
        np.concatenate(ts_parts),
        np.concatenate(px_parts),
        np.concatenate(qty_parts),
        np.concatenate(side_parts),
    )
    return ts_c, px_c, qty_c, side_c, raw_rows


def load_tardis_l2_day(
    symbol: str,
    date: str,
    cache_dir: str | Path = "data/cache",
    *,
    exchange: str = "binance-futures",
    quote_grid_ms: int = 100,
    keep_raw: bool = False,
) -> DayTape:
    """Download, parse, and cache a Tardis free 1st-of-month L2 + trade day."""
    parsed_date = dt.date.fromisoformat(date)
    if parsed_date.day != 1:
        raise ValueError(
            "Tardis public no-key archives are available on the 1st of each month; "
            f"got {date}"
        )
    spec = get_asset_spec(symbol)
    cache_root = Path(cache_dir)
    parsed_dir = cache_root / "parsed" / "tardis_l2"
    npz_path = parsed_dir / f"{exchange}_{spec.symbol}_{date}_g{quote_grid_ms}.npz"
    meta_path = parsed_dir / f"{exchange}_{spec.symbol}_{date}_g{quote_grid_ms}.json"
    if npz_path.exists() and meta_path.exists():
        return _load_tape_npz(npz_path, meta_path)

    y, m, d = date.split("-")
    b5_url = (
        f"{TARDIS_PUBLIC_BASE}/{exchange}/book_snapshot_5/"
        f"{y}/{m}/{d}/{spec.symbol}.csv.gz"
    )
    tr_url = f"{TARDIS_PUBLIC_BASE}/{exchange}/trades/{y}/{m}/{d}/{spec.symbol}.csv.gz"

    raw_dir = cache_root / "raw" / "tardis" / exchange / spec.symbol
    b5_gz = raw_dir / f"book_snapshot_5_{date}.csv.gz"
    tr_gz = raw_dir / f"trades_{date}.csv.gz"
    if not b5_gz.exists():
        _download_file(b5_url, b5_gz, timeout=120.0)
    if not tr_gz.exists():
        _download_file(tr_url, tr_gz, timeout=120.0)

    b5_sha = _sha256_file(b5_gz)
    tr_sha = _sha256_file(tr_gz)
    (
        q_ts,
        bp,
        bq,
        ap,
        aq,
        l2_bp,
        l2_bq,
        l2_ap,
        l2_aq,
        feed_lat,
        raw_q_rows,
    ) = _parse_tardis_book_snapshot_5(b5_gz, quote_grid_ms=quote_grid_ms)
    t_ts, t_px, t_qty, t_side, raw_t_rows = _parse_tardis_trades(tr_gz)

    if not keep_raw:
        b5_gz.unlink(missing_ok=True)
        tr_gz.unlink(missing_ok=True)

    tape = DayTape(
        symbol=spec.symbol,
        date=date,
        source=f"tardis_{exchange}_l2",
        tick_size=spec.tick_size,
        quote_ts_ms=q_ts,
        bid_px=bp,
        bid_qty=bq,
        ask_px=ap,
        ask_qty=aq,
        trade_ts_ms=t_ts,
        trade_px=t_px,
        trade_qty=t_qty,
        trade_side=t_side,
        provenance={
            "book_snapshot_5_url": b5_url,
            "book_snapshot_5_sha256": b5_sha,
            "book_snapshot_5_raw_rows": raw_q_rows,
            "book_snapshot_5_retained_rows": int(len(q_ts)),
            "trades_url": tr_url,
            "trades_sha256": tr_sha,
            "trades_raw_rows": raw_t_rows,
            "trades_coalesced_rows": int(len(t_ts)),
            "quote_grid_ms": int(quote_grid_ms),
            "feed_latency_median_ms": float(np.median(feed_lat)),
            "feed_latency_p95_ms": float(np.percentile(feed_lat, 95)),
        },
        l2_bid_px=l2_bp,
        l2_bid_qty=l2_bq,
        l2_ask_px=l2_ap,
        l2_ask_qty=l2_aq,
        feed_latency_ms=feed_lat,
    )
    _save_tape_npz(tape, npz_path, meta_path)
    return tape


def parse_binance_bytes_for_test(
    bt_csv_bytes: bytes,
    at_csv_bytes: bytes,
    *,
    symbol: str = "BTCUSDT",
    date: str = "2024-01-01",
    quote_grid_ms: int = 100,
) -> DayTape:
    """In-memory ZIP round-trip helper for offline parser unit tests."""
    spec = get_asset_spec(symbol)
    bt_buf = io.BytesIO()
    with zipfile.ZipFile(bt_buf, "w") as zf:
        zf.writestr(f"{spec.symbol}-bookTicker-{date}.csv", bt_csv_bytes)
    at_buf = io.BytesIO()
    with zipfile.ZipFile(at_buf, "w") as zf:
        zf.writestr(f"{spec.symbol}-aggTrades-{date}.csv", at_csv_bytes)
    bt_buf.seek(0)
    at_buf.seek(0)

    # Write briefly via BytesIO-backed ZipFile by reusing pandas parsing logic
    with zipfile.ZipFile(bt_buf) as zf:
        name = zf.namelist()[0]
        raw_df = pd.read_csv(zf.open(name))
    q_ts = raw_df["transaction_time"].to_numpy(dtype=np.int64)
    bp = raw_df["best_bid_price"].to_numpy(dtype=np.float64)
    bq = raw_df["best_bid_qty"].to_numpy(dtype=np.float64)
    ap = raw_df["best_ask_price"].to_numpy(dtype=np.float64)
    aq = raw_df["best_ask_qty"].to_numpy(dtype=np.float64)
    keep = _thin_quotes(q_ts, bp, bq, ap, aq, grid_ms=quote_grid_ms)

    with zipfile.ZipFile(at_buf) as zf:
        name = zf.namelist()[0]
        t_df = pd.read_csv(zf.open(name))
    t_ts = t_df["transact_time"].to_numpy(dtype=np.int64)
    t_px = t_df["price"].to_numpy(dtype=np.float64)
    t_qty = t_df["quantity"].to_numpy(dtype=np.float64)
    ibm = t_df["is_buyer_maker"].astype(str).str.lower().to_numpy() == "true"
    t_side = np.where(ibm, -1, 1).astype(np.int8)
    t_ts, t_px, t_qty, t_side = _coalesce_trades(t_ts, t_px, t_qty, t_side)
    return DayTape(
        symbol=spec.symbol,
        date=date,
        source="binance_vision_um_test",
        tick_size=spec.tick_size,
        quote_ts_ms=q_ts[keep],
        bid_px=bp[keep],
        bid_qty=bq[keep],
        ask_px=ap[keep],
        ask_qty=aq[keep],
        trade_ts_ms=t_ts,
        trade_px=t_px,
        trade_qty=t_qty,
        trade_side=t_side,
    )


def make_synthetic_tape(
    n_seconds: int = 1800,
    *,
    symbol: str = "BTCUSDT",
    date: str = "2024-01-01",
    seed: int = 42,
    start_price: float = 40_000.0,
    toxic_regime_prob: float = 0.25,
) -> DayTape:
    """Deterministic sub-second synthetic L1 + signed-trade tape for offline tests.

    Exhibits realistic asymmetric toxicity regimes:
      * Benign regime: narrow spread, mean-reverting mid, low adverse selection.
      * Toxic-sweep regime: directional order-flow burst, elevated vol, strong
        positive post-trade drift in the aggressor's direction (adverse for MM).
    """
    spec = get_asset_spec(symbol)
    rng = np.random.default_rng(seed)
    step_ms = 200
    n_quotes = n_seconds * (1000 // step_ms)
    base_ts = 1_704_067_200_000
    quote_ts = base_ts + np.arange(n_quotes, dtype=np.int64) * step_ms

    # Two-state Markov regime: 0 = benign, 1 = toxic sweep
    regime = np.zeros(n_quotes, dtype=np.int8)
    sweep_dir = np.ones(n_quotes, dtype=np.int8)
    p_enter = 0.004 * (toxic_regime_prob / max(1.0 - toxic_regime_prob, 0.05))
    p_exit = 0.004
    cur_reg = 0
    cur_dir = 1
    for i in range(n_quotes):
        if cur_reg == 0 and rng.random() < p_enter:
            cur_reg = 1
            cur_dir = 1 if rng.random() < 0.5 else -1
        elif cur_reg == 1 and rng.random() < p_exit:
            cur_reg = 0
        regime[i] = cur_reg
        sweep_dir[i] = cur_dir

    tick = spec.tick_size
    mid = np.empty(n_quotes, dtype=np.float64)
    bid_px = np.empty(n_quotes, dtype=np.float64)
    ask_px = np.empty(n_quotes, dtype=np.float64)
    bid_qty = np.empty(n_quotes, dtype=np.float64)
    ask_qty = np.empty(n_quotes, dtype=np.float64)

    p = float(start_price)
    t_ts_list: list[int] = []
    t_px_list: list[float] = []
    t_qty_list: list[float] = []
    t_side_list: list[int] = []

    for i in range(n_quotes):
        toxic = regime[i] == 1
        d = int(sweep_dir[i])
        sigma_bps = 1.2 if toxic else 0.30
        drift_bps = 0.28 * d if toxic else 0.0
        # Quote state BEFORE trade burst at step i
        half_ticks = 2 if toxic else 1
        b = np.floor((p - half_ticks * tick) / tick) * tick
        a = np.ceil((p + half_ticks * tick) / tick) * tick
        if a <= b:
            a = b + tick
        bid_px[i] = round(b, 6)
        ask_px[i] = round(a, 6)
        mid[i] = 0.5 * (bid_px[i] + ask_px[i])
        # Book imbalance skews in sweep direction during toxic regimes
        imbal = 0.45 * d if toxic else rng.normal(0.0, 0.15)
        imbal = float(np.clip(imbal, -0.8, 0.8))
        base_depth = 3.0 if toxic else 6.0
        bid_qty[i] = max(0.2, base_depth * (1.0 + imbal) * rng.lognormal(0.0, 0.25))
        ask_qty[i] = max(0.2, base_depth * (1.0 - imbal) * rng.lognormal(0.0, 0.25))

        # Generate trades within [quote_ts[i], quote_ts[i] + step_ms)
        n_tr = rng.poisson(2.2 if toxic else 0.8)
        for _ in range(n_tr):
            offset = int(rng.integers(5, step_ms))
            prob_buy = (
                0.80 if (toxic and d == 1) else (0.20 if (toxic and d == -1) else 0.50)
            )
            side = 1 if rng.random() < prob_buy else -1
            # Occasional deeper sweep prints during toxic regime
            sweep_extra = int(rng.geometric(0.45) - 1) if toxic else 0
            trade_p = (
                ask_px[i] + sweep_extra * tick
                if side == 1
                else bid_px[i] - sweep_extra * tick
            )
            t_ts_list.append(int(quote_ts[i] + offset))
            t_px_list.append(round(max(tick, trade_p), 6))
            t_qty_list.append(float(rng.exponential(2.5 if toxic else 0.9)))
            t_side_list.append(side)

        ret = (drift_bps + rng.normal(0.0, sigma_bps)) * 1e-4
        p = max(10.0 * tick, p * (1.0 + ret))

    order = np.argsort(np.asarray(t_ts_list, dtype=np.int64), kind="mergesort")
    t_ts = np.asarray(t_ts_list, dtype=np.int64)[order]
    t_px = np.asarray(t_px_list, dtype=np.float64)[order]
    t_qty = np.asarray(t_qty_list, dtype=np.float64)[order]
    t_side = np.asarray(t_side_list, dtype=np.int8)[order]
    t_ts, t_px, t_qty, t_side = _coalesce_trades(t_ts, t_px, t_qty, t_side)

    return DayTape(
        symbol=spec.symbol,
        date=date,
        source="synthetic_microstructure",
        tick_size=tick,
        quote_ts_ms=quote_ts,
        bid_px=bid_px,
        bid_qty=bid_qty,
        ask_px=ask_px,
        ask_qty=ask_qty,
        trade_ts_ms=t_ts,
        trade_px=t_px,
        trade_qty=t_qty,
        trade_side=t_side,
        provenance={
            "seed": seed,
            "n_seconds": n_seconds,
            "toxic_regime_prob": toxic_regime_prob,
        },
    )
