"""High-throughput incremental 1h OI & Long/Short metrics sync from data.binance.vision (P2-B).

Why a dedicated fast syncer?
Binance Vision publishes ``metrics`` (5m OI & Top-Trader/Global Long-Short ratios) as daily zips
only (~1,790 zips per symbol for 2022-2026). Fetching directly into memory over a pooled
``httpx.Client`` with built-in ZIP CRC32 verification (avoiding separate .CHECKSUM round-trips
and 100k tiny disk files) is ~6-8x faster while remaining strictly atomic and incremental.

Usage::

    CQ_LAKE_ROOT=/tmp/cq_lake uv run cq-metrics --start 2022-01 --symbols BTCUSDT ETHUSDT
    CQ_LAKE_ROOT=/tmp/cq_lake uv run cq-metrics --start 2022-01 --symbols-file /tmp/syms.txt
"""

from __future__ import annotations

import argparse
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import polars as pl

from crypto_quant.config import load_data_cfg
from crypto_quant.data.binance_vision import BinanceVision, RemoteFile
from crypto_quant.data.download import DATE_RE, file_period, incremental_files
from crypto_quant.data.parsers import parse_metrics_1h

VISION_BASE = "https://data.binance.vision"


def _fetch_parse_one(client: httpx.Client, rf: RemoteFile, symbol: str, retries: int = 3) -> pl.DataFrame | None:
    url = f"/{rf.key.lstrip('/')}"
    for attempt in range(retries + 1):
        try:
            r = client.get(url)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                members = [n for n in zf.namelist() if n.endswith(".csv")]
                if not members:
                    return None
                raw = zf.read(members[0])  # zipfile.read verifies CRC32 automatically
            df = parse_metrics_1h(raw, symbol)
            return df if df.height > 0 else None
        except Exception:
            if attempt == retries:
                return None
            time.sleep(min(0.4 * (2**attempt), 4.0))
    return None


def sync_metrics_1h_symbol(
    bv: BinanceVision,
    client: httpx.Client,
    out_dir: Path,
    symbol: str,
    start: str = "2022-01",
    file_workers: int = 16,
) -> tuple[str, int, int]:
    """Incrementally sync one symbol's 1h aggregated metrics Parquet; returns ``(symbol, new_files, total_rows)``."""
    dest = out_dir / f"{symbol}.parquet"
    old = pl.read_parquet(dest) if dest.exists() else None
    if old is not None and old.height == 0:
        old = None

    zips = [
        f
        for f in bv.list_zips(f"data/futures/um/daily/metrics/{symbol}/")
        if DATE_RE.search(f.name) and file_period(f)[:7] >= start
    ]
    if old is not None:
        zips = incremental_files(zips, old["ts"].min(), old["ts"].max())
    if not zips:
        return symbol, 0, (old.height if old is not None else 0)

    frames: list[pl.DataFrame] = [old] if old is not None else []
    with ThreadPoolExecutor(max_workers=file_workers) as ex:
        futs = [ex.submit(_fetch_parse_one, client, rf, symbol) for rf in zips]
        for fut in as_completed(futs):
            df = fut.result()
            if df is not None:
                frames.append(df)

    if not frames:
        return symbol, len(zips), 0

    out = pl.concat(frames, how="vertical_relaxed").unique("ts", keep="last").sort("ts")
    out = out.filter(pl.col("ts").dt.strftime("%Y-%m") >= start)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    out.write_parquet(tmp, compression="zstd")
    tmp.replace(dest)
    return symbol, len(zips), out.height


def sync_metrics_batch(
    out_dir: Path,
    symbols: list[str],
    *,
    start: str = "2022-01",
    sym_workers: int = 6,
    file_workers: int = 10,
) -> list[tuple[str, int, int]]:
    """Sync a list of symbols concurrently using nested symbol x file connection pooling."""
    max_conn = sym_workers * file_workers + 16
    bv = BinanceVision()
    client = httpx.Client(
        base_url=VISION_BASE,
        timeout=20.0,
        limits=httpx.Limits(max_connections=max_conn, max_keepalive_connections=max_conn),
    )
    t0 = time.time()
    results: list[tuple[str, int, int]] = []
    try:
        with ThreadPoolExecutor(max_workers=sym_workers) as ex:
            futs = {
                ex.submit(sync_metrics_1h_symbol, bv, client, out_dir, s, start, file_workers): s
                for s in symbols
            }
            for i, fut in enumerate(as_completed(futs), 1):
                sym = futs[fut]
                try:
                    res = fut.result()
                    results.append(res)
                except Exception as e:
                    print(f"[cq-metrics] ERROR {sym}: {e!r}", flush=True)
                    results.append((sym, -1, 0))
                if i % 10 == 0 or i == len(symbols):
                    done_rows = sum(r[2] for r in results)
                    done_files = sum(max(r[1], 0) for r in results)
                    print(
                        f"[cq-metrics] {i}/{len(symbols)} symbols "
                        f"(fetched {done_files:,} zips, total {done_rows:,} 1h rows, {time.time() - t0:.0f}s)",
                        flush=True,
                    )
    finally:
        client.close()
        bv.close()
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--start", default="2022-01")
    ap.add_argument("--symbols", nargs="+", help="explicit symbol list")
    ap.add_argument("--symbols-file", type=Path, help="newline-delimited symbol file")
    ap.add_argument("--sym-workers", type=int, default=6)
    ap.add_argument("--file-workers", type=int, default=10)
    args = ap.parse_args(argv)

    cfg = load_data_cfg(args.config)
    syms: list[str] = []
    if args.symbols:
        syms.extend(s.upper() for s in args.symbols)
    if args.symbols_file:
        syms.extend(
            line.strip().upper()
            for line in args.symbols_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    syms = sorted(set(syms))
    if not syms:
        raise SystemExit("provide --symbols or --symbols-file")
    out_dir = cfg.raw_dir / "metrics_1h"
    sync_metrics_batch(out_dir, syms, start=args.start, sym_workers=args.sym_workers, file_workers=args.file_workers)


if __name__ == "__main__":
    main()
