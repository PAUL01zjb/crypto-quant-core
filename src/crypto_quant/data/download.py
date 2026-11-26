"""Bulk downloader: data.binance.vision -> local/Drive Parquet data lake.

Usage::

    uv run cq-download                          # uses configs/data.yaml
    uv run cq-download --symbols BTCUSDT ETHUSDT --datasets klines_1h funding
    CQ_LAKE_ROOT=/path/to/data_lake uv run cq-download

Output layout::

    {lake_root}/raw/binance/um/{dataset}/{SYMBOL}.parquet
    {lake_root}/raw/binance/um/symbols.parquet          # coverage summary
    {lake_root}/_cache/zips/...                         # raw zips (incremental re-runs)

Re-running is incremental: cached zips with matching size are not downloaded again.
Delisted symbols are included on purpose (survivorship-bias-free universe).
"""

from __future__ import annotations

import argparse
import re
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from tqdm import tqdm

from crypto_quant.config import DataCfg, load_data_cfg
from crypto_quant.data.binance_vision import BinanceVision, RemoteFile
from crypto_quant.data.parsers import (
    parse_funding,
    parse_klines,
    parse_metrics,
    parse_metrics_1h,
    parse_premium_klines,
)

SYMBOL_RE = re.compile(r"^[A-Z0-9]+USDT$")
DATE_RE = re.compile(r"(\d{4}-\d{2}(?:-\d{2})?)\.zip$")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    monthly: str | None  # prefix template, {s} = symbol
    daily: str | None
    parser: Callable[[bytes, str], pl.DataFrame]


DATASETS: dict[str, DatasetSpec] = {
    "klines_1h": DatasetSpec(
        "klines_1h",
        "data/futures/um/monthly/klines/{s}/1h/",
        "data/futures/um/daily/klines/{s}/1h/",
        parse_klines,
    ),
    "funding": DatasetSpec(
        "funding", "data/futures/um/monthly/fundingRate/{s}/", None, parse_funding
    ),
    "premium_1h": DatasetSpec(
        "premium_1h",
        "data/futures/um/monthly/premiumIndexKlines/{s}/1h/",
        "data/futures/um/daily/premiumIndexKlines/{s}/1h/",
        parse_premium_klines,
    ),
    "metrics": DatasetSpec(
        "metrics", None, "data/futures/um/daily/metrics/{s}/", parse_metrics
    ),
    "metrics_1h": DatasetSpec(
        "metrics_1h", None, "data/futures/um/daily/metrics/{s}/", parse_metrics_1h
    ),
}


def file_period(f: RemoteFile) -> str:
    m = DATE_RE.search(f.name)
    if not m:
        raise ValueError(f"cannot parse period from {f.name}")
    return m.group(1)


def discover_symbols(bv: BinanceVision) -> list[str]:
    syms: set[str] = set()
    for prefix in ("data/futures/um/monthly/klines/", "data/futures/um/daily/klines/"):
        dirs, _ = bv.list_prefix(prefix)
        for d in dirs:
            s = d.rstrip("/").rsplit("/", 1)[-1]
            if SYMBOL_RE.match(s):
                syms.add(s)
    return sorted(syms)


def select_files(monthly: list[RemoteFile], daily: list[RemoteFile], start: str) -> list[RemoteFile]:
    """Monthly files from ``start``; daily files only for periods after the last monthly file."""
    chosen = [f for f in monthly if file_period(f) >= start]
    last_month = max((file_period(f) for f in monthly), default="")
    for f in daily:
        p = file_period(f)
        if p[:7] >= start and p[:7] > last_month:
            chosen.append(f)
    return chosen


def read_zip(path: Path) -> bytes:
    with zipfile.ZipFile(path) as zf:
        members = [n for n in zf.namelist() if n.endswith(".csv")]
        return b"".join(zf.read(n) for n in members[:1])


def incremental_files(files: list[RemoteFile], old_first, old_last) -> list[RemoteFile]:
    """Keep only files not already covered by existing data.

    Re-fetches the month/day containing ``old_last`` (it may have been partial) and any period
    earlier than ``old_first`` (e.g. ``start`` was moved back).
    """
    first_m = old_first.strftime("%Y-%m")
    last_m, last_d = old_last.strftime("%Y-%m"), old_last.strftime("%Y-%m-%d")
    keep = []
    for f in files:
        p = file_period(f)
        if p[:7] < first_m or (len(p) == 7 and p >= last_m) or (len(p) == 10 and p >= last_d):
            keep.append(f)
    return keep


def _summary(symbol: str, ds: str, df: pl.DataFrame | None, n_files: int) -> dict:
    if df is None or df.height == 0:
        return {"symbol": symbol, "dataset": ds, "rows": 0, "files": n_files}
    return {"symbol": symbol, "dataset": ds, "rows": df.height, "files": n_files,
            "first_ts": df["ts"].min(), "last_ts": df["ts"].max()}


def sync_symbol(
    bv: BinanceVision, cfg: DataCfg, spec: DatasetSpec, symbol: str, full: bool = False
) -> dict:
    dest = cfg.raw_dir / spec.name / f"{symbol}.parquet"
    old = pl.read_parquet(dest) if (dest.exists() and not full) else None
    if old is not None and old.height == 0:
        old = None

    monthly = bv.list_zips(spec.monthly.format(s=symbol)) if spec.monthly else []
    daily = bv.list_zips(spec.daily.format(s=symbol)) if spec.daily else []
    files = select_files(monthly, daily, cfg.start)
    if old is not None:
        files = incremental_files(files, old["ts"].min(), old["ts"].max())
    if not files:
        return _summary(symbol, spec.name, old, 0)

    frames = [old] if old is not None else []
    for f in files:
        path = bv.fetch(f, cfg.cache_dir, verify=cfg.download.verify_checksum)
        if path is None:
            continue
        df = spec.parser(read_zip(path), symbol)
        if df.height:
            frames.append(df)
    if not frames:
        return _summary(symbol, spec.name, None, len(files))

    out = pl.concat(frames, how="vertical_relaxed").unique("ts", keep="last").sort("ts")
    out = out.filter(pl.col("ts").dt.strftime("%Y-%m") >= cfg.start)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")  # atomic replace: never leave a half-written file on Drive
    out.write_parquet(tmp, compression="zstd")
    tmp.replace(dest)
    return _summary(symbol, spec.name, out, len(files))


def run(cfg: DataCfg, full: bool = False) -> pl.DataFrame:
    bv = BinanceVision(timeout_s=cfg.download.timeout_s, retries=cfg.download.retries)
    try:
        symbols = discover_symbols(bv) if cfg.symbols == "all" else list(cfg.symbols)
        print(f"[cq-download] {len(symbols)} symbols, datasets={cfg.datasets}, start={cfg.start}")
        print(f"[cq-download] lake : {cfg.lake_root.resolve()}")
        print(f"[cq-download] cache: {cfg.cache_dir.resolve()}")
        results, errors = [], []
        for ds in cfg.datasets:
            spec = DATASETS[ds]
            with ThreadPoolExecutor(max_workers=cfg.download.workers) as ex:
                futs = {ex.submit(sync_symbol, bv, cfg, spec, s, full): s for s in symbols}
                for fut in tqdm(as_completed(futs), total=len(futs), desc=ds):
                    try:
                        results.append(fut.result())
                    except Exception as e:  # keep going; report at the end
                        errors.append((ds, futs[fut], repr(e)))
    finally:
        bv.close()

    summary = pl.DataFrame(results).filter(pl.col("rows") > 0)
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    sym_path = cfg.raw_dir / "symbols.parquet"
    if sym_path.exists() and summary.height:  # merge so partial runs don't drop other symbols
        prev = pl.read_parquet(sym_path).join(summary.select("symbol", "dataset"),
                                              on=["symbol", "dataset"], how="anti")
        summary = pl.concat([prev, summary], how="diagonal_relaxed")
    summary.sort("dataset", "symbol").write_parquet(sym_path)
    print(f"[cq-download] done: {summary.height} (symbol, dataset) pairs in lake")
    if errors:
        print(f"[cq-download] {len(errors)} errors:")
        for e in errors[:20]:
            print("   ", *e)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--symbols", nargs="+", help="override symbols (default from config)")
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), help="override datasets")
    ap.add_argument("--start", help="override start month, e.g. 2023-01")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--full", action="store_true", help="ignore existing Parquet and rebuild")
    args = ap.parse_args(argv)

    cfg = load_data_cfg(args.config)
    if args.symbols:
        cfg.symbols = [s.upper() for s in args.symbols]
    if args.datasets:
        cfg.datasets = args.datasets
    if args.start:
        cfg.start = args.start
    if args.workers:
        cfg.download.workers = args.workers
    run(cfg, full=args.full)


if __name__ == "__main__":
    main()
