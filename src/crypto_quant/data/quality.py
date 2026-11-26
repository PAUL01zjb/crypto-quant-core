"""Data quality report for the raw lake.

Usage::

    uv run cq-quality                 # writes {lake}/reports/data_quality.{md,parquet}

Checks per symbol (1h klines): coverage, missing bars, longest gap, misaligned timestamps,
invalid OHLC, zero-volume bars, extreme close-to-close moves, wick spikes (插针),
recent liquidity and whether the symbol looks delisted.
Funding: interval distribution, extreme rates, gaps.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import polars as pl

from crypto_quant.config import load_data_cfg

EXTREME_RET = 0.30   # |close/prev_close - 1|
SPIKE_WICK = 0.20    # wick length relative to candle body edge
EXTREME_FUNDING = 0.01
DELIST_LAG = timedelta(days=3)


def kline_quality(klines: pl.LazyFrame) -> pl.DataFrame:
    body_hi = pl.max_horizontal("open", "close")
    body_lo = pl.min_horizontal("open", "close")
    lf = (
        klines.sort("symbol", "ts")
        .with_columns(
            gap_h=(pl.col("ts").diff().over("symbol").dt.total_minutes() / 60),
            ret=(pl.col("close") / pl.col("close").shift(1).over("symbol") - 1),
            bad_ohlc=(
                (pl.col("high") < body_hi) | (pl.col("low") > body_lo)
                | (pl.col("low") <= 0) | (pl.col("high") < pl.col("low"))
            ),
            spike=((pl.col("high") / body_hi - 1 > SPIKE_WICK) | (1 - pl.col("low") / body_lo > SPIKE_WICK)),
            misaligned=(pl.col("ts").dt.minute() != 0) | (pl.col("ts").dt.second() != 0),
        )
    )
    df = lf.group_by("symbol").agg(
        first_ts=pl.col("ts").min(),
        last_ts=pl.col("ts").max(),
        rows=pl.len(),
        max_gap_h=pl.col("gap_h").max(),
        misaligned=pl.col("misaligned").sum(),
        bad_ohlc=pl.col("bad_ohlc").sum(),
        zero_volume=(pl.col("volume") <= 0).sum(),
        extreme_ret=(pl.col("ret").abs() > EXTREME_RET).sum(),
        spike_wick=pl.col("spike").sum(),
        # avg daily quote volume over the symbol's final 30 days of data
        adv_30d_usd=pl.col("quote_volume")
        .filter(pl.col("ts") > pl.col("ts").max() - timedelta(days=30))
        .sum() / 30,
    ).collect()

    global_end = df["last_ts"].max()
    return (
        df.with_columns(
            expected=((pl.col("last_ts") - pl.col("first_ts")).dt.total_hours() + 1),
        )
        .with_columns(
            missing=(pl.col("expected") - pl.col("rows")),
            missing_rate=(1 - pl.col("rows") / pl.col("expected")),
            delisted=(pl.col("last_ts") < global_end - DELIST_LAG),
        )
        .sort("adv_30d_usd", descending=True)
    )


def funding_quality(funding: pl.LazyFrame) -> pl.DataFrame:
    return (
        funding.sort("symbol", "ts")
        .with_columns(gap_h=pl.col("ts").diff().over("symbol").dt.total_minutes() / 60)
        .group_by("symbol")
        .agg(
            first_ts=pl.col("ts").min(),
            last_ts=pl.col("ts").max(),
            rows=pl.len(),
            intervals=pl.col("funding_interval_hours").unique().sort().cast(pl.Utf8).str.join("/"),
            max_gap_h=pl.col("gap_h").max(),
            extreme_rate=(pl.col("funding_rate").abs() > EXTREME_FUNDING).sum(),
            mean_rate_bp=pl.col("funding_rate").mean() * 1e4,
        )
        .collect()
        .sort("symbol")
    )


def premium_quality(premium: pl.LazyFrame) -> pl.DataFrame:
    return (
        premium.sort("symbol", "ts")
        .with_columns(gap_h=pl.col("ts").diff().over("symbol").dt.total_minutes() / 60)
        .group_by("symbol")
        .agg(
            first_ts=pl.col("ts").min(),
            last_ts=pl.col("ts").max(),
            rows=pl.len(),
            max_gap_h=pl.col("gap_h").max(),
            extreme_basis=(pl.col("prem_close").abs() > 0.05).sum(),
            mean_basis_bp=pl.col("prem_close").mean() * 1e4,
            std_basis_bp=pl.col("prem_close").std() * 1e4,
        )
        .collect()
        .with_columns(expected=((pl.col("last_ts") - pl.col("first_ts")).dt.total_hours() + 1))
        .with_columns(
            missing=(pl.col("expected") - pl.col("rows")),
            missing_rate=(1 - pl.col("rows") / pl.col("expected")),
        )
        .sort("symbol")
    )


def _md_table(df: pl.DataFrame, n: int = 20) -> str:
    df = df.head(n)
    cols = df.columns
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        cells = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in r]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def build_report(raw_dir: Path, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# 数据质量报告", ""]

    kdir = raw_dir / "klines_1h"
    if any(kdir.glob("*.parquet")):
        kq = kline_quality(pl.scan_parquet(str(kdir / "*.parquet")))
        kq.write_parquet(out_dir / "quality_klines_1h.parquet")
        live = kq.filter(~pl.col("delisted"))
        lines += [
            "## 1h K 线",
            "",
            f"- 币种总数：**{kq.height}**（在交易 {live.height}，已下架/停更 {kq.height - live.height}）",
            f"- 覆盖区间：{kq['first_ts'].min()} → {kq['last_ts'].max()}",
            f"- 总 K 线数：{kq['rows'].sum():,}，缺失 {kq['missing'].sum():,}"
            f"（{kq['missing'].sum() / max(kq['expected'].sum(), 1):.3%}）",
            f"- 异常：OHLC 非法 {kq['bad_ohlc'].sum()}，零成交量 {kq['zero_volume'].sum()}，"
            f"|收益|>{EXTREME_RET:.0%} {kq['extreme_ret'].sum()}，插针 {kq['spike_wick'].sum()}，"
            f"时间未对齐 {kq['misaligned'].sum()}",
            "",
            "### 流动性 Top 20（最近 30 天日均成交额）",
            "",
            _md_table(live.select("symbol", "first_ts", "adv_30d_usd", "missing_rate",
                                  "max_gap_h", "spike_wick", "extreme_ret")),
            "",
            "### 缺失率最高 Top 20",
            "",
            _md_table(kq.sort("missing_rate", descending=True)
                      .select("symbol", "first_ts", "last_ts", "missing", "missing_rate",
                              "max_gap_h", "delisted")),
            "",
            "### 插针最多 Top 20",
            "",
            _md_table(kq.sort("spike_wick", descending=True)
                      .select("symbol", "spike_wick", "extreme_ret", "zero_volume",
                              "adv_30d_usd", "delisted")),
            "",
        ]

    fdir = raw_dir / "funding"
    if any(fdir.glob("*.parquet")):
        fq = funding_quality(pl.scan_parquet(str(fdir / "*.parquet")))
        fq.write_parquet(out_dir / "quality_funding.parquet")
        lines += [
            "## 资金费率",
            "",
            f"- 币种数：**{fq.height}**，记录数 {fq['rows'].sum():,}",
            f"- |费率|>{EXTREME_FUNDING:.0%} 的极端记录：{fq['extreme_rate'].sum()}",
            "",
            "### 结算间隔分布",
            "",
            _md_table(fq.group_by("intervals").len().sort("len", descending=True)),
            "",
            "### 平均费率最高 Top 20（bp / 次）",
            "",
            _md_table(fq.sort("mean_rate_bp", descending=True)
                      .select("symbol", "rows", "intervals", "mean_rate_bp", "extreme_rate")),
            "",
        ]

    pdir = raw_dir / "premium_1h"
    if any(pdir.glob("*.parquet")):
        pq = premium_quality(pl.scan_parquet(str(pdir / "*.parquet")))
        pq.write_parquet(out_dir / "quality_premium_1h.parquet")
        lines += [
            "## 1h 溢价指数（永续-现货基差）",
            "",
            f"- 币种数：**{pq.height}**，总记录数 {pq['rows'].sum():,}，"
            f"缺失 {pq['missing'].sum():,}（{pq['missing'].sum() / max(pq['expected'].sum(), 1):.3%}）",
            f"- 覆盖区间：{pq['first_ts'].min()} → {pq['last_ts'].max()}，"
            f"|基差|>5% 极端记录：{pq['extreme_basis'].sum()}",
            "",
            "### 平均基差波动最大 Top 15（bp）",
            "",
            _md_table(pq.sort("std_basis_bp", descending=True)
                      .select("symbol", "rows", "missing_rate", "mean_basis_bp", "std_basis_bp", "extreme_basis"),
                      n=15),
            "",
        ]

    md = "\n".join(lines)
    (out_dir / "data_quality.md").write_text(md, encoding="utf-8")
    return md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args(argv)
    cfg = load_data_cfg(args.config)
    md = build_report(cfg.raw_dir, cfg.reports_dir)
    print(md)
    print(f"\n[cq-quality] report written to {cfg.reports_dir.resolve()}")


if __name__ == "__main__":
    main()
