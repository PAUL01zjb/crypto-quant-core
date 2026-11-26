"""Parsers for data.binance.vision CSV files.

Quirks handled:
- Older kline files have no header row, newer ones do.
- Timestamps are epoch milliseconds, but some newer datasets use microseconds.
- Funding ``calc_time`` carries a few ms of jitter (e.g. ...001); it is rounded to the second.
"""

from __future__ import annotations

import io

import polars as pl

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
FUNDING_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]
METRICS_COLS = [
    "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
]


def _has_header(data: bytes) -> bool:
    first = data.lstrip()[:1]
    return not (first.isdigit() or first == b"-")


def epoch_to_utc(col: str) -> pl.Expr:
    """Epoch ms/us integer -> tz-aware UTC datetime (ms precision)."""
    c = pl.col(col).cast(pl.Int64)
    ms = pl.when(c > 10**14).then(c // 1000).otherwise(c)
    return pl.from_epoch(ms, time_unit="ms").dt.replace_time_zone("UTC")


def _read(data: bytes, cols: list[str]) -> pl.DataFrame:
    if not data.strip():
        return pl.DataFrame(schema={c: pl.Utf8 for c in cols})
    return pl.read_csv(
        io.BytesIO(data),
        has_header=_has_header(data),
        new_columns=cols,
        infer_schema_length=0,  # read as strings, cast explicitly below
    )


def parse_klines(data: bytes, symbol: str) -> pl.DataFrame:
    df = _read(data, KLINE_COLS)
    floats = ["open", "high", "low", "close", "volume", "quote_volume",
              "taker_buy_volume", "taker_buy_quote_volume"]
    return df.select(
        pl.lit(symbol).alias("symbol"),
        epoch_to_utc("open_time").alias("ts"),
        *[pl.col(c).cast(pl.Float64) for c in floats],
        pl.col("count").cast(pl.Int64).alias("trades"),
    )


def parse_funding(data: bytes, symbol: str) -> pl.DataFrame:
    df = _read(data, FUNDING_COLS)
    return df.select(
        pl.lit(symbol).alias("symbol"),
        epoch_to_utc("calc_time").dt.round("1s").alias("ts"),
        pl.col("funding_interval_hours").cast(pl.Int16),
        pl.col("last_funding_rate").cast(pl.Float64).alias("funding_rate"),
    )


def parse_metrics(data: bytes, symbol: str) -> pl.DataFrame:
    df = _read(data, METRICS_COLS)
    floats = METRICS_COLS[2:]
    return df.select(
        pl.lit(symbol).alias("symbol"),
        pl.col("create_time")
        .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms")
        .dt.replace_time_zone("UTC")
        .alias("ts"),
        *[pl.col(c).cast(pl.Float64, strict=False) for c in floats],
    )


def parse_premium_klines(data: bytes, symbol: str) -> pl.DataFrame:
    """Parse Binance Vision 1h premiumIndexKlines (perpetual-vs-spot basis in fractional units)."""
    df = _read(data, KLINE_COLS)
    return df.select(
        pl.lit(symbol).alias("symbol"),
        epoch_to_utc("open_time").alias("ts"),
        pl.col("open").cast(pl.Float64).alias("prem_open"),
        pl.col("high").cast(pl.Float64).alias("prem_high"),
        pl.col("low").cast(pl.Float64).alias("prem_low"),
        pl.col("close").cast(pl.Float64).alias("prem_close"),
    )


def parse_metrics_1h(data: bytes, symbol: str) -> pl.DataFrame:
    """Parse 5m Binance UM metrics (OI & long/short ratios) and aggregate causally to 1h bars."""
    df = parse_metrics(data, symbol)
    if df.height == 0:
        return pl.DataFrame(
            schema={
                "symbol": pl.Utf8,
                "ts": pl.Datetime("ms", "UTC"),
                "oi": pl.Float64,
                "oi_value_usd": pl.Float64,
                "top_ls_count": pl.Float64,
                "top_ls_pos": pl.Float64,
                "global_ls_count": pl.Float64,
                "taker_ls_vol_ratio": pl.Float64,
            }
        )
    return (
        df.sort("ts")
        .with_columns(pl.col("ts").dt.truncate("1h").alias("ts"))
        .group_by("symbol", "ts")
        .agg(
            pl.col("sum_open_interest").last().alias("oi"),
            pl.col("sum_open_interest_value").last().alias("oi_value_usd"),
            pl.col("count_toptrader_long_short_ratio").last().alias("top_ls_count"),
            pl.col("sum_toptrader_long_short_ratio").last().alias("top_ls_pos"),
            pl.col("count_long_short_ratio").last().alias("global_ls_count"),
            pl.col("sum_taker_long_short_vol_ratio").mean().alias("taker_ls_vol_ratio"),
        )
        .sort("ts")
    )
