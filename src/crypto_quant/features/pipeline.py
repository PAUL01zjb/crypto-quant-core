"""Strictly causal feature pipeline with generic textbook OHLCV & funding demo features.

Every expression uses only observations at or before timestamp ``t`` (no look-ahead).
In production, extend ``build_features`` with your own custom alpha factors while reusing
the downstream walk-forward trainer, backtester, risk gate, and paper ledger unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

EPS = 1e-12
RET_WINDOWS = (1, 4, 12, 24, 72, 168)
VOL_WINDOWS = (24, 168)


def _safe_div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den.abs() > EPS).then(num / den).otherwise(None)


def build_features(
    klines: pl.DataFrame,
    funding: pl.DataFrame | None = None,
    *,
    market: pl.DataFrame | None = None,
    premium: pl.DataFrame | None = None,
    metrics: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build strictly causal textbook demo features from 1h USDT-M klines + optional funding.

    Optional ``market``, ``premium``, and ``metrics`` keyword arguments are preserved in the
    public interface so private alpha extensions can plug directly into the framework.
    """
    _ = (market, premium, metrics)  # hook points for custom private alpha extensions

    df = (
        klines.select(
            "symbol",
            pl.col("ts").cast(pl.Datetime("ms", "UTC")),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("quote_volume").cast(pl.Float64),
            pl.col("trades").cast(pl.Int64),
            pl.col("taker_buy_quote_volume").cast(pl.Float64),
        )
        .unique(["symbol", "ts"], keep="last")
        .sort("symbol", "ts")
    )

    if funding is not None and funding.height > 0:
        # Funding settled at exact hour H is realized at close of bar H-1 (no look-ahead)
        f = (
            funding.select(
                "symbol",
                (pl.col("ts").cast(pl.Datetime("ms", "UTC")).dt.truncate("1h") - pl.duration(hours=1)).alias("ts"),
                pl.col("funding_rate").cast(pl.Float64),
            )
            .group_by(["symbol", "ts"])
            .agg(pl.col("funding_rate").sum())
        )
        df = df.join(f, on=["symbol", "ts"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("funding_rate"))

    ret_exprs = [
        _safe_div(pl.col("close"), pl.col("close").shift(w).over("symbol")).sub(1.0).alias(f"ret_{w}h")
        for w in RET_WINDOWS
    ]
    df = df.with_columns(
        *ret_exprs,
        _safe_div(pl.col("high") - pl.col("low"), pl.col("close")).alias("hl_range_1h"),
        pl.col("funding_rate").fill_null(0.0).alias("_fund_bar"),
    )

    vol_exprs = [
        pl.col("ret_1h").rolling_std(w, min_samples=max(w // 2, 2)).over("symbol").alias(f"vol_{w}h")
        for w in VOL_WINDOWS
    ]
    df = df.with_columns(
        *vol_exprs,
        pl.col("hl_range_1h").rolling_mean(24, min_samples=12).over("symbol").alias("hl_range_24h"),
        pl.col("quote_volume").rolling_mean(168, min_samples=48).over("symbol").log1p().alias("log_adv_7d"),
        pl.col("quote_volume").rolling_mean(720, min_samples=168).over("symbol").log1p().alias("log_adv_30d"),
        pl.col("_fund_bar").rolling_sum(24, min_samples=1).over("symbol").alias("funding_sum_24h"),
    )

    keep_meta = ["symbol", "ts", "close", "quote_volume"]
    drop_raw = [
        "open",
        "high",
        "low",
        "volume",
        "taker_buy_quote_volume",
        "trades",
        "funding_rate",
        "hl_range_1h",
        "_fund_bar",
    ]
    feat_cols = [c for c in df.columns if c not in keep_meta and c not in drop_raw]
    return df.select(*keep_meta, *feat_cols)


def feature_columns(df: pl.DataFrame) -> list[str]:
    """Return all engineered feature column names (excluding metadata and label columns)."""
    meta = {"symbol", "ts", "close", "quote_volume"}
    return [c for c in df.columns if c not in meta and not c.startswith("y_") and not c.startswith("fwd_")]


def cs_rank(df: pl.DataFrame, cols: Sequence[str], suffix: str = "_rank") -> pl.DataFrame:
    """Cross-sectional percentile rank in ``[-0.5, 0.5]`` per timestamp ``ts``."""
    exprs = []
    for c in cols:
        cnt = pl.col(c).count().over("ts")
        r = pl.col(c).rank(method="average").over("ts")
        exprs.append(pl.when(cnt > 1).then((r - 1.0) / (cnt - 1.0) - 0.5).otherwise(0.0).alias(f"{c}{suffix}"))
    return df.with_columns(exprs)


def cs_zscore(df: pl.DataFrame, cols: Sequence[str], clip: float = 3.0, suffix: str = "_z") -> pl.DataFrame:
    """Cross-sectional z-score per timestamp ``ts`` clipped to ``[-clip, clip]``."""
    exprs = []
    for c in cols:
        mu = pl.col(c).mean().over("ts")
        sd = pl.col(c).std().over("ts")
        exprs.append(
            pl.when(sd > EPS)
            .then(((pl.col(c) - mu) / sd).clip(-clip, clip))
            .otherwise(0.0)
            .alias(f"{c}{suffix}")
        )
    return df.with_columns(exprs)
