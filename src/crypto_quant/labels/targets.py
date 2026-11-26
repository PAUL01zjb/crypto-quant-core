"""Forward-return labels (price & funding-adjusted net return) and purged walk-forward splits (P1).

Timeline convention (matching ``crypto_quant.backtest.engine``):

    At bar ``ts`` (close observed at ``ts + 1h``), a signal is generated.
    With execution ``delay_h`` (default 1) and holding ``horizon_h`` (e.g. 24):
    - entry price is ``close`` at bar ``ts + delay_h``
    - exit  price is ``close`` at bar ``ts + delay_h + horizon_h``
    - ``fwd_ret = close(ts + delay_h + horizon_h) / close(ts + delay_h) - 1``
    - ``fwd_funding = sum of funding_rate settled strictly after entry and up to exit``
    - ``fwd_net_ret = fwd_ret - fwd_funding``  (long pays positive funding; short receives it)

Joining by exact UTC timestamp (rather than row shift) prevents missing bars or delistings
from silently stretching the label horizon.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl


def _cs_targets(col: str, excess_name: str, rank_name: str) -> list[pl.Expr]:
    cnt = pl.col(col).count().over("ts")
    r = pl.col(col).rank(method="average").over("ts")
    return [
        (pl.col(col) - pl.col(col).median().over("ts")).alias(excess_name),
        pl.when(cnt > 1)
        .then((r - 1.0) / (cnt - 1.0) - 0.5)
        .when(pl.col(col).is_not_null())
        .then(0.0)
        .otherwise(None)
        .alias(rank_name),
    ]


def add_forward_labels(
    df: pl.DataFrame,
    horizon_h: int = 24,
    delay_h: int = 1,
    funding: pl.DataFrame | None = None,
    clip_ret: float | None = 1.0,
) -> pl.DataFrame:
    """Attach exact calendar-time forward return, funding-adjusted net return, and CS targets.

    Requires ``symbol, ts, close`` in ``df``. Always adds:
    - ``fwd_ret_{horizon_h}h``: raw forward price return
    - ``y_excess_{horizon_h}h``: ``fwd_ret - cross-sectional median``
    - ``y_rank_{horizon_h}h``: cross-sectional percentile rank in ``[-0.5, 0.5]``

    Also adds funding-adjusted columns (equal to price return when ``funding`` is None/empty):
    - ``fwd_funding_{horizon_h}h``: cumulative funding rate over ``(ts + delay, ts + delay + horizon]``
    - ``fwd_net_ret_{horizon_h}h``: ``fwd_ret - fwd_funding``
    - ``y_net_excess_{horizon_h}h``: cross-sectional excess net return
    - ``y_net_rank_{horizon_h}h``: cross-sectional rank of net return in ``[-0.5, 0.5]``
    """
    if horizon_h <= 0:
        raise ValueError("horizon_h must be > 0")
    if delay_h < 0:
        raise ValueError("delay_h must be >= 0")

    base = df.with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))
    prices = base.select("symbol", "ts", pl.col("close").cast(pl.Float64))

    entry = prices.select(
        "symbol",
        (pl.col("ts") - pl.duration(hours=delay_h)).alias("ts"),
        pl.col("close").alias("_entry_close"),
    )
    exit_ = prices.select(
        "symbol",
        (pl.col("ts") - pl.duration(hours=delay_h + horizon_h)).alias("ts"),
        pl.col("close").alias("_exit_close"),
    )

    ret_col = f"fwd_ret_{horizon_h}h"
    fund_col = f"fwd_funding_{horizon_h}h"
    net_col = f"fwd_net_ret_{horizon_h}h"

    out = base.join(entry, on=["symbol", "ts"], how="left").join(exit_, on=["symbol", "ts"], how="left")
    raw_ret = (
        pl.when((pl.col("_entry_close") > 0) & pl.col("_exit_close").is_not_null())
        .then(pl.col("_exit_close") / pl.col("_entry_close") - 1.0)
        .otherwise(None)
    )
    if clip_ret is not None:
        raw_ret = raw_ret.clip(-clip_ret, clip_ret)
    out = out.with_columns(raw_ret.alias(ret_col)).drop("_entry_close", "_exit_close")

    # Exact cumulative funding over (ts + delay_h, ts + delay_h + horizon_h]
    if funding is not None and funding.height > 0:
        f_cum = (
            funding.select(
                "symbol",
                (
                    pl.col("ts").cast(pl.Datetime("ms", "UTC")).dt.truncate("1h")
                    - pl.duration(hours=1)
                ).alias("_f_ts"),
                pl.col("funding_rate").cast(pl.Float64),
            )
            .group_by("symbol", "_f_ts")
            .agg(pl.col("funding_rate").sum())
            .sort("symbol", "_f_ts")
            .with_columns(pl.col("funding_rate").cum_sum().over("symbol").alias("_cum_f"))
            .select("symbol", "_f_ts", "_cum_f")
        )
        out = (
            out.with_columns(
                (pl.col("ts") + pl.duration(hours=delay_h)).alias("_t_entry"),
                (pl.col("ts") + pl.duration(hours=delay_h + horizon_h)).alias("_t_exit"),
            )
            .sort("symbol", "_t_entry")
            .join_asof(
                f_cum.rename({"_f_ts": "_f_ts_e", "_cum_f": "_cum_entry"}),
                left_on="_t_entry",
                right_on="_f_ts_e",
                by="symbol",
                strategy="backward",
                check_sortedness=False,
            )
            .sort("symbol", "_t_exit")
            .join_asof(
                f_cum.rename({"_f_ts": "_f_ts_x", "_cum_f": "_cum_exit"}),
                left_on="_t_exit",
                right_on="_f_ts_x",
                by="symbol",
                strategy="backward",
                check_sortedness=False,
            )
            .with_columns(
                pl.when(pl.col(ret_col).is_not_null())
                .then(pl.col("_cum_exit").fill_null(0.0) - pl.col("_cum_entry").fill_null(0.0))
                .otherwise(None)
                .alias(fund_col)
            )
            .drop("_t_entry", "_t_exit", "_f_ts_e", "_f_ts_x", "_cum_entry", "_cum_exit")
            .sort("symbol", "ts")
        )
    else:
        out = out.with_columns(
            pl.when(pl.col(ret_col).is_not_null()).then(0.0).otherwise(None).alias(fund_col)
        )

    net_expr = pl.col(ret_col) - pl.col(fund_col)
    if clip_ret is not None:
        net_expr = net_expr.clip(-clip_ret, clip_ret)
    out = out.with_columns(net_expr.alias(net_col))

    return out.with_columns(
        *_cs_targets(ret_col, f"y_excess_{horizon_h}h", f"y_rank_{horizon_h}h"),
        *_cs_targets(net_col, f"y_net_excess_{horizon_h}h", f"y_net_rank_{horizon_h}h"),
    )


@dataclass(frozen=True)
class WalkForwardSplit:
    """Single walk-forward fold with explicit purge gaps between train, val, and test."""

    fold: int
    train_start: datetime
    train_end: datetime    # exclusive
    val_start: datetime
    val_end: datetime      # exclusive
    test_start: datetime
    test_end: datetime     # exclusive


def walk_forward_splits(
    start: datetime,
    end: datetime,
    train_days: int = 365,
    val_days: int = 60,
    test_days: int = 60,
    step_days: int | None = None,
    purge_hours: int = 25,
    expanding: bool = True,
) -> list[WalkForwardSplit]:
    """Generate purged walk-forward (train, val, test) splits over ``[start, end)``.

    Guarantees:
    - ``train_end + purge_hours <= val_start``
    - ``val_end + purge_hours <= test_start``
    so no label in train overlaps val, and no label in val overlaps test.
    """
    if step_days is None:
        step_days = test_days
    if min(train_days, val_days, test_days, step_days) <= 0:
        raise ValueError("day durations must be > 0")
    if purge_hours < 0:
        raise ValueError("purge_hours must be >= 0")

    purge = timedelta(hours=purge_hours)
    d_train = timedelta(days=train_days)
    d_val = timedelta(days=val_days)
    d_test = timedelta(days=test_days)
    d_step = timedelta(days=step_days)

    splits: list[WalkForwardSplit] = []
    fold = 0
    cursor = start + d_train
    while True:
        train_start = start if expanding else cursor - d_train
        train_end = cursor
        val_start = train_end + purge
        val_end = val_start + d_val
        test_start = val_end + purge
        test_end = test_start + d_test
        if test_start >= end:
            break
        splits.append(
            WalkForwardSplit(
                fold=fold,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=min(test_end, end),
            )
        )
        fold += 1
        cursor += d_step
    return splits
