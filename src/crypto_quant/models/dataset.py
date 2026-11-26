"""Generic daily cross-sectional dataset builder for walk-forward training & replay."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from crypto_quant.data.universe import is_crypto_symbol
from crypto_quant.features import build_features, cs_rank, feature_columns
from crypto_quant.labels import add_forward_labels


def build_daily_research_table(
    raw_dir: Path,
    horizons: tuple[int, ...] = (24, 72, 168),
    delay_h: int = 1,
    rebalance_hour: int = 0,
    pure_crypto: bool = True,
    market_symbol: str | None = None,
    use_premium: bool = False,
    use_metrics: bool = False,
) -> tuple[pl.DataFrame, list[str]]:
    """Stream per-symbol 1h klines + funding (+ optional premium/metrics) into a daily table."""
    kdir = raw_dir / "klines_1h"
    fdir = raw_dir / "funding"
    pdir = raw_dir / "premium_1h"
    mdir = raw_dir / "metrics_1h"
    empty_prem = pl.DataFrame(schema={"symbol": pl.Utf8, "ts": pl.Datetime("ms", "UTC"), "prem_close": pl.Float64})
    empty_mt = pl.DataFrame(
        schema={
            "symbol": pl.Utf8,
            "ts": pl.Datetime("ms", "UTC"),
            "oi_value_usd": pl.Float64,
            "top_ls_pos": pl.Float64,
            "global_ls_count": pl.Float64,
            "taker_ls_vol_ratio": pl.Float64,
        }
    )
    kfiles = sorted(kdir.glob("*.parquet"))
    if not kfiles:
        raise FileNotFoundError(f"no klines under {kdir}")
    market = None
    if market_symbol is not None:
        market = pl.read_parquet(kdir / f"{market_symbol}.parquet").select("ts", "close")

    frames: list[pl.DataFrame] = []
    raw_fcols: list[str] = []
    for kf in kfiles:
        sym = kf.stem
        if pure_crypto and not is_crypto_symbol(sym):
            continue
        kl = pl.read_parquet(kf)
        if kl.height < 48:
            continue
        ff = fdir / f"{sym}.parquet"
        fn = pl.read_parquet(ff) if ff.exists() else None
        pm: pl.DataFrame | None = None
        if use_premium:
            pf = pdir / f"{sym}.parquet"
            pm = pl.read_parquet(pf) if pf.exists() else empty_prem
        mt: pl.DataFrame | None = None
        if use_metrics:
            mf = mdir / f"{sym}.parquet"
            mt = pl.read_parquet(mf) if mf.exists() else empty_mt
        feat = build_features(kl, fn, market=market, premium=pm, metrics=mt)
        if not raw_fcols:
            raw_fcols = feature_columns(feat)
        for h in horizons:
            feat = add_forward_labels(feat, horizon_h=h, delay_h=delay_h, funding=fn)
            feat = feat.drop(f"y_excess_{h}h", f"y_rank_{h}h", f"y_net_excess_{h}h", f"y_net_rank_{h}h")
        daily = feat.filter(pl.col("ts").dt.hour() == rebalance_hour)
        if daily.height > 0:
            frames.append(daily)

    df = pl.concat(frames, how="vertical_relaxed").sort("ts", "symbol")
    return df, raw_fcols


def add_cs_targets_for_universe(
    df: pl.DataFrame,
    raw_fcols: list[str],
    universe_n: int,
    horizons: tuple[int, ...] = (24, 72, 168),
) -> pl.DataFrame:
    """Filter point-in-time Top-N by 30d ADV, then compute CS ranked features and targets."""
    u = (
        df.filter(pl.col("log_adv_30d").is_not_null() & (pl.col("log_adv_30d") > 0))
        .with_columns(_liq_rank=pl.col("log_adv_30d").rank(method="ordinal", descending=True).over("ts"))
        .filter(pl.col("_liq_rank") <= universe_n)
        .drop("_liq_rank")
    )
    u = cs_rank(u, raw_fcols, suffix="_rank")
    target_exprs: list[pl.Expr] = []
    for h in horizons:
        for prefix, col in [("", f"fwd_ret_{h}h"), ("net_", f"fwd_net_ret_{h}h")]:
            vadj = pl.col(col) / pl.col("vol_24h").clip(lower_bound=1e-4)
            target_exprs.extend([
                (pl.col(col) - pl.col(col).median().over("ts")).alias(f"y_{prefix}excess_{h}h"),
                (vadj - vadj.median().over("ts")).clip(-5.0, 5.0).alias(f"y_{prefix}vadj_{h}h"),
            ])
    return u.with_columns(target_exprs)
