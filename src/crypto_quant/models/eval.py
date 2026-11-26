"""Cross-sectional signal evaluation metrics (IC, RankIC, ICIR, quantile spread)."""

from __future__ import annotations

import numpy as np
import polars as pl


def cross_sectional_ic(
    df: pl.DataFrame,
    score_col: str = "pred",
    target_col: str = "fwd_ret_24h",
    min_names: int = 10,
) -> pl.DataFrame:
    """Compute per-timestamp Pearson IC and Spearman RankIC."""
    valid = (
        df.select(
            "ts",
            pl.col(score_col).cast(pl.Float64).alias("_s"),
            pl.col(target_col).cast(pl.Float64).alias("_y"),
        )
        .filter(
            pl.col("_s").is_not_null()
            & pl.col("_s").is_finite()
            & pl.col("_y").is_not_null()
            & pl.col("_y").is_finite()
        )
        .with_columns(
            _sr=pl.col("_s").rank(method="average").over("ts"),
            _yr=pl.col("_y").rank(method="average").over("ts"),
        )
    )
    return (
        valid.group_by("ts")
        .agg(
            n=pl.len(),
            ic=pl.corr("_s", "_y"),
            rank_ic=pl.corr("_sr", "_yr"),
        )
        .filter(pl.col("n") >= min_names)
        .sort("ts")
    )


def summarize_ic(ic_df: pl.DataFrame) -> dict[str, float]:
    """Summary statistics from :func:`cross_sectional_ic`."""
    ic = ic_df["ic"].drop_nulls().drop_nans().to_numpy()
    ric = ic_df["rank_ic"].drop_nulls().drop_nans().to_numpy()
    if len(ic) == 0:
        return {
            "n_obs": 0,
            "ic_mean": float("nan"),
            "ic_std": float("nan"),
            "icir": float("nan"),
            "rank_ic_mean": float("nan"),
            "rank_ic_std": float("nan"),
            "rank_icir": float("nan"),
            "rank_ic_pos_rate": float("nan"),
        }
    ic_std = float(np.std(ic, ddof=1)) if len(ic) > 1 else 0.0
    ric_std = float(np.std(ric, ddof=1)) if len(ric) > 1 else 0.0
    return {
        "n_obs": int(len(ic)),
        "ic_mean": float(np.mean(ic)),
        "ic_std": ic_std,
        "icir": float(np.mean(ic) / ic_std) if ic_std > 0 else 0.0,
        "rank_ic_mean": float(np.mean(ric)),
        "rank_ic_std": ric_std,
        "rank_icir": float(np.mean(ric) / ric_std) if ric_std > 0 else 0.0,
        "rank_ic_pos_rate": float(np.mean(ric > 0)),
    }


def quantile_returns(
    df: pl.DataFrame,
    score_col: str = "pred",
    target_col: str = "fwd_ret_24h",
    n_quantiles: int = 5,
    min_names: int = 10,
) -> pl.DataFrame:
    """Mean forward return per cross-sectional score quantile (1 = lowest, ``n_quantiles`` = highest)."""
    valid = (
        df.select(
            "ts",
            pl.col(score_col).cast(pl.Float64).alias("_s"),
            pl.col(target_col).cast(pl.Float64).alias("_y"),
        )
        .filter(
            pl.col("_s").is_not_null()
            & pl.col("_s").is_finite()
            & pl.col("_y").is_not_null()
            & pl.col("_y").is_finite()
        )
        .with_columns(
            _n=pl.len().over("ts"),
            _rank=pl.col("_s").rank(method="ordinal").over("ts"),
        )
        .filter(pl.col("_n") >= max(min_names, n_quantiles))
        .with_columns(
            (
                ((pl.col("_rank") - 1) * n_quantiles // pl.col("_n")) + 1
            ).cast(pl.Int64).alias("quantile")
        )
    )
    per_ts = valid.group_by("ts", "quantile").agg(ret=pl.col("_y").mean())
    return (
        per_ts.group_by("quantile")
        .agg(mean_ret=pl.col("ret").mean(), std_ret=pl.col("ret").std(), n_ts=pl.len())
        .sort("quantile")
    )
