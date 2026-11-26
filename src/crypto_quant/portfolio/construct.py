"""Portfolio construction: convert cross-sectional scores into target weights.

All functions return long-format DataFrames ``(ts, symbol, weight)`` ready to pass directly to
``crypto_quant.backtest.run_backtest``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl


def quantile_weights(
    scores: pl.DataFrame,
    score_col: str = "score",
    q: float = 0.2,
    gross_lev: float = 1.0,
    min_names: int = 10,
) -> pl.DataFrame:
    """Dollar-neutral equal-weight long top-``q`` / short bottom-``q`` portfolio per timestamp.

    Timestamps with fewer than ``min_names`` valid scores are left flat (all 0 weights).
    """
    if not (0 < q <= 0.5):
        raise ValueError("q must be in (0, 0.5]")
    valid = scores.select("ts", "symbol", pl.col(score_col).cast(pl.Float64)).filter(
        pl.col(score_col).is_not_null() & pl.col(score_col).is_finite()
    )
    if valid.height == 0:
        return pl.DataFrame(schema={"ts": scores.schema["ts"], "symbol": pl.Utf8, "weight": pl.Float64})

    ranked = valid.with_columns(
        _n=pl.len().over("ts"),
        _rank=pl.col(score_col).rank(method="ordinal").over("ts"),
    )
    k = (pl.col("_n") * q).floor().cast(pl.Int64)
    w_leg = (gross_lev / 2.0) / k.cast(pl.Float64)

    return (
        ranked.with_columns(
            pl.when((pl.col("_n") < min_names) | (k < 1))
            .then(0.0)
            .when(pl.col("_rank") > pl.col("_n") - k)
            .then(w_leg)
            .when(pl.col("_rank") <= k)
            .then(-w_leg)
            .otherwise(0.0)
            .alias("weight")
        )
        .select("ts", "symbol", "weight")
        .sort("ts", "symbol")
    )


def zscore_weights(
    scores: pl.DataFrame,
    score_col: str = "score",
    vol_col: str | None = None,
    gross_lev: float = 1.0,
    max_weight: float = 0.10,
    z_clip: float = 3.0,
    min_names: int = 10,
) -> pl.DataFrame:
    """Dollar-neutral continuous weights proportional to clipped cross-sectional z-scores.

    Optionally scales raw scores by inverse volatility (``vol_col``), enforces a per-name
    absolute weight cap ``max_weight``, and re-centers to zero net exposure and ``gross_lev``.
    """
    cols = ["ts", "symbol", pl.col(score_col).cast(pl.Float64)]
    if vol_col is not None:
        cols.append(pl.col(vol_col).cast(pl.Float64))
    df = scores.select(*cols).filter(pl.col(score_col).is_not_null() & pl.col(score_col).is_finite())
    if df.height == 0:
        return pl.DataFrame(schema={"ts": scores.schema["ts"], "symbol": pl.Utf8, "weight": pl.Float64})

    out_rows: list[pl.DataFrame] = []
    for _, grp in df.group_by("ts", maintain_order=True):
        s = grp[score_col].to_numpy()
        n = len(s)
        if n < min_names or np.std(s) < 1e-12:
            w = np.zeros(n, dtype=np.float64)
        else:
            z = np.clip((s - np.mean(s)) / np.std(s), -z_clip, z_clip)
            if vol_col is not None:
                v = grp[vol_col].to_numpy()
                med = np.nanmedian(v[v > 0]) if np.any(v > 0) else 1.0
                v = np.where((v > 0) & np.isfinite(v), v, med)
                z = z / v
            # Iteratively demean, scale to gross_lev, and enforce |w| <= max_weight
            w = z - np.mean(z)
            for _ in range(50):
                gross = float(np.abs(w).sum())
                if gross < 1e-12:
                    w = np.zeros(n, dtype=np.float64)
                    break
                w = w * (gross_lev / gross)
                if np.max(np.abs(w)) <= max_weight + 1e-12 and abs(float(w.sum())) <= 1e-12:
                    break
                w = np.clip(w, -max_weight, max_weight)
                w = w - np.mean(w)
            gross = float(np.abs(w).sum())
            if gross > 1e-12:
                w = w * min(1.0, gross_lev / gross)
        out_rows.append(
            pl.DataFrame({"ts": grp["ts"], "symbol": grp["symbol"], "weight": w})
        )
    return pl.concat(out_rows).sort("ts", "symbol")


def smooth_weights(weights: pl.DataFrame, alpha: float = 0.5) -> pl.DataFrame:
    """Exponentially smooth target weights across rebalance timestamps: ``w_t = a * raw_t + (1-a) * w_{t-1}``.

    Reduces turnover when alpha signals are noisy. ``alpha = 1.0`` returns weights unchanged.
    """
    if not (0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if alpha == 1.0 or weights.height == 0:
        return weights

    wide = weights.pivot(on="symbol", index="ts", values="weight", aggregate_function="last").sort("ts")
    ts_col = wide["ts"]
    syms = [c for c in wide.columns if c != "ts"]
    mat = wide.select(syms).fill_null(0.0).to_numpy().astype(np.float64)
    sm = np.empty_like(mat)
    sm[0] = mat[0]
    for t in range(1, len(mat)):
        sm[t] = alpha * mat[t] + (1.0 - alpha) * sm[t - 1]

    out = pl.DataFrame(sm, schema=syms).with_columns(ts_col).unpivot(
        index="ts", variable_name="symbol", value_name="weight"
    )
    return out.sort("ts", "symbol")


def neutralize_weights(
    weights: pl.DataFrame,
    exposures: pl.DataFrame,
    exposure_cols: list[str],
    max_weight: float | None = None,
) -> pl.DataFrame:
    """Project weights per timestamp onto the null-space of ``[1, exposures...]`` (dollar & factor neutral).

    ``exposures`` must contain ``ts, symbol`` plus ``exposure_cols`` (e.g. ``beta_btc_720h``). Missing
    exposures are filled with the cross-sectional median. The original gross leverage is preserved; an
    optional ``max_weight`` cap is applied after re-scaling (which may leave a tiny residual exposure).
    """
    if weights.height == 0:
        return weights
    df = weights.join(exposures.select("ts", "symbol", *exposure_cols), on=["ts", "symbol"], how="left")
    out_parts: list[pl.DataFrame] = []
    for _, grp in df.group_by("ts", maintain_order=True):
        w = grp["weight"].to_numpy().astype(np.float64).copy()
        gross0 = float(np.abs(w).sum())
        n = len(w)
        if gross0 > 1e-12 and n > len(exposure_cols) + 2:
            cols = [np.ones(n)]
            for c in exposure_cols:
                e = grp[c].cast(pl.Float64).to_numpy().astype(np.float64)
                fin = np.isfinite(e)
                med = float(np.median(e[fin])) if fin.any() else 0.0
                cols.append(np.where(fin, e, med))
            x = np.column_stack(cols)
            coef, *_ = np.linalg.lstsq(x, w, rcond=None)
            w = w - x @ coef
            gross = float(np.abs(w).sum())
            w = w * (gross0 / gross) if gross > 1e-12 else np.zeros(n)
            if max_weight is not None:
                w = np.clip(w, -max_weight, max_weight)
        out_parts.append(pl.DataFrame({"ts": grp["ts"], "symbol": grp["symbol"], "weight": w}))
    return pl.concat(out_parts).sort("ts", "symbol")


def blend_weights(
    weight_frames: Sequence[pl.DataFrame],
    blend: Sequence[float] | None = None,
    gross_lev: float | None = 1.0,
    max_weight: float | None = None,
) -> pl.DataFrame:
    """Linearly combine multiple ``(ts, symbol, weight)`` schedules with optional gross re-scaling.

    Missing ``(ts, symbol)`` entries in any sleeve are treated as 0. Set ``gross_lev=None`` to keep
    the natural post-netting gross leverage, or ``gross_lev=1.0`` to re-scale to 1.0x gross.
    """
    if not weight_frames:
        raise ValueError("need at least one weight DataFrame")
    coeffs = list(blend) if blend is not None else [1.0] * len(weight_frames)
    if len(coeffs) != len(weight_frames) or sum(coeffs) <= 0:
        raise ValueError("blend weights must match weight_frames length and sum to > 0")
    tot = float(sum(coeffs))
    ts_dtype = weight_frames[0].schema["ts"]

    parts = [
        wf.select(
            pl.col("ts").cast(ts_dtype),
            "symbol",
            (pl.col("weight").cast(pl.Float64) * (c / tot)).alias("_w"),
        )
        for wf, c in zip(weight_frames, coeffs, strict=True)
    ]
    out = pl.concat(parts).group_by("ts", "symbol").agg(pl.col("_w").sum().alias("weight"))

    if gross_lev is not None:
        g = pl.col("weight").abs().sum().over("ts")
        out = out.with_columns(
            pl.when(g > 1e-12).then(pl.col("weight") * (gross_lev / g)).otherwise(0.0).alias("weight")
        )
    if max_weight is not None:
        out = out.with_columns(pl.col("weight").clip(-max_weight, max_weight).alias("weight"))
    return out.sort("ts", "symbol")


def apply_vol_targeting(
    weights: pl.DataFrame,
    strategy_returns: pl.DataFrame,
    target_vol: float = 0.15,
    lookback_hours: int = 336,
    min_scale: float = 0.25,
    max_scale: float = 1.0,
    bars_per_year: int = 24 * 365,
) -> pl.DataFrame:
    """Strictly causal realized-volatility targeting applied to a target-weight schedule.

    At each rebalance timestamp ``ts``, annualised realised volatility is estimated from
    ``strategy_returns`` strictly **before** ``ts`` (shifted by 1 bar), and weights are scaled by
    ``clip(target_vol / est_vol, min_scale, max_scale)``. With default ``max_scale=1.0`` the risk
    overlay only de-levers during turbulent regimes and never gears up during calm periods.
    """
    if weights.height == 0:
        return weights
    if target_vol <= 0 or min_scale <= 0 or max_scale < min_scale:
        raise ValueError("invalid vol-targeting parameters")

    ts_dtype = weights.schema["ts"]
    min_obs = max(lookback_hours // 2, 24)
    vol_df = (
        strategy_returns.select(
            pl.col("ts").cast(pl.Datetime("ms", "UTC")).alias("_ts_ms"),
            pl.col("ret").cast(pl.Float64),
        )
        .sort("_ts_ms")
        .with_columns(
            (
                pl.col("ret")
                .rolling_std(lookback_hours, min_samples=min_obs)
                .shift(1)
                * (bars_per_year**0.5)
            ).alias("_est_vol")
        )
        .select("_ts_ms", "_est_vol")
    )

    w_ts = (
        weights.select(pl.col("ts").unique().sort())
        .with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")).alias("_ts_ms"))
        .sort("_ts_ms")
        .join_asof(vol_df, on="_ts_ms", strategy="backward")
        .with_columns(
            pl.when(pl.col("_est_vol").is_not_null() & pl.col("_est_vol").is_finite() & (pl.col("_est_vol") > 1e-8))
            .then((target_vol / pl.col("_est_vol")).clip(min_scale, max_scale))
            .otherwise(min(1.0, max_scale))
            .alias("_scale")
        )
        .select(pl.col("ts").cast(ts_dtype), "_scale")
    )
    return (
        weights.join(w_ts, on="ts", how="left")
        .with_columns((pl.col("weight") * pl.col("_scale").fill_null(min(1.0, max_scale))).alias("weight"))
        .drop("_scale")
        .sort("ts", "symbol")
    )


def apply_short_squeeze_guard(
    weights: pl.DataFrame,
    info: pl.DataFrame,
    min_funding_24h: float | None = -0.0015,
    min_basis_24h: float | None = None,
) -> pl.DataFrame:
    """Block short positions on crowded-short symbols (deeply negative 24h funding and/or 24h basis)
    and re-balance remaining shorts to preserve dollar neutrality.
    """
    if weights.height == 0 or (min_funding_24h is None and min_basis_24h is None):
        return weights
    need = ["ts", "symbol"]
    if min_funding_24h is not None and "funding_sum_24h" in info.columns:
        need.append("funding_sum_24h")
    if min_basis_24h is not None and "basis_mean_24h" in info.columns:
        need.append("basis_mean_24h")
    if len(need) == 2:
        return weights

    df = weights.join(info.select(*need), on=["ts", "symbol"], how="left")
    out_parts: list[pl.DataFrame] = []
    for _, grp in df.group_by("ts", maintain_order=True):
        w = grp["weight"].to_numpy().astype(np.float64).copy()
        short_mask = w < 0
        blocked = np.zeros(len(w), dtype=bool)
        if min_funding_24h is not None and "funding_sum_24h" in grp.columns:
            f24 = grp["funding_sum_24h"].fill_null(0.0).to_numpy()
            blocked |= short_mask & (f24 < min_funding_24h)
        if min_basis_24h is not None and "basis_mean_24h" in grp.columns:
            b24 = grp["basis_mean_24h"].fill_null(0.0).to_numpy()
            blocked |= short_mask & (b24 < min_basis_24h)
        if np.any(blocked):
            long_sum = float(w[w > 0].sum())
            w[blocked] = 0.0
            rem = w < 0
            rem_sum = float((-w[rem]).sum())
            if rem_sum > 1e-12 and long_sum > 1e-12:
                w[rem] *= long_sum / rem_sum
            elif rem_sum <= 1e-12:
                w[:] = 0.0
        out_parts.append(pl.DataFrame({"ts": grp["ts"], "symbol": grp["symbol"], "weight": w}))
    return pl.concat(out_parts).sort("ts", "symbol")
