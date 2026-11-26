"""Unit tests for causal demo feature pipeline, purged walk-forward splits, ML & portfolio modules."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from crypto_quant.features import build_features, cs_rank, cs_zscore, feature_columns
from crypto_quant.labels import add_forward_labels, walk_forward_splits
from crypto_quant.models import (
    cross_sectional_ic,
    rank_average_ensemble,
    summarize_ic,
    train_ridge_walk_forward,
    train_walk_forward,
)
from crypto_quant.portfolio import apply_vol_targeting, blend_weights, quantile_weights, smooth_weights, zscore_weights

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _synth_klines(n_hours: int = 860, symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")) -> pl.DataFrame:
    rng = np.random.default_rng(42)
    frames = []
    ts_list = [T0 + timedelta(hours=i) for i in range(n_hours)]
    for idx, sym in enumerate(symbols):
        rets = rng.normal(0.0001 * (idx - 1), 0.012, size=n_hours)
        close = 100.0 * np.cumprod(1.0 + rets)
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.01, size=n_hours))
        low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.01, size=n_hours))
        qv = rng.uniform(1e6, 5e6, size=n_hours) * (1.0 + 0.1 * idx)
        vol = qv / close
        frames.append(
            pl.DataFrame({
                "symbol": [sym] * n_hours,
                "ts": ts_list,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "quote_volume": qv,
                "trades": rng.integers(500, 5000, size=n_hours),
                "taker_buy_quote_volume": qv * rng.uniform(0.4, 0.6, size=n_hours),
            }).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))
        )
    return pl.concat(frames, how="vertical_relaxed")


def test_demo_features_are_strictly_causal():
    kl = _synth_klines(400, ("BTCUSDT", "ETHUSDT"))
    full = build_features(kl)
    fcols = feature_columns(full)
    assert len(fcols) == 12

    # Mutating future bars (> cutoff) must never alter any feature at or before cutoff
    cutoff = T0 + timedelta(hours=250)
    kl_mut = kl.with_columns(
        pl.when(pl.col("ts") > cutoff).then(pl.col("close") * 5.0).otherwise(pl.col("close")).alias("close")
    )
    mut = build_features(kl_mut)
    lhs = full.filter(pl.col("ts") <= cutoff).sort("symbol", "ts")
    rhs = mut.filter(pl.col("ts") <= cutoff).sort("symbol", "ts")
    for c in fcols:
        a = lhs[c].to_numpy()
        b = rhs[c].to_numpy()
        mask = np.isfinite(a) & np.isfinite(b)
        np.testing.assert_allclose(a[mask], b[mask], rtol=1e-12, atol=1e-12)


def test_purged_walk_forward_ml_and_portfolio_construction():
    syms = tuple(f"S{i}USDT" for i in range(12))
    kl = _synth_klines(300, syms)
    feat = build_features(kl)
    fcols = feature_columns(feat)
    feat = cs_rank(cs_zscore(feat, fcols[:2]), fcols, suffix="_rank")
    labeled = add_forward_labels(feat, horizon_h=24, delay_h=1)
    assert "fwd_ret_24h" in labeled.columns and "y_net_rank_24h" in labeled.columns

    # Purged walk-forward gap verification
    splits = walk_forward_splits(
        start=T0,
        end=T0 + timedelta(days=500),
        train_days=200,
        val_days=60,
        test_days=60,
        purge_hours=73,
        expanding=True,
    )
    assert len(splits) >= 3
    for sp in splits:
        assert (sp.val_start - sp.train_end) >= timedelta(hours=73)
        assert (sp.test_start - sp.val_end) >= timedelta(hours=73)

    # Synthetic cross-sectional ML + Ridge ensemble + portfolio helpers
    rng = np.random.default_rng(11)
    rows = []
    for d in range(180):
        ts = T0 + timedelta(days=d)
        for s in syms:
            f0, f1 = float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5))
            y = 0.6 * f0 - 0.3 * f1 + float(rng.normal(0, 0.2))
            rows.append({"ts": ts, "symbol": s, "f0_rank": f0, "f1_rank": f1, "y": y, "vol_24h": 0.02})
    df = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))
    sp_small = walk_forward_splits(
        start=T0, end=T0 + timedelta(days=179), train_days=90, val_days=30, test_days=30, purge_hours=24
    )
    wf_l = train_walk_forward(df, ["f0_rank", "f1_rank"], "y", sp_small, num_boost_round=20)
    wf_r = train_ridge_walk_forward(df, ["f0_rank", "f1_rank"], "y", sp_small)
    ens = rank_average_ensemble([wf_l.predictions, wf_r.predictions])
    ev = ens.join(df.select("ts", "symbol", "y", "vol_24h"), on=["ts", "symbol"], how="inner")
    ic = summarize_ic(cross_sectional_ic(ev, "pred", "y"))
    assert ic["rank_ic_mean"] > 0.3

    wq = quantile_weights(ev, score_col="pred", gross_lev=1.0)
    wz = zscore_weights(ev, score_col="pred", vol_col="vol_24h", gross_lev=1.0, max_weight=0.15)
    ws = smooth_weights(wz, alpha=0.3)
    wb = blend_weights([wq, ws], [0.5, 0.5], gross_lev=1.0, max_weight=0.15)
    assert wb["weight"].abs().max() <= 0.15 + 1e-9

    # Vol targeting stays bounded
    eq_r = pl.DataFrame({
        "ts": [T0 + timedelta(hours=i) for i in range(400)],
        "ret": rng.normal(0.0, 0.01, 400),
    }).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))
    w_vt = apply_vol_targeting(wb, eq_r, target_vol=0.15, lookback_hours=168, min_scale=0.25, max_scale=1.0)
    assert w_vt.height == wb.height
    w0 = wb.filter(pl.col("ts") == wb["ts"][0])["weight"]
    assert 0.5 < float(w0.abs().sum()) <= 1.0 + 1e-6
    assert abs(float(w0.sum())) < 0.05
