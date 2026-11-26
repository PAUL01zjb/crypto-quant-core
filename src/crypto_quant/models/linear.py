"""Closed-form Ridge walk-forward cross-sectional trainer + rank-average ensembling (P1).

Features are expected to be cross-sectional ranks in ``[-0.5, 0.5]`` (nulls -> 0 = neutral).
The ridge penalty is chosen per fold by validation RankIC; the final model is refit on train+val.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from crypto_quant.labels.targets import WalkForwardSplit
from crypto_quant.models.eval import cross_sectional_ic, summarize_ic
from crypto_quant.models.lgbm import WalkForwardResult

DEFAULT_LAMBDAS: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def _xy(df: pl.DataFrame, fcols: list[str], target_col: str | None) -> tuple[np.ndarray, np.ndarray | None]:
    x = df.select([pl.col(c).cast(pl.Float64).fill_null(0.0).fill_nan(0.0) for c in fcols]).to_numpy()
    y = df[target_col].cast(pl.Float64).to_numpy() if target_col is not None else None
    return x, y


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Ridge with unpenalized intercept; ``lam`` is scaled by sample count (per-row penalty)."""
    mx = x.mean(axis=0)
    my = float(y.mean())
    xc = x - mx
    a = xc.T @ xc + lam * len(y) * np.eye(x.shape[1])
    coef = np.linalg.solve(a, xc.T @ (y - my))
    return coef, my - float(mx @ coef)


def _val_rank_ic(df: pl.DataFrame, pred: np.ndarray, eval_col: str) -> float:
    e = df.select("ts", "symbol", eval_col).with_columns(pl.Series("pred", pred, dtype=pl.Float64))
    v = summarize_ic(cross_sectional_ic(e, "pred", eval_col, min_names=5))["rank_ic_mean"]
    return float(v) if v is not None and np.isfinite(v) else -1e9


def train_ridge_walk_forward(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    splits: Sequence[WalkForwardSplit],
    eval_target_col: str | None = None,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    min_train_rows: int = 200,
) -> WalkForwardResult:
    """Purged walk-forward Ridge; output schema identical to ``train_walk_forward`` (LightGBM)."""
    fcols = list(feature_cols)
    eval_col = eval_target_col or target_col
    ts_col = pl.col("ts")
    preds_list: list[pl.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    coefs: list[np.ndarray] = []

    for sp in splits:
        tr = df.filter((ts_col >= sp.train_start) & (ts_col < sp.train_end) & pl.col(target_col).is_not_null())
        va = df.filter((ts_col >= sp.val_start) & (ts_col < sp.val_end) & pl.col(target_col).is_not_null())
        te = df.filter((ts_col >= sp.test_start) & (ts_col < sp.test_end))
        if tr.height < min_train_rows or va.height == 0 or te.height == 0:
            continue

        x_tr, y_tr = _xy(tr, fcols, target_col)
        x_va, _ = _xy(va, fcols, None)
        best_lam, best_ic = lambdas[0], -1e18
        va_eval = eval_col if eval_col in va.columns else target_col
        for lam in lambdas:
            c, b = ridge_fit(x_tr, y_tr, lam)
            ic = _val_rank_ic(va, x_va @ c + b, va_eval)
            if ic > best_ic:
                best_lam, best_ic = lam, ic

        trva = pl.concat([tr, va], how="vertical_relaxed")
        x_all, y_all = _xy(trva, fcols, target_col)
        coef, icpt = ridge_fit(x_all, y_all, best_lam)
        x_te, _ = _xy(te, fcols, None)
        pred = x_te @ coef + icpt

        fold_pred = te.select("ts", "symbol").with_columns(
            pl.lit(sp.fold, dtype=pl.Int32).alias("fold"),
            pl.Series("pred", pred, dtype=pl.Float64),
        )
        preds_list.append(fold_pred)
        ic_stats = {"ic_mean": float("nan"), "rank_ic_mean": float("nan"), "rank_icir": float("nan")}
        if eval_col in te.columns:
            ev = fold_pred.with_columns(te[eval_col].alias(eval_col))
            ic_stats = summarize_ic(cross_sectional_ic(ev, "pred", eval_col, min_names=5))
        fold_rows.append({
            "fold": sp.fold,
            "train_rows": trva.height,
            "test_rows": te.height,
            "lambda": best_lam,
            "val_rank_ic": best_ic,
            "test_start": sp.test_start,
            "test_end": sp.test_end,
            **{k: ic_stats[k] for k in ("ic_mean", "rank_ic_mean", "rank_icir")},
        })
        coefs.append(coef)

    if not preds_list:
        return WalkForwardResult(
            predictions=pl.DataFrame(
                schema={"ts": df.schema["ts"], "symbol": pl.Utf8, "fold": pl.Int32, "pred": pl.Float64}
            ),
            fold_metrics=pl.DataFrame(),
            feature_importance=pl.DataFrame(schema={"feature": pl.Utf8, "gain_mean": pl.Float64,
                                                    "split_mean": pl.Float64}),
        )
    cm = np.mean(coefs, axis=0)
    imp = pl.DataFrame({
        "feature": fcols,
        "gain_mean": np.abs(cm),      # |mean coef| as importance proxy
        "split_mean": cm,             # signed mean coef
    }).sort("gain_mean", descending=True)
    return WalkForwardResult(
        predictions=pl.concat(preds_list).sort("ts", "symbol"),
        fold_metrics=pl.DataFrame(fold_rows),
        feature_importance=imp,
    )


def rank_average_ensemble(preds: Sequence[pl.DataFrame], weights: Sequence[float] | None = None) -> pl.DataFrame:
    """Average per-timestamp cross-sectional percentile ranks of several ``(ts, symbol, pred)`` frames."""
    if not preds:
        raise ValueError("need at least one prediction frame")
    wts = list(weights) if weights is not None else [1.0] * len(preds)
    base: pl.DataFrame | None = None
    for i, p in enumerate(preds):
        r = p.select(
            "ts",
            "symbol",
            ((pl.col("pred").rank(method="average").over("ts") - 1.0)
             / (pl.len().over("ts") - 1.0).clip(lower_bound=1.0) - 0.5).alias(f"_r{i}"),
        )
        base = r if base is None else base.join(r, on=["ts", "symbol"], how="inner")
    assert base is not None
    tot = float(sum(wts))
    expr = sum(pl.col(f"_r{i}") * (w / tot) for i, w in enumerate(wts))
    return base.select(
        "ts", "symbol", pl.lit(-1, dtype=pl.Int32).alias("fold"), expr.alias("pred")
    ).sort("ts", "symbol")
