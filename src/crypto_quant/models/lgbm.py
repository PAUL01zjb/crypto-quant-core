"""LightGBM walk-forward cross-sectional trainer (P1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from crypto_quant.labels.targets import WalkForwardSplit
from crypto_quant.models.eval import cross_sectional_ic, summarize_ic

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "l2",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": -1,
    "verbose": -1,
    "seed": 42,
}


@dataclass
class WalkForwardResult:
    predictions: pl.DataFrame          # (ts, symbol, fold, pred)
    fold_metrics: pl.DataFrame         # per-fold diagnostics
    feature_importance: pl.DataFrame   # (feature, gain_mean, split_mean)


def train_walk_forward(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    splits: Sequence[WalkForwardSplit],
    eval_target_col: str | None = None,
    params: dict[str, Any] | None = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
    min_train_rows: int = 200,
) -> WalkForwardResult:
    """Train LightGBM on purged walk-forward splits and return strictly OOS predictions."""
    fcols = list(feature_cols)
    eval_col = eval_target_col or target_col
    cfg = {**DEFAULT_LGBM_PARAMS, **(params or {})}

    ts_col = pl.col("ts")
    preds_list: list[pl.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    gains: list[np.ndarray] = []
    splits_imp: list[np.ndarray] = []

    for sp in splits:
        tr = df.filter(
            (ts_col >= sp.train_start) & (ts_col < sp.train_end) & pl.col(target_col).is_not_null()
        )
        va = df.filter(
            (ts_col >= sp.val_start) & (ts_col < sp.val_end) & pl.col(target_col).is_not_null()
        )
        te = df.filter((ts_col >= sp.test_start) & (ts_col < sp.test_end))

        if tr.height < min_train_rows or va.height == 0 or te.height == 0:
            continue

        x_tr = tr.select(fcols).to_numpy().astype(np.float32)
        y_tr = tr[target_col].to_numpy().astype(np.float32)
        x_va = va.select(fcols).to_numpy().astype(np.float32)
        y_va = va[target_col].to_numpy().astype(np.float32)
        x_te = te.select(fcols).to_numpy().astype(np.float32)

        dtrain = lgb.Dataset(x_tr, label=y_tr, feature_name=fcols)
        dval = lgb.Dataset(x_va, label=y_va, feature_name=fcols, reference=dtrain)

        booster = lgb.train(
            cfg,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        pred = booster.predict(x_te, num_iteration=booster.best_iteration)

        fold_pred = te.select("ts", "symbol").with_columns(
            pl.lit(sp.fold, dtype=pl.Int32).alias("fold"),
            pl.Series("pred", pred, dtype=pl.Float64),
        )
        preds_list.append(fold_pred)

        # Evaluate fold OOS IC if eval_col is present
        ic_stats = {"ic_mean": float("nan"), "rank_ic_mean": float("nan"), "rank_icir": float("nan")}
        if eval_col in te.columns:
            eval_df = fold_pred.with_columns(te[eval_col].alias(eval_col))
            ic_stats = summarize_ic(cross_sectional_ic(eval_df, "pred", eval_col, min_names=5))

        fold_rows.append({
            "fold": sp.fold,
            "train_rows": tr.height,
            "val_rows": va.height,
            "test_rows": te.height,
            "best_iter": int(booster.best_iteration or num_boost_round),
            "test_start": sp.test_start,
            "test_end": sp.test_end,
            "ic_mean": ic_stats["ic_mean"],
            "rank_ic_mean": ic_stats["rank_ic_mean"],
            "rank_icir": ic_stats["rank_icir"],
        })
        gains.append(booster.feature_importance(importance_type="gain"))
        splits_imp.append(booster.feature_importance(importance_type="split"))

    if not preds_list:
        empty_pred = pl.DataFrame(
            schema={"ts": df.schema["ts"], "symbol": pl.Utf8, "fold": pl.Int32, "pred": pl.Float64}
        )
        return WalkForwardResult(
            predictions=empty_pred,
            fold_metrics=pl.DataFrame(),
            feature_importance=pl.DataFrame(
                schema={"feature": pl.Utf8, "gain_mean": pl.Float64, "split_mean": pl.Float64}
            ),
        )

    imp_df = (
        pl.DataFrame({
            "feature": fcols,
            "gain_mean": np.mean(gains, axis=0).astype(np.float64),
            "split_mean": np.mean(splits_imp, axis=0).astype(np.float64),
        })
        .sort("gain_mean", descending=True)
    )
    return WalkForwardResult(
        predictions=pl.concat(preds_list).sort("ts", "symbol"),
        fold_metrics=pl.DataFrame(fold_rows),
        feature_importance=imp_df,
    )
