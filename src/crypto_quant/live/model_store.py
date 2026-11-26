"""Versioned model bundle persistence and inference for Strategy v1 (LGBM + Ridge ensemble)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from crypto_quant.live.config import StrategyCfg
from crypto_quant.models.eval import cross_sectional_ic, summarize_ic
from crypto_quant.models.lgbm import DEFAULT_LGBM_PARAMS
from crypto_quant.models.linear import DEFAULT_LAMBDAS, rank_average_ensemble, ridge_fit


@dataclass
class V1ModelBundle:
    """Frozen production model artifact containing both LightGBM and Ridge models."""

    strategy_id: str
    version: str
    feature_hash: str
    rank_features: list[str]
    trained_at: str
    train_end: str
    val_end: str
    booster: lgb.Booster
    ridge_coef: np.ndarray
    ridge_intercept: float
    ridge_lambda: float

    def save(self, model_dir: Path) -> Path:
        model_dir.mkdir(parents=True, exist_ok=True)
        lgb_path = model_dir / "lgbm.txt"
        self.booster.save_model(str(lgb_path))
        meta = {
            "strategy_id": self.strategy_id,
            "version": self.version,
            "feature_hash": self.feature_hash,
            "rank_features": self.rank_features,
            "trained_at": self.trained_at,
            "train_end": self.train_end,
            "val_end": self.val_end,
            "ridge_coef": [float(x) for x in self.ridge_coef],
            "ridge_intercept": float(self.ridge_intercept),
            "ridge_lambda": float(self.ridge_lambda),
        }
        tmp = model_dir / "bundle.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(model_dir / "bundle.json")
        return model_dir

    @classmethod
    def load(cls, model_dir: Path, expected_cfg: StrategyCfg | None = None) -> V1ModelBundle:
        meta = json.loads((model_dir / "bundle.json").read_text(encoding="utf-8"))
        if expected_cfg is not None:
            if meta["strategy_id"] != expected_cfg.strategy_id:
                raise ValueError(f"model strategy_id {meta['strategy_id']} != {expected_cfg.strategy_id}")
            if meta["feature_hash"] != expected_cfg.feature_hash:
                raise ValueError(
                    f"feature hash mismatch: model={meta['feature_hash']} vs cfg={expected_cfg.feature_hash}"
                )
        booster = lgb.Booster(model_file=str(model_dir / "lgbm.txt"))
        return cls(
            strategy_id=meta["strategy_id"],
            version=meta["version"],
            feature_hash=meta["feature_hash"],
            rank_features=list(meta["rank_features"]),
            trained_at=meta["trained_at"],
            train_end=meta["train_end"],
            val_end=meta["val_end"],
            booster=booster,
            ridge_coef=np.asarray(meta["ridge_coef"], dtype=np.float64),
            ridge_intercept=float(meta["ridge_intercept"]),
            ridge_lambda=float(meta["ridge_lambda"]),
        )

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """Predict cross-sectional rank-averaged LGBM + Ridge score for ``(ts, symbol)`` rows."""
        missing = [c for c in self.rank_features if c not in df.columns]
        if missing:
            raise ValueError(f"missing required ranked features: {missing[:5]}")
        x_lgb = df.select(self.rank_features).to_numpy().astype(np.float32)
        x_lin = df.select(
            [pl.col(c).cast(pl.Float64).fill_null(0.0).fill_nan(0.0) for c in self.rank_features]
        ).to_numpy()
        p_lgb = df.select("ts", "symbol").with_columns(
            pl.Series("pred", self.booster.predict(x_lgb), dtype=pl.Float64)
        )
        p_lin = df.select("ts", "symbol").with_columns(
            pl.Series("pred", x_lin @ self.ridge_coef + self.ridge_intercept, dtype=pl.Float64)
        )
        return rank_average_ensemble([p_lgb, p_lin]).select("ts", "symbol", "pred")


def fit_v1_bundle(
    u: pl.DataFrame,
    cfg: StrategyCfg,
    as_of_ts: datetime,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
    min_train_rows: int = 200,
) -> V1ModelBundle:
    """Train a strictly purged ``V1ModelBundle`` using ONLY data whose label settled before ``as_of_ts``.

    Layout:
      ``[start, train_end)`` -> purge -> ``[val_start, val_end)`` -> purge -> ``as_of_ts``
    """
    ms = cfg.ml_sleeve
    purge = timedelta(hours=ms.purge_hours)
    val_end = as_of_ts - purge
    val_start = val_end - timedelta(days=ms.val_days)
    train_end = val_start - purge

    ts_col = pl.col("ts")
    tcol, ecol = ms.target, ms.eval_target
    fcols = cfg.rank_features

    tr = u.filter((ts_col < train_end) & pl.col(tcol).is_not_null())
    va = u.filter((ts_col >= val_start) & (ts_col < val_end) & pl.col(tcol).is_not_null())
    if tr.height < min_train_rows or va.height == 0:
        raise ValueError(f"insufficient training data as_of={as_of_ts}: train={tr.height}, val={va.height}")

    # 1) LightGBM with early stopping on validation window
    x_tr_f = tr.select(fcols).to_numpy().astype(np.float32)
    y_tr_f = tr[tcol].to_numpy().astype(np.float32)
    x_va_f = va.select(fcols).to_numpy().astype(np.float32)
    y_va_f = va[tcol].to_numpy().astype(np.float32)
    dtrain = lgb.Dataset(x_tr_f, label=y_tr_f, feature_name=fcols)
    dval = lgb.Dataset(x_va_f, label=y_va_f, feature_name=fcols, reference=dtrain)
    booster = lgb.train(
        DEFAULT_LGBM_PARAMS,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )

    # 2) Ridge: tune lambda on validation RankIC, refit on train + val
    x_tr = tr.select([pl.col(c).cast(pl.Float64).fill_null(0.0).fill_nan(0.0) for c in fcols]).to_numpy()
    y_tr = tr[tcol].cast(pl.Float64).to_numpy()
    x_va = va.select([pl.col(c).cast(pl.Float64).fill_null(0.0).fill_nan(0.0) for c in fcols]).to_numpy()
    va_eval = ecol if ecol in va.columns else tcol

    best_lam, best_ic = DEFAULT_LAMBDAS[0], -1e18
    for lam in DEFAULT_LAMBDAS:
        c, b = ridge_fit(x_tr, y_tr, lam)
        ev = va.select("ts", "symbol", va_eval).with_columns(pl.Series("pred", x_va @ c + b, dtype=pl.Float64))
        v = summarize_ic(cross_sectional_ic(ev, "pred", va_eval, min_names=5))["rank_ic_mean"]
        ic = float(v) if v is not None and np.isfinite(v) else -1e9
        if ic > best_ic:
            best_lam, best_ic = lam, ic

    trva = pl.concat([tr, va], how="vertical_relaxed")
    x_all = trva.select([pl.col(c).cast(pl.Float64).fill_null(0.0).fill_nan(0.0) for c in fcols]).to_numpy()
    y_all = trva[tcol].cast(pl.Float64).to_numpy()
    coef, icpt = ridge_fit(x_all, y_all, best_lam)

    return V1ModelBundle(
        strategy_id=cfg.strategy_id,
        version=cfg.version,
        feature_hash=cfg.feature_hash,
        rank_features=fcols,
        trained_at=as_of_ts.isoformat(),
        train_end=train_end.isoformat(),
        val_end=val_end.isoformat(),
        booster=booster,
        ridge_coef=coef,
        ridge_intercept=icpt,
        ridge_lambda=best_lam,
    )
