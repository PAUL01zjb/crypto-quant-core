"""Frozen strategy configuration loader for paper & live trading (P2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class UniverseCfg:
    top_n: int
    pure_crypto: bool
    market_symbol: str
    rebalance_hour_utc: int
    min_active_names: int
    history_lookback_hours: int
    use_metrics: bool = False


@dataclass(frozen=True)
class MLSleeveCfg:
    horizon_h: int
    delay_h: int
    target: str
    eval_target: str
    retrain_every_days: int
    min_train_days: int
    val_days: int
    purge_hours: int
    smooth_alpha: float


@dataclass(frozen=True)
class FlowSleeveCfg:
    feature: str
    smooth_alpha: float


@dataclass(frozen=True)
class CrowdingSleeveCfg:
    feature: str
    sign: float = -1.0
    smooth_alpha: float = 0.3


@dataclass(frozen=True)
class PortfolioCfg:
    blend_ml: float
    blend_flow: float
    gross_lev: float
    max_weight: float
    min_funding_24h: float
    vol_target: float
    vol_lookback_hours: int
    vol_min_scale: float
    vol_max_scale: float
    blend_crowding: float = 0.0


@dataclass(frozen=True)
class CostsCfg:
    fee_bps: float
    slippage_bps: float
    funding: bool


@dataclass(frozen=True)
class RiskLimitsCfg:
    max_single_weight: float
    max_gross_lev: float
    max_net_exposure: float
    max_stale_hours: int
    max_daily_drawdown_halt: float
    initial_capital_usd: float


@dataclass(frozen=True)
class StrategyCfg:
    strategy_id: str
    version: str
    features: tuple[str, ...]
    universe: UniverseCfg
    ml_sleeve: MLSleeveCfg
    flow_sleeve: FlowSleeveCfg
    portfolio: PortfolioCfg
    costs: CostsCfg
    risk_limits: RiskLimitsCfg
    crowding_sleeve: CrowdingSleeveCfg | None = None

    @property
    def rank_features(self) -> list[str]:
        return [f"{c}_rank" for c in self.features]

    @property
    def feature_hash(self) -> str:
        """Stable SHA256 digest of the ordered frozen feature list to prevent silent drift."""
        return hashlib.sha256(",".join(self.features).encode("utf-8")).hexdigest()[:16]


def load_strategy_cfg(path: str | Path = "configs/strategy_demo.yaml") -> StrategyCfg:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw_crowd = raw.get("crowding_sleeve")
    return StrategyCfg(
        strategy_id=str(raw["strategy_id"]),
        version=str(raw["version"]),
        features=tuple(str(c) for c in raw["features"]),
        universe=UniverseCfg(**raw["universe"]),
        ml_sleeve=MLSleeveCfg(**raw["ml_sleeve"]),
        flow_sleeve=FlowSleeveCfg(**raw["flow_sleeve"]),
        crowding_sleeve=CrowdingSleeveCfg(**raw_crowd) if raw_crowd else None,
        portfolio=PortfolioCfg(**raw["portfolio"]),
        costs=CostsCfg(**raw["costs"]),
        risk_limits=RiskLimitsCfg(**raw["risk_limits"]),
    )
