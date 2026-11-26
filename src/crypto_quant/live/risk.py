"""Hard pre-trade risk gate and circuit-breaker checks for paper & live trading (P2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import polars as pl

from crypto_quant.live.config import RiskLimitsCfg


@dataclass
class RiskReport:
    ok: bool
    halted: bool = False
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    gross_lev: float = 0.0
    net_exposure: float = 0.0
    max_abs_weight: float = 0.0
    n_positions: int = 0


def check_pre_trade_risk(
    target_weights: pl.DataFrame,
    limits: RiskLimitsCfg,
    *,
    as_of_ts: datetime | None = None,
    latest_data_ts: datetime | None = None,
    active_universe_count: int | None = None,
    min_active_names: int = 30,
    trailing_24h_ret: float | None = None,
) -> tuple[RiskReport, pl.DataFrame]:
    """Validate proposed single-timestamp target weights against hard limits.

    Returns ``(report, safe_weights)``:
    - If hard freshness / universe-size / NaN / drawdown circuit-breakers trip, ``report.ok`` is
      ``False`` and ``safe_weights`` is returned as all-zero (flat / halt) unless caller overrides.
    - Mild weight/leverage breaches are flagged in ``violations`` and clamped in ``safe_weights``.
    """
    violations: list[str] = []
    warnings: list[str] = []
    halted = False

    if as_of_ts is not None and latest_data_ts is not None:
        stale_h = (as_of_ts - latest_data_ts).total_seconds() / 3600.0
        if stale_h > limits.max_stale_hours:
            violations.append(f"stale_data: latest bar is {stale_h:.2f}h old (> {limits.max_stale_hours}h)")
            halted = True

    if active_universe_count is not None and active_universe_count < min_active_names:
        violations.append(f"thin_universe: only {active_universe_count} active names (< {min_active_names})")
        halted = True

    if trailing_24h_ret is not None and trailing_24h_ret <= limits.max_daily_drawdown_halt:
        violations.append(
            f"drawdown_circuit_breaker: 24h return {trailing_24h_ret:.2%} <= {limits.max_daily_drawdown_halt:.2%}"
        )
        halted = True

    if target_weights.height == 0:
        rep_empty = RiskReport(ok=not halted, halted=halted, violations=violations, warnings=["empty_weights"])
        return rep_empty, target_weights

    w = target_weights["weight"].cast(pl.Float64).to_numpy().copy()
    if not np.all(np.isfinite(w)):
        violations.append("non_finite_weights: NaN/Inf detected")
        halted = True

    if halted:
        flat = target_weights.with_columns(pl.lit(0.0).alias("weight"))
        return RiskReport(ok=False, halted=True, violations=violations, warnings=warnings), flat

    # Hard clamp on single-name concentration and total gross leverage
    max_w = float(np.max(np.abs(w))) if len(w) else 0.0
    if max_w > limits.max_single_weight + 1e-9:
        warnings.append(f"clamped_max_weight: {max_w:.4f} -> {limits.max_single_weight:.4f}")
        w = np.clip(w, -limits.max_single_weight, limits.max_single_weight)

    gross = float(np.abs(w).sum())
    if gross > limits.max_gross_lev + 1e-9:
        warnings.append(f"scaled_gross_lev: {gross:.4f} -> {limits.max_gross_lev:.4f}")
        w = w * (limits.max_gross_lev / gross)
        gross = float(np.abs(w).sum())

    net = float(w.sum())
    if abs(net) > limits.max_net_exposure + 1e-9:
        violations.append(f"net_exposure_breach: {net:+.4f} exceeds +/-{limits.max_net_exposure:.4f}")

    safe = target_weights.with_columns(pl.Series("weight", w, dtype=pl.Float64))
    rep = RiskReport(
        ok=len(violations) == 0,
        halted=False,
        violations=violations,
        warnings=warnings,
        gross_lev=gross,
        net_exposure=net,
        max_abs_weight=float(np.max(np.abs(w))) if len(w) else 0.0,
        n_positions=int(np.sum(np.abs(w) > 1e-6)),
    )
    return rep, safe
