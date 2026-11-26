"""Read-only Alpha health & drift monitor for live paper-trading ledgers (P3 Week 1).

Inspects a paper ledger directory (``state.json``, ``equity.parquet``, ``weights_history.parquet``,
``orders.parquet``) without mutating any strategy state or trading weights. Computes:
  - Concentration (Top-5 gross weight share, HHI, effective number of bets ``N_eff``)
  - Realized annualized turnover vs historical backtest norm
  - Net exposure & drawdown alerts
  - Rolling 7d / 30d realized volatility and Sharpe (when sufficient history exists)
  - Population Stability Index (PSI) helper for feature distribution drift monitoring
  - Realized cross-sectional Weight-vs-Return RankIC helper
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

BARS_PER_YEAR = 24 * 365


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index (PSI) between reference distribution and live observations.

    Rule of thumb: ``< 0.10`` stable, ``0.10 - 0.25`` moderate drift, ``> 0.25`` major shift.
    """
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < bins or len(act) < 2:
        return 0.0
    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(exp, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate identical quantile edges gracefully
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    e_cnt, _ = np.histogram(exp, bins=edges)
    a_cnt, _ = np.histogram(act, bins=edges)
    e_pct = np.clip(e_cnt / max(len(exp), 1), eps, 1.0)
    a_pct = np.clip(a_cnt / max(len(act), 1), eps, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_weight_return_ic(weights_df: pl.DataFrame, fwd_returns_df: pl.DataFrame) -> float | None:
    """Mean Spearman RankIC between rebalance target weights and realized forward returns."""
    if weights_df.height == 0 or fwd_returns_df.height == 0:
        return None
    joined = weights_df.join(fwd_returns_df, on=["ts", "symbol"], how="inner").drop_nulls(["weight", "fwd_ret"])
    if joined.height < 10:
        return None
    ics: list[float] = []
    for _, grp in joined.group_by("ts"):
        if grp.height < 10:
            continue
        w = grp["weight"].rank().to_numpy().astype(np.float64)
        r = grp["fwd_ret"].rank().to_numpy().astype(np.float64)
        if np.std(w) <= 1e-12 or np.std(r) <= 1e-12:
            continue
        c = float(np.corrcoef(w, r)[0, 1])
        if np.isfinite(c):
            ics.append(c)
    return float(np.mean(ics)) if ics else None


def compute_ledger_health(
    paper_dir: Path,
    *,
    expected_ann_turnover: float = 55.0,
    max_net_exp: float = 0.04,
    max_top5_share: float = 0.45,
    min_n_eff: float = 15.0,
    max_dd_warn: float = -0.08,
    max_dd_crit: float = -0.12,
    feature_psi: float | None = None,
    realized_ic: float | None = None,
) -> dict:
    """Compute read-only Alpha health & structural drift metrics for a paper-trading ledger."""
    pdir = Path(paper_dir)
    st = json.loads((pdir / "state.json").read_text(encoding="utf-8"))
    eq_df = pl.read_parquet(pdir / "equity.parquet").sort("ts")

    n_bars = eq_df.height
    live_days = n_bars / 24.0
    rets = eq_df["ret"].to_numpy().astype(np.float64) if n_bars > 0 else np.array([], dtype=np.float64)
    eq_arr = eq_df["equity"].to_numpy().astype(np.float64) if n_bars > 0 else np.array([1.0], dtype=np.float64)
    turns = eq_df["turnover"].to_numpy().astype(np.float64) if n_bars > 0 else np.array([], dtype=np.float64)

    curr_dd = float(st["equity"] / st["hwm"] - 1.0) if st.get("hwm", 0.0) > 0 else 0.0
    max_dd = float(np.min(eq_arr / np.maximum.accumulate(eq_arr) - 1.0)) if len(eq_arr) > 0 else 0.0

    pos = {s: float(w) for s, w in st.get("positions", {}).items() if abs(float(w)) > 1e-4}
    abs_w = np.array([abs(w) for w in pos.values()], dtype=np.float64)
    gross_lev = float(abs_w.sum()) if len(abs_w) else 0.0
    net_exp = float(sum(pos.values())) if pos else 0.0

    if gross_lev > 1e-12:
        shares = np.sort(abs_w / gross_lev)[::-1]
        top5_share = float(shares[:5].sum())
        hhi = float(np.sum(shares**2))
        n_eff = float(1.0 / hhi) if hhi > 1e-12 else 0.0
    else:
        top5_share = 0.0
        hhi = 0.0
        n_eff = 0.0

    # Exclude initial ramp-up day (first 24h) when measuring ongoing turnover drift
    if n_bars >= 72:
        ongoing_turns = turns[24:]
        ann_turnover = float(ongoing_turns.sum() / (len(ongoing_turns) / BARS_PER_YEAR))
        turnover_ratio = ann_turnover / expected_ann_turnover if expected_ann_turnover > 0 else 1.0
    else:
        ann_turnover = None
        turnover_ratio = None

    def _roll_stats(window_h: int) -> tuple[float | None, float | None]:
        if n_bars < window_h:
            return None, None
        w = rets[-window_h:]
        sd = float(np.std(w, ddof=1))
        ann_vol = sd * np.sqrt(BARS_PER_YEAR)
        sharpe = float(np.mean(w) / sd * np.sqrt(BARS_PER_YEAR)) if sd > 1e-12 else 0.0
        return ann_vol, sharpe

    vol_7d, sharpe_7d = _roll_stats(168)
    vol_30d, sharpe_30d = _roll_stats(720)

    warnings: list[str] = []
    alerts: list[str] = []

    if curr_dd <= max_dd_crit:
        alerts.append(f"drawdown={curr_dd:.2%} <= {max_dd_crit:.0%}")
    elif curr_dd <= max_dd_warn:
        warnings.append(f"drawdown={curr_dd:.2%} <= {max_dd_warn:.0%}")

    if abs(net_exp) > max_net_exp:
        warnings.append(f"net_exp={net_exp:+.2%}")
    if gross_lev > 0.1 and top5_share > max_top5_share:
        warnings.append(f"top5_conc={top5_share:.1%}")
    if gross_lev > 0.1 and n_eff < min_n_eff:
        warnings.append(f"low_n_eff={n_eff:.1f}")
    if turnover_ratio is not None and turnover_ratio > 1.6:
        warnings.append(f"high_turnover={ann_turnover:.0f}x ({turnover_ratio:.1f}x norm)")
    if feature_psi is not None and feature_psi > 0.25:
        alerts.append(f"feature_psi={feature_psi:.2f} > 0.25")
    elif feature_psi is not None and feature_psi > 0.10:
        warnings.append(f"feature_psi={feature_psi:.2f}")
    if realized_ic is not None and live_days >= 14 and realized_ic < 0.0:
        warnings.append(f"neg_live_ic={realized_ic:+.4f}")

    status = "ALERT" if alerts else ("WARN" if warnings else "OK")
    return {
        "strategy_id": st["strategy_id"],
        "status": status,
        "live_days": round(live_days, 2),
        "n_bars": n_bars,
        "curr_dd": curr_dd,
        "max_dd": max_dd,
        "gross_lev": gross_lev,
        "net_exp": net_exp,
        "n_pos": len(pos),
        "top5_share": top5_share,
        "hhi": hhi,
        "n_eff": n_eff,
        "ann_turnover": ann_turnover,
        "turnover_ratio": turnover_ratio,
        "vol_7d": vol_7d,
        "sharpe_7d": sharpe_7d,
        "vol_30d": vol_30d,
        "sharpe_30d": sharpe_30d,
        "feature_psi": feature_psi,
        "realized_ic": realized_ic,
        "warnings": warnings,
        "alerts": alerts,
    }


def format_health_badge(health: dict) -> str:
    """Compact one-line health badge for daily Markdown scoreboards."""
    st = health["status"]
    icon = "🟢" if st == "OK" else ("🟡" if st == "WARN" else "🔴")
    issues = health.get("alerts", []) + health.get("warnings", [])
    if issues:
        return f"{icon} {st} ({'; '.join(issues)})"
    return f"{icon} OK (N_eff={health['n_eff']:.1f}, Top5={health['top5_share']:.0%})"
