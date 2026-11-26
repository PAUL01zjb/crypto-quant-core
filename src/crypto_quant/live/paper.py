"""Production-grade Paper Trading Ledger & Engine for frozen strategy (P2-A).

Guarantees mathematical equivalence with ``crypto_quant.backtest.run_backtest``:
- Hourly mark-to-market with quantity-drift between rebalances
- Exact funding settlement at bar close (longs pay positive funding)
- Stateful per-sleeve EMA smoothing persisted in ``state.json``
- Strictly causal Vol Targeting computed from lagged 1x unscaled sleeve returns (no feedback oscillation)
- Atomic Parquet & JSON persistence ready for Google Drive synchronization
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from crypto_quant.backtest import CostModel, Panel, load_panel, run_backtest
from crypto_quant.data.universe import is_crypto_symbol
from crypto_quant.features import build_features, cs_rank
from crypto_quant.live.config import StrategyCfg
from crypto_quant.live.feeds import BinanceLiveFeed, BinanceVisionFeed
from crypto_quant.live.model_store import V1ModelBundle, fit_v1_bundle
from crypto_quant.live.risk import RiskReport, check_pre_trade_risk
from crypto_quant.models.dataset import add_cs_targets_for_universe, build_daily_research_table
from crypto_quant.monitoring.alerts import format_daily_report, send_webhook
from crypto_quant.portfolio import apply_short_squeeze_guard, blend_weights, zscore_weights

BARS_PER_YEAR = 24 * 365


def _ema_step(raw: dict[str, float], prev: dict[str, float], alpha: float) -> dict[str, float]:
    """Single-step EMA matching ``portfolio.smooth_weights`` identically."""
    if not prev:
        return dict(raw)
    keys = set(raw) | set(prev)
    out = {}
    for k in keys:
        v = alpha * raw.get(k, 0.0) + (1.0 - alpha) * prev.get(k, 0.0)
        if abs(v) > 1e-12:
            out[k] = v
    return out


def _dict_to_wdf(ts: datetime, weights: dict[str, float]) -> pl.DataFrame:
    if not weights:
        return pl.DataFrame(schema={"ts": pl.Datetime("ms", "UTC"), "symbol": pl.Utf8, "weight": pl.Float64})
    syms = sorted(weights)
    return pl.DataFrame({
        "ts": [ts] * len(syms),
        "symbol": syms,
        "weight": [float(weights[s]) for s in syms],
    }).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))


def _wdf_to_dict(wdf: pl.DataFrame) -> dict[str, float]:
    if wdf.height == 0:
        return {}
    return {
        str(sym): float(w)
        for sym, w in wdf.select("symbol", "weight").iter_rows()
        if abs(float(w)) > 1e-12
    }


def compute_vol_scale(
    unscaled_hourly_rets: list[float],
    target_vol: float,
    lookback_hours: int,
    min_scale: float,
    max_scale: float,
) -> float:
    """Strictly causal vol-targeting multiplier using ONLY returns strictly prior to rebalance."""
    min_obs = max(lookback_hours // 2, 24)
    if len(unscaled_hourly_rets) < min_obs:
        return min(1.0, max_scale)
    window = np.asarray(unscaled_hourly_rets[-lookback_hours:], dtype=np.float64)
    window = window[np.isfinite(window)]
    if len(window) < min_obs:
        return min(1.0, max_scale)
    est_vol = float(np.std(window, ddof=1) * np.sqrt(BARS_PER_YEAR))
    if est_vol <= 1e-8 or not np.isfinite(est_vol):
        return min(1.0, max_scale)
    return float(np.clip(target_vol / est_vol, min_scale, max_scale))


def build_v1_signal_weights(
    cross_section: pl.DataFrame,
    bundle: V1ModelBundle,
    cfg: StrategyCfg,
    prev_ema_ml: dict[str, float],
    prev_ema_flow: dict[str, float],
    vol_scale: float,
    prev_ema_crowding: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, dict[str, float], dict[str, float], dict[str, float]]:
    """Compute single-timestamp frozen v1/v2 target weights from a Top-N pure-crypto cross-section.

    Returns ``(scaled_weights_df, new_ema_ml, new_ema_flow, new_ema_crowding)``.
    """
    ts = cross_section["ts"][0]
    p_cfg = cfg.portfolio

    # 1) ML sleeve: LGBM + Ridge rank-average -> inv-vol zscore -> short funding guard -> EMA
    ml_pred = bundle.predict(cross_section)
    ml_in = ml_pred.join(
        cross_section.select("ts", "symbol", "vol_24h", "funding_sum_24h"), on=["ts", "symbol"], how="left"
    )
    w_ml_raw = zscore_weights(
        ml_in, score_col="pred", vol_col="vol_24h", gross_lev=p_cfg.gross_lev, max_weight=p_cfg.max_weight
    )
    w_ml_raw = apply_short_squeeze_guard(w_ml_raw, ml_in, min_funding_24h=p_cfg.min_funding_24h, min_basis_24h=None)
    ema_ml = _ema_step(_wdf_to_dict(w_ml_raw), prev_ema_ml, cfg.ml_sleeve.smooth_alpha)

    # 2) Secondary signal sleeve -> inv-vol zscore -> short funding guard -> EMA
    fl_in = cross_section.select(
        "ts", "symbol", pl.col(cfg.flow_sleeve.feature).alias("pred"), "vol_24h", "funding_sum_24h"
    )
    w_fl_raw = zscore_weights(
        fl_in, score_col="pred", vol_col="vol_24h", gross_lev=p_cfg.gross_lev, max_weight=p_cfg.max_weight
    )
    w_fl_raw = apply_short_squeeze_guard(w_fl_raw, fl_in, min_funding_24h=p_cfg.min_funding_24h, min_basis_24h=None)
    ema_fl = _ema_step(_wdf_to_dict(w_fl_raw), prev_ema_flow, cfg.flow_sleeve.smooth_alpha)

    # 3) Optional tertiary signal sleeve -> inv-vol zscore -> short funding guard -> EMA
    ema_cr: dict[str, float] = {}
    frames = [_dict_to_wdf(ts, ema_ml), _dict_to_wdf(ts, ema_fl)]
    blend_w = [p_cfg.blend_ml, p_cfg.blend_flow]
    if cfg.crowding_sleeve is not None and p_cfg.blend_crowding > 0.0:
        c_cfg = cfg.crowding_sleeve
        cr_in = cross_section.select(
            "ts",
            "symbol",
            (pl.col(c_cfg.feature) * float(c_cfg.sign)).alias("pred"),
            "vol_24h",
            "funding_sum_24h",
        )
        w_cr_raw = zscore_weights(
            cr_in, score_col="pred", vol_col="vol_24h", gross_lev=p_cfg.gross_lev, max_weight=p_cfg.max_weight
        )
        w_cr_raw = apply_short_squeeze_guard(w_cr_raw, cr_in, min_funding_24h=p_cfg.min_funding_24h, min_basis_24h=None)
        ema_cr = _ema_step(_wdf_to_dict(w_cr_raw), prev_ema_crowding or {}, c_cfg.smooth_alpha)
        frames.append(_dict_to_wdf(ts, ema_cr))
        blend_w.append(p_cfg.blend_crowding)

    # 4) Blend sleeves normalized to gross_lev=1.0, clipped to max_weight, then scaled by causal vol_scale
    w_blend = blend_weights(
        frames,
        blend=blend_w,
        gross_lev=p_cfg.gross_lev,
        max_weight=p_cfg.max_weight,
    )
    w_scaled = w_blend.with_columns((pl.col("weight") * vol_scale).alias("weight"))
    return w_scaled, ema_ml, ema_fl, ema_cr


@dataclass
class LedgerState:
    strategy_id: str
    version: str
    feature_hash: str
    initial_capital_usd: float
    equity: float
    hwm: float
    last_bar_ts: str | None
    last_rebalance_ts: str | None
    last_train_ts: str | None
    positions: dict[str, float]           # actual scaled weights currently held
    unscaled_positions: dict[str, float]  # hypothetical 1x gross weights (for oscillation-free VT)
    last_prices: dict[str, float]
    ema_ml: dict[str, float]
    ema_flow: dict[str, float]
    ema_crowding: dict[str, float] = field(default_factory=dict)
    pending_target: dict[str, float] | None = None
    pending_unscaled: dict[str, float] | None = None
    pending_exec_ts: str | None = None

    def to_json(self) -> dict:
        out = {
            "strategy_id": self.strategy_id,
            "version": self.version,
            "feature_hash": self.feature_hash,
            "initial_capital_usd": self.initial_capital_usd,
            "equity": self.equity,
            "hwm": self.hwm,
            "last_bar_ts": self.last_bar_ts,
            "last_rebalance_ts": self.last_rebalance_ts,
            "last_train_ts": self.last_train_ts,
            "positions": self.positions,
            "unscaled_positions": self.unscaled_positions,
            "last_prices": self.last_prices,
            "ema_ml": self.ema_ml,
            "ema_flow": self.ema_flow,
            "pending_target": self.pending_target,
            "pending_unscaled": self.pending_unscaled,
            "pending_exec_ts": self.pending_exec_ts,
        }
        if self.ema_crowding:
            out["ema_crowding"] = self.ema_crowding
        return out

    @classmethod
    def from_json(cls, d: dict) -> LedgerState:
        payload = dict(d)
        payload["ema_crowding"] = payload.get("ema_crowding") or {}
        return cls(**payload)


class PaperLedger:
    """Persistent paper-trading ledger storing hourly equity, simulated orders, and weights."""

    def __init__(self, paper_dir: Path, cfg: StrategyCfg) -> None:
        self.dir = Path(paper_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.cost_rate = (cfg.costs.fee_bps + cfg.costs.slippage_bps) * 1e-4
        self.state_path = self.dir / "state.json"
        self.equity_path = self.dir / "equity.parquet"
        self.orders_path = self.dir / "orders.parquet"
        self.weights_path = self.dir / "weights_history.parquet"
        self.report_path = self.dir / "daily_report.md"
        self.state = self._load_or_init()

    def _load_or_init(self) -> LedgerState:
        if self.state_path.exists():
            st = LedgerState.from_json(json.loads(self.state_path.read_text(encoding="utf-8")))
            if st.strategy_id != self.cfg.strategy_id or st.feature_hash != self.cfg.feature_hash:
                raise ValueError(
                    f"ledger belongs to {st.strategy_id} ({st.feature_hash}), "
                    f"cannot mix with {self.cfg.strategy_id} ({self.cfg.feature_hash})"
                )
            return st
        return LedgerState(
            strategy_id=self.cfg.strategy_id,
            version=self.cfg.version,
            feature_hash=self.cfg.feature_hash,
            initial_capital_usd=self.cfg.risk_limits.initial_capital_usd,
            equity=1.0,
            hwm=1.0,
            last_bar_ts=None,
            last_rebalance_ts=None,
            last_train_ts=None,
            positions={},
            unscaled_positions={},
            last_prices={},
            ema_ml={},
            ema_flow={},
        )

    def save_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state.to_json(), indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _append_parquet(self, path: Path, new_df: pl.DataFrame, key_cols: list[str]) -> None:
        if new_df.height == 0:
            return
        if path.exists():
            old = pl.read_parquet(path)
            out = pl.concat([old, new_df], how="vertical_relaxed").unique(key_cols, keep="last").sort(key_cols)
        else:
            out = new_df.sort(key_cols)
        tmp = path.with_suffix(".parquet.tmp")
        out.write_parquet(tmp, compression="zstd")
        tmp.replace(path)

    def trailing_unscaled_returns(self) -> list[float]:
        if not self.equity_path.exists():
            return []
        df = pl.read_parquet(self.equity_path).sort("ts")
        return [float(x) for x in df["unscaled_ret"].to_list()]

    def trailing_24h_return(self) -> float | None:
        if not self.equity_path.exists():
            return None
        df = pl.read_parquet(self.equity_path).sort("ts").tail(24)
        if df.height == 0:
            return None
        return float(np.prod(1.0 + df["ret"].to_numpy()) - 1.0)

    def settle_bar(
        self,
        ts: datetime,
        prices: dict[str, float],
        funding: dict[str, float],
        rebalance_target: dict[str, float] | None = None,
        rebalance_unscaled: dict[str, float] | None = None,
        alive_symbols: set[str] | None = None,
    ) -> tuple[dict, list[dict]]:
        """Advance ledger by 1 hourly bar (exact mathematical match to ``backtest.run_backtest``)."""
        st = self.state

        def _mtm(pos: dict[str, float]) -> tuple[float, float, dict[str, float]]:
            gross = 0.0
            fund_r = 0.0
            rets: dict[str, float] = {}
            for s, w in pos.items():
                p_cur = prices.get(s)
                p_prev = st.last_prices.get(s)
                r = (p_cur / p_prev - 1.0) if (p_cur is not None and p_prev is not None and p_prev > 0) else 0.0
                rets[s] = r
                gross += w * r
                if self.cfg.costs.funding:
                    fund_r -= w * funding.get(s, 0.0)
            growth = 1.0 + gross + fund_r
            if growth <= 0.0:
                return gross, fund_r, {}
            drifted = {s: w * (1.0 + rets[s]) / growth for s, w in pos.items() if abs(w) > 1e-12}
            return gross, fund_r, drifted

        g_act, f_act, h_act = _mtm(st.positions)
        g_uns, f_uns, h_uns = _mtm(st.unscaled_positions)
        growth_act = max(0.0, 1.0 + g_act + f_act)
        growth_uns = max(0.0, 1.0 + g_uns + f_uns)

        # Rebalance (or force-flat delisted symbols)
        orders: list[dict] = []

        def _apply_rebal(
            h_cur: dict[str, float], target: dict[str, float] | None, record_orders: bool
        ) -> tuple[dict[str, float], float, float]:
            new_pos = dict(target) if target is not None else dict(h_cur)
            if alive_symbols is not None:
                new_pos = {s: w for s, w in new_pos.items() if s in alive_symbols and abs(w) > 1e-12}
            all_s = sorted(set(h_cur) | set(new_pos))
            turn = 0.0
            for s in all_s:
                w0 = h_cur.get(s, 0.0)
                w1 = new_pos.get(s, 0.0)
                dw = w1 - w0
                turn += abs(dw)
                if record_orders and abs(dw) > 1e-6:
                    orders.append({
                        "ts": ts,
                        "symbol": s,
                        "prev_weight": w0,
                        "target_weight": w1,
                        "delta_weight": dw,
                        "price": float(prices.get(s, st.last_prices.get(s, float("nan")))),
                        "notional_usd": abs(dw) * st.equity * st.initial_capital_usd,
                        "est_cost_usd": abs(dw) * self.cost_rate * st.equity * st.initial_capital_usd,
                    })
            cost_r = -turn * self.cost_rate
            return {s: w for s, w in new_pos.items() if abs(w) > 1e-12}, turn, cost_r

        new_act, turn_act, cost_act = _apply_rebal(h_act, rebalance_target, record_orders=True)
        new_uns, _, cost_uns = _apply_rebal(h_uns, rebalance_unscaled, record_orders=False)

        net_ret = growth_act * (1.0 + cost_act) - 1.0 if growth_act > 0 else -1.0
        uns_ret = growth_uns * (1.0 + cost_uns) - 1.0 if growth_uns > 0 else -1.0
        st.equity = max(0.0, st.equity * (1.0 + net_ret))
        st.hwm = max(st.hwm, st.equity)
        st.positions = new_act
        st.unscaled_positions = new_uns
        for s, p in prices.items():
            if np.isfinite(p) and p > 0:
                st.last_prices[s] = float(p)
        st.last_bar_ts = ts.isoformat()
        if rebalance_target is not None:
            st.last_rebalance_ts = ts.isoformat()

        eq_row = {
            "ts": ts,
            "equity": st.equity,
            "equity_usd": st.equity * st.initial_capital_usd,
            "ret": net_ret,
            "unscaled_ret": uns_ret,
            "gross_ret": g_act,
            "funding_ret": f_act,
            "cost_ret": cost_act,
            "turnover": turn_act,
            "gross_lev": float(sum(abs(v) for v in new_act.values())),
            "net_exp": float(sum(new_act.values())),
        }
        return eq_row, orders

    def persist_batch(
        self, eq_rows: list[dict], order_rows: list[dict], weight_frames: list[pl.DataFrame]
    ) -> None:
        if eq_rows:
            self._append_parquet(
                self.equity_path,
                pl.DataFrame(eq_rows).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC"))),
                ["ts"],
            )
        if order_rows:
            self._append_parquet(
                self.orders_path,
                pl.DataFrame(order_rows).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC"))),
                ["ts", "symbol"],
            )
        if weight_frames:
            self._append_parquet(
                self.weights_path,
                pl.concat(weight_frames, how="vertical_relaxed").with_columns(
                    pl.col("ts").cast(pl.Datetime("ms", "UTC"))
                ),
                ["ts", "symbol"],
            )
        self.save_state()


def run_live_step(
    cfg: StrategyCfg,
    model_dir: Path,
    paper_dir: Path,
    *,
    base_url: str | None = None,
    proxy: str | None = None,
    webhook_url: str | None = None,
    dry_run: bool = False,
) -> tuple[RiskReport, str]:
    """Execute one daily paper-trading step against live Binance Futures REST data."""
    bundle = V1ModelBundle.load(model_dir, expected_cfg=cfg)
    ledger = PaperLedger(paper_dir, cfg)
    now_utc = datetime.now(UTC)

    with BinanceLiveFeed(base_url=base_url, proxy=proxy) as feed:
        kl_map, fn_map = feed.fetch_snapshot(
            lookback_hours=cfg.universe.history_lookback_hours,
            pure_crypto=cfg.universe.pure_crypto,
            candidate_limit=max(cfg.universe.top_n + 40, 90),
            now_utc=now_utc,
        )

    if cfg.universe.market_symbol not in kl_map:
        raise RuntimeError(f"market symbol {cfg.universe.market_symbol} missing from live snapshot")
    mkt = kl_map[cfg.universe.market_symbol].select("ts", "close")
    latest_ts = mkt["ts"].max()
    assert isinstance(latest_ts, datetime)

    # 1) Settle any hourly bars since last_bar_ts up to latest_ts (excluding rebalance on latest_ts yet)
    all_ts = sorted({
        t
        for kl in kl_map.values()
        for t in kl["ts"].to_list()
        if ledger.state.last_bar_ts is None or t > datetime.fromisoformat(ledger.state.last_bar_ts)
    })
    # Build fast lookup maps for settlement
    px_by_ts: dict[datetime, dict[str, float]] = {}
    fn_by_ts: dict[datetime, dict[str, float]] = {}
    for sym, kl in kl_map.items():
        for t, c in kl.select("ts", "close").iter_rows():
            px_by_ts.setdefault(t, {})[sym] = float(c)
    for sym, fn in fn_map.items():
        if fn.height > 0:
            for t, r in fn.select(
                (pl.col("ts").dt.truncate("1h") - pl.duration(hours=1)).alias("ts"), "funding_rate"
            ).iter_rows():
                fn_by_ts.setdefault(t, {})[sym] = fn_by_ts.get(t, {}).get(sym, 0.0) + float(r)

    eq_rows: list[dict] = []
    order_rows: list[dict] = []
    for t in all_ts:
        if t < latest_ts:
            er, ords = ledger.settle_bar(t, px_by_ts.get(t, {}), fn_by_ts.get(t, {}))
            eq_rows.append(er)
            order_rows.extend(ords)

    # 2) Compute cross-sectional features at latest_ts
    cs_parts: list[pl.DataFrame] = []
    for sym, kl in kl_map.items():
        feat = build_features(kl, fn_map.get(sym), market=mkt)
        row = feat.filter(pl.col("ts") == latest_ts)
        if row.height > 0:
            cs_parts.append(row)
    cs = (
        pl.concat(cs_parts, how="vertical_relaxed")
        .filter(pl.col("log_adv_30d").is_not_null() & (pl.col("log_adv_30d") > 0))
        .sort("log_adv_30d", descending=True)
        .head(cfg.universe.top_n)
    )
    cs = cs_rank(cs, list(cfg.features), suffix="_rank")

    # 3) Causal Vol Targeting from lagged unscaled returns + frozen v1 signal weights
    hist_uns = ledger.trailing_unscaled_returns() + [r["unscaled_ret"] for r in eq_rows]
    p_cfg = cfg.portfolio
    vol_scale = compute_vol_scale(
        hist_uns, p_cfg.vol_target, p_cfg.vol_lookback_hours, p_cfg.vol_min_scale, p_cfg.vol_max_scale
    )
    w_scaled, ema_ml, ema_flow, ema_crowd = build_v1_signal_weights(
        cs, bundle, cfg, ledger.state.ema_ml, ledger.state.ema_flow, vol_scale, ledger.state.ema_crowding
    )

    # 4) Hard pre-trade risk gate
    risk, safe_w = check_pre_trade_risk(
        w_scaled,
        cfg.risk_limits,
        as_of_ts=now_utc,
        latest_data_ts=latest_ts,
        active_universe_count=cs.height,
        min_active_names=cfg.universe.min_active_names,
        trailing_24h_ret=ledger.trailing_24h_return(),
    )

    unscaled_dict = {
        s: (w / vol_scale if vol_scale > 1e-12 else 0.0) for s, w in _wdf_to_dict(safe_w).items()
    }
    target_dict = _wdf_to_dict(safe_w)
    er, ords = ledger.settle_bar(
        latest_ts,
        px_by_ts.get(latest_ts, {}),
        fn_by_ts.get(latest_ts, {}),
        rebalance_target=target_dict,
        rebalance_unscaled=unscaled_dict,
    )
    eq_rows.append(er)
    order_rows.extend(ords)
    if risk.ok:
        ledger.state.ema_ml = ema_ml
        ledger.state.ema_flow = ema_flow
        ledger.state.ema_crowding = ema_crowd

    day_ret = float(np.prod([1.0 + r["ret"] for r in eq_rows[-24:]]) - 1.0) if eq_rows else 0.0
    day_cost = float(sum(r["cost_ret"] for r in eq_rows[-24:]))
    day_fund = float(sum(r["funding_ret"] for r in eq_rows[-24:]))
    day_turn = float(sum(r["turnover"] for r in eq_rows[-24:]))
    dd = ledger.state.equity / ledger.state.hwm - 1.0 if ledger.state.hwm > 0 else 0.0

    report = format_daily_report(
        strategy_id=cfg.strategy_id,
        ts_str=latest_ts.strftime("%Y-%m-%d %H:%M UTC"),
        equity_usd=ledger.state.equity * ledger.state.initial_capital_usd,
        initial_capital_usd=ledger.state.initial_capital_usd,
        day_ret=day_ret,
        cum_ret=ledger.state.equity - 1.0,
        drawdown=dd,
        vol_scale=vol_scale,
        day_turnover=day_turn,
        day_cost_ret=day_cost,
        day_funding_ret=day_fund,
        risk=risk,
        weights=safe_w,
    )
    if not dry_run:
        ledger.persist_batch(eq_rows, order_rows, [safe_w])
        ledger.report_path.write_text(report, encoding="utf-8")
        send_webhook(report, webhook_url=webhook_url)
    return risk, report


def run_lake_replay(
    raw_dir: Path,
    cfg: StrategyCfg,
    paper_dir: Path,
    model_dir: Path,
    *,
    start_date: str,
    end_date: str | None = None,
) -> dict[str, float]:
    """End-to-end deterministic paper-trading replay on the Parquet lake + backtest reconciliation.

    Trains/retrains ``V1ModelBundle`` strictly causally every ``retrain_every_days`` days, steps
    ``PaperLedger`` bar-by-bar with ``delay=1h`` execution, saves full paper artifacts & latest
    frozen model bundle, and reconciles final equity against ``backtest.run_backtest``.
    """
    print(
        f"[cq-paper] building pure-crypto daily table from {raw_dir} "
        f"(use_metrics={cfg.universe.use_metrics}) ...",
        flush=True,
    )
    daily, _ = build_daily_research_table(
        raw_dir,
        horizons=(cfg.ml_sleeve.horizon_h,),
        delay_h=cfg.ml_sleeve.delay_h,
        rebalance_hour=cfg.universe.rebalance_hour_utc,
        pure_crypto=cfg.universe.pure_crypto,
        market_symbol=cfg.universe.market_symbol,
        use_premium=False,
        use_metrics=cfg.universe.use_metrics,
    )
    u = add_cs_targets_for_universe(
        daily, list(cfg.features), universe_n=cfg.universe.top_n, horizons=(cfg.ml_sleeve.horizon_h,)
    )
    t_start = datetime.fromisoformat(start_date).replace(tzinfo=UTC)
    t_end = (
        datetime.fromisoformat(end_date).replace(tzinfo=UTC)
        if end_date is not None
        else u["ts"].max()
    )
    assert isinstance(t_end, datetime)
    rebal_days = sorted(
        u.filter((pl.col("ts") >= t_start) & (pl.col("ts") <= t_end))["ts"].unique().to_list()
    )
    if not rebal_days:
        raise ValueError(f"no rebalance timestamps in [{t_start}, {t_end}]")

    syms = sorted(set(u.filter(pl.col("ts") >= t_start)["symbol"].unique().to_list()) | {cfg.universe.market_symbol})
    print(f"[cq-paper] loading hourly panel for {len(syms)} symbols ({len(rebal_days)} replay days) ...", flush=True)
    panel_full = load_panel(raw_dir, symbols=syms)
    p_start = np.datetime64(rebal_days[0].strftime("%Y-%m-%dT%H:%M:%S"))
    p_end = np.datetime64((rebal_days[-1] + timedelta(hours=23)).strftime("%Y-%m-%dT%H:%M:%S"))
    mask = (panel_full.ts >= p_start) & (panel_full.ts <= p_end)
    panel = Panel(
        ts=panel_full.ts[mask],
        symbols=panel_full.symbols,
        close=panel_full.close[mask],
        funding=panel_full.funding[mask],
        quote_volume=panel_full.quote_volume[mask] if panel_full.quote_volume is not None else None,
    )

    # Pre-index alive mask identically to backtest.run_backtest
    valid = np.isfinite(panel.close)
    t_len, n_sym = panel.close.shape
    has_bar = valid.any(axis=0)
    last_bar = np.where(has_bar, t_len - 1 - np.argmax(valid[::-1], axis=0), -1)
    alive_mat = np.arange(t_len)[:, None] < np.where(last_bar == t_len - 1, t_len, last_bar)[None, :]

    # Fresh paper ledger for deterministic replay
    ledger = PaperLedger(paper_dir, cfg)
    rebal_set = set(rebal_days)
    bundle: V1ModelBundle | None = None
    last_train_dt: datetime | None = None

    pending_exec_idx: int | None = None
    pending_target: dict[str, float] | None = None
    pending_unscaled: dict[str, float] | None = None

    eq_rows: list[dict] = []
    order_rows: list[dict] = []
    weight_frames: list[pl.DataFrame] = []
    unscaled_ret_hist: list[float] = []
    last_risk = RiskReport(ok=True)
    last_vol_scale = 1.0
    last_safe_w = pl.DataFrame(schema={"ts": pl.Datetime("ms", "UTC"), "symbol": pl.Utf8, "weight": pl.Float64})

    for i in range(t_len):
        ts_py = datetime.fromtimestamp(
            int(panel.ts[i].astype("datetime64[ms]").astype(np.int64)) / 1000.0, tz=UTC
        )
        c_row = panel.close[i]
        f_row = panel.funding[i]
        prices = {panel.symbols[j]: float(c_row[j]) for j in range(n_sym) if np.isfinite(c_row[j])}
        funding = {panel.symbols[j]: float(f_row[j]) for j in range(n_sym) if f_row[j] != 0.0}
        alive_syms = {panel.symbols[j] for j in range(n_sym) if alive_mat[i, j]}

        exec_target = pending_target if pending_exec_idx == i else None
        exec_unscaled = pending_unscaled if pending_exec_idx == i else None
        if pending_exec_idx == i:
            pending_exec_idx = None
            pending_target = None
            pending_unscaled = None

        er, ords = ledger.settle_bar(
            ts_py,
            prices,
            funding,
            rebalance_target=exec_target,
            rebalance_unscaled=exec_unscaled,
            alive_symbols=alive_syms,
        )
        eq_rows.append(er)
        order_rows.extend(ords)
        unscaled_ret_hist.append(er["unscaled_ret"])

        # Signal generation at rebalance timestamp (executes at i + delay_h = i + 1)
        if ts_py in rebal_set:
            if bundle is None or (
                last_train_dt is not None and (ts_py - last_train_dt).days >= cfg.ml_sleeve.retrain_every_days
            ):
                print(f"[cq-paper] training frozen {cfg.strategy_id} bundle as_of={ts_py.date()} ...", flush=True)
                bundle = fit_v1_bundle(u, cfg, as_of_ts=ts_py)
                bundle.save(model_dir)
                last_train_dt = ts_py
                ledger.state.last_train_ts = ts_py.isoformat()

            cs = u.filter(pl.col("ts") == ts_py)
            p_cfg = cfg.portfolio
            # Strictly prior returns (< ts_py): exclude current bar i so causality matches apply_vol_targeting shift(1)
            vol_scale = compute_vol_scale(
                unscaled_ret_hist[:-1],
                p_cfg.vol_target,
                p_cfg.vol_lookback_hours,
                p_cfg.vol_min_scale,
                p_cfg.vol_max_scale,
            )
            w_scaled, ema_ml, ema_flow, ema_crowd = build_v1_signal_weights(
                cs, bundle, cfg, ledger.state.ema_ml, ledger.state.ema_flow, vol_scale, ledger.state.ema_crowding
            )
            risk, safe_w = check_pre_trade_risk(
                w_scaled,
                cfg.risk_limits,
                as_of_ts=ts_py,
                latest_data_ts=ts_py,
                active_universe_count=cs.height,
                min_active_names=cfg.universe.min_active_names,
            )
            ledger.state.ema_ml = ema_ml
            ledger.state.ema_flow = ema_flow
            ledger.state.ema_crowding = ema_crowd
            weight_frames.append(safe_w)
            last_risk, last_vol_scale, last_safe_w = risk, vol_scale, safe_w

            t_dict = _wdf_to_dict(safe_w)
            u_dict = {s: (w / vol_scale if vol_scale > 1e-12 else 0.0) for s, w in t_dict.items()}
            pending_exec_idx = i + cfg.ml_sleeve.delay_h
            pending_target = t_dict
            pending_unscaled = u_dict

    ledger.persist_batch(eq_rows, order_rows, weight_frames)

    # Reconcile PaperLedger hourly equity curve against vectorized backtest.run_backtest on the exact same weights!
    all_w = pl.concat(weight_frames, how="vertical_relaxed")
    bt = run_backtest(
        panel,
        all_w,
        costs=CostModel(cfg.costs.fee_bps, cfg.costs.slippage_bps, cfg.costs.funding),
        delay=cfg.ml_sleeve.delay_h,
    )
    paper_eq = np.asarray([r["equity"] for r in eq_rows], dtype=np.float64)
    max_eq_diff = float(np.max(np.abs(paper_eq - bt.equity)))
    bt_stats = bt.stats()

    day_ret = float(np.prod([1.0 + r["ret"] for r in eq_rows[-24:]]) - 1.0)
    report = format_daily_report(
        strategy_id=cfg.strategy_id,
        ts_str=rebal_days[-1].strftime("%Y-%m-%d %H:%M UTC"),
        equity_usd=ledger.state.equity * ledger.state.initial_capital_usd,
        initial_capital_usd=ledger.state.initial_capital_usd,
        day_ret=day_ret,
        cum_ret=ledger.state.equity - 1.0,
        drawdown=ledger.state.equity / ledger.state.hwm - 1.0,
        vol_scale=last_vol_scale,
        day_turnover=float(sum(r["turnover"] for r in eq_rows[-24:])),
        day_cost_ret=float(sum(r["cost_ret"] for r in eq_rows[-24:])),
        day_funding_ret=float(sum(r["funding_ret"] for r in eq_rows[-24:])),
        risk=last_risk,
        weights=last_safe_w,
    )
    ledger.report_path.write_text(report, encoding="utf-8")

    summary = {
        "replay_days": len(rebal_days),
        "paper_final_equity": float(paper_eq[-1]),
        "backtest_final_equity": float(bt.equity[-1]),
        "max_abs_equity_diff": max_eq_diff,
        "sharpe": bt_stats["sharpe"],
        "cagr": bt_stats["cagr"],
        "max_drawdown": bt_stats["max_drawdown"],
        "ann_turnover": bt_stats["ann_turnover"],
        "ann_funding": bt_stats["ann_funding"],
    }
    (paper_dir / "reconcile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_vision_step(
    cfg: StrategyCfg,
    model_dir: Path,
    paper_dir: Path,
    *,
    candidates_path: Path = Path("configs/vision_candidates_demo.json"),
    start_date: str | None = None,
    webhook_url: str | None = None,
    workers: int = 24,
    dry_run: bool = False,
    feed: BinanceVisionFeed | None = None,
) -> dict:
    """Zero-proxy, strictly idempotent T+1 paper-trading step using ``data.binance.vision``.

    - Safe to trigger on every session start or daily cron: if ``state.last_bar_ts`` has already
      reached the latest complete Vision day (23:00 UTC), returns immediately with ``updated=False``
      without downloading any klines or duplicating orders.
    - Automatically catches up across multi-day gaps bar-by-bar with ``delay=1h`` execution,
      persists ledger artifacts, and refreshes ``dashboard.html``.
    """
    from crypto_quant.monitoring import write_dashboard

    bundle = V1ModelBundle.load(model_dir, expected_cfg=cfg)
    ledger = PaperLedger(paper_dir, cfg)

    own_feed = feed is None
    vfeed = feed if feed is not None else BinanceVisionFeed(workers=workers)
    try:
        latest_day, last_k_ym, last_f_ym = vfeed.latest_periods()
        target_end_ts = latest_day.replace(hour=23, minute=0, second=0, microsecond=0)

        if ledger.state.last_bar_ts is not None:
            last_dt = datetime.fromisoformat(ledger.state.last_bar_ts)
            if last_dt >= target_end_ts:
                return {
                    "updated": False,
                    "status": "up_to_date",
                    "last_bar_ts": ledger.state.last_bar_ts,
                    "equity_usd": ledger.state.equity * ledger.state.initial_capital_usd,
                    "bars_settled": 0,
                    "days_rebalanced": 0,
                }
            step_start_ts = last_dt + timedelta(hours=1)
        else:
            init_day = datetime.fromisoformat(start_date).replace(tzinfo=UTC) if start_date else latest_day
            step_start_ts = init_day.replace(hour=0, minute=0, second=0, microsecond=0)
            if step_start_ts > target_end_ts:
                step_start_ts = latest_day.replace(hour=0, minute=0, second=0, microsecond=0)

        cand_data = json.loads(Path(candidates_path).read_text(encoding="utf-8"))
        raw_syms = set(cand_data.get("symbols", [])) | set(ledger.state.positions) | {cfg.universe.market_symbol}
        if ledger.state.pending_target:
            raw_syms |= set(ledger.state.pending_target)
        syms = sorted(s for s in raw_syms if (not cfg.universe.pure_crypto) or is_crypto_symbol(s))

        fetch_start = step_start_ts - timedelta(hours=cfg.universe.history_lookback_hours)
        print(
            f"[cq-paper] step-vision ({cfg.strategy_id}) fetching {len(syms)} candidates "
            f"({fetch_start.date()} -> {latest_day.date()}, metrics={cfg.universe.use_metrics}) ...",
            flush=True,
        )
        kl_map, fn_map = vfeed.fetch_window(syms, fetch_start, latest_day, last_k_ym, last_f_ym)
        mt_map: dict[str, pl.DataFrame] | None = None
        if cfg.universe.use_metrics:
            metrics_start = step_start_ts - timedelta(days=12)
            mt_map = vfeed.fetch_metrics_window(list(kl_map.keys()), metrics_start, latest_day)
    finally:
        if own_feed:
            vfeed.close()

    if cfg.universe.market_symbol not in kl_map:
        raise RuntimeError(f"market symbol {cfg.universe.market_symbol} missing from Vision snapshot")
    mkt = kl_map[cfg.universe.market_symbol].select("ts", "close")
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

    # Build hourly settlement lookups and rebalance-hour feature snapshots
    px_by_ts: dict[datetime, dict[str, float]] = {}
    fn_by_ts: dict[datetime, dict[str, float]] = {}
    rebal_parts: list[pl.DataFrame] = []
    for sym, kl in kl_map.items():
        for t, c in kl.filter(pl.col("ts") >= step_start_ts).select("ts", "close").iter_rows():
            px_by_ts.setdefault(t, {})[sym] = float(c)
        fn = fn_map.get(sym)
        if fn is not None and fn.height > 0:
            for t, r in (
                fn.select((pl.col("ts").dt.truncate("1h") - pl.duration(hours=1)).alias("ts"), "funding_rate")
                .filter(pl.col("ts") >= step_start_ts)
                .iter_rows()
            ):
                fn_by_ts.setdefault(t, {})[sym] = fn_by_ts.get(t, {}).get(sym, 0.0) + float(r)
        mt = mt_map.get(sym, empty_mt) if mt_map is not None else None
        feat = build_features(kl, fn, market=mkt, metrics=mt)
        snap = feat.filter(
            (pl.col("ts") >= step_start_ts) & (pl.col("ts").dt.hour() == cfg.universe.rebalance_hour_utc)
        )
        if snap.height > 0:
            rebal_parts.append(snap)

    rebal_df = pl.concat(rebal_parts, how="vertical_relaxed") if rebal_parts else pl.DataFrame()
    step_hours = sorted(t for t in px_by_ts if step_start_ts <= t <= target_end_ts)
    if not step_hours:
        return {
            "updated": False,
            "status": "no_new_bars",
            "last_bar_ts": ledger.state.last_bar_ts,
            "equity_usd": ledger.state.equity * ledger.state.initial_capital_usd,
            "bars_settled": 0,
            "days_rebalanced": 0,
        }

    unscaled_hist = ledger.trailing_unscaled_returns()
    eq_rows: list[dict] = []
    order_rows: list[dict] = []
    weight_frames: list[pl.DataFrame] = []
    days_rebal = 0
    last_risk = RiskReport(ok=True)
    last_vol_scale = 1.0
    last_safe_w = _dict_to_wdf(step_hours[-1], ledger.state.positions)

    for t in step_hours:
        exec_tgt = None
        exec_uns = None
        if ledger.state.pending_exec_ts == t.isoformat():
            exec_tgt = ledger.state.pending_target
            exec_uns = ledger.state.pending_unscaled
            ledger.state.pending_exec_ts = None
            ledger.state.pending_target = None
            ledger.state.pending_unscaled = None

        er, ords = ledger.settle_bar(
            t,
            px_by_ts.get(t, {}),
            fn_by_ts.get(t, {}),
            rebalance_target=exec_tgt,
            rebalance_unscaled=exec_uns,
        )
        eq_rows.append(er)
        order_rows.extend(ords)
        unscaled_hist.append(er["unscaled_ret"])

        if t.hour == cfg.universe.rebalance_hour_utc and rebal_df.height > 0:
            cs_raw = (
                rebal_df.filter((pl.col("ts") == t) & pl.col("log_adv_30d").is_not_null() & (pl.col("log_adv_30d") > 0))
                .sort("log_adv_30d", descending=True)
                .head(cfg.universe.top_n)
            )
            if cs_raw.height > 0:
                cs = cs_rank(cs_raw, list(cfg.features), suffix="_rank")
                p_cfg = cfg.portfolio
                vol_scale = compute_vol_scale(
                    unscaled_hist[:-1],
                    p_cfg.vol_target,
                    p_cfg.vol_lookback_hours,
                    p_cfg.vol_min_scale,
                    p_cfg.vol_max_scale,
                )
                w_scaled, ema_ml, ema_flow, ema_crowd = build_v1_signal_weights(
                    cs, bundle, cfg, ledger.state.ema_ml, ledger.state.ema_flow, vol_scale, ledger.state.ema_crowding
                )
                recent_24 = [r["ret"] for r in eq_rows[-24:]]
                t24 = float(np.prod(1.0 + np.asarray(recent_24)) - 1.0) if len(recent_24) >= 24 else None
                risk, safe_w = check_pre_trade_risk(
                    w_scaled,
                    cfg.risk_limits,
                    as_of_ts=t,
                    latest_data_ts=t,
                    active_universe_count=cs.height,
                    min_active_names=cfg.universe.min_active_names,
                    trailing_24h_ret=t24,
                )
                if risk.ok:
                    ledger.state.ema_ml = ema_ml
                    ledger.state.ema_flow = ema_flow
                    ledger.state.ema_crowding = ema_crowd
                weight_frames.append(safe_w)
                last_risk, last_vol_scale, last_safe_w = risk, vol_scale, safe_w
                days_rebal += 1

                t_dict = _wdf_to_dict(safe_w)
                u_dict = {s: (w / vol_scale if vol_scale > 1e-12 else 0.0) for s, w in t_dict.items()}
                ledger.state.pending_target = t_dict
                ledger.state.pending_unscaled = u_dict
                ledger.state.pending_exec_ts = (t + timedelta(hours=cfg.ml_sleeve.delay_h)).isoformat()

    day_ret = float(np.prod([1.0 + r["ret"] for r in eq_rows[-24:]]) - 1.0)
    funding_pending = latest_day.strftime("%Y-%m") > last_f_ym
    report = format_daily_report(
        strategy_id=cfg.strategy_id,
        ts_str=step_hours[-1].strftime("%Y-%m-%d %H:%M UTC"),
        equity_usd=ledger.state.equity * ledger.state.initial_capital_usd,
        initial_capital_usd=ledger.state.initial_capital_usd,
        day_ret=day_ret,
        cum_ret=ledger.state.equity - 1.0,
        drawdown=ledger.state.equity / ledger.state.hwm - 1.0 if ledger.state.hwm > 0 else 0.0,
        vol_scale=last_vol_scale,
        day_turnover=float(sum(r["turnover"] for r in eq_rows[-24:])),
        day_cost_ret=float(sum(r["cost_ret"] for r in eq_rows[-24:])),
        day_funding_ret=float(sum(r["funding_ret"] for r in eq_rows[-24:])),
        risk=last_risk,
        weights=last_safe_w,
    )
    if funding_pending:
        report += (
            f"- **数据源备注**：T+1 Binance Vision 模式（免代理）；"
            f"{latest_day.strftime('%Y-%m')} 资金费率月包尚未发布（最新已结算至 {last_f_ym}），"
            f"当月暂按纯价格保守计价（未计入预期正费率补贴）。\n"
        )

    if not dry_run:
        ledger.persist_batch(eq_rows, order_rows, weight_frames)
        ledger.report_path.write_text(report, encoding="utf-8")
        write_dashboard(paper_dir, paper_dir / "dashboard.html")
        send_webhook(report, webhook_url=webhook_url)

    return {
        "updated": True,
        "status": "ok" if last_risk.ok else "risk_alert",
        "last_bar_ts": ledger.state.last_bar_ts,
        "equity_usd": ledger.state.equity * ledger.state.initial_capital_usd,
        "cum_ret": ledger.state.equity - 1.0,
        "day_ret": day_ret,
        "bars_settled": len(eq_rows),
        "days_rebalanced": days_rebal,
        "funding_pending_month_end": funding_pending,
        "report": report,
    }
