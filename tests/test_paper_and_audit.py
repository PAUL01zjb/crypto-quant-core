"""Unit tests for paper ledger reconciliation, risk gate, execution planner, audit lib & health monitor."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_core_pipeline import _synth_klines

from crypto_quant.backtest import CostModel, Panel, run_backtest
from crypto_quant.live import (
    PaperLedger,
    SymbolRules,
    V1ModelBundle,
    check_pre_trade_risk,
    compute_vol_scale,
    fit_v1_bundle,
    load_strategy_cfg,
    plan_rebalance_orders,
    run_vision_step,
)
from crypto_quant.models import (
    block_bootstrap_ci,
    cscv_pbo,
    deflated_sharpe_ratio,
    leave_top_days_out,
)
from crypto_quant.monitoring import (
    compute_ledger_health,
    compute_psi,
    compute_weight_return_ic,
    format_daily_report,
    format_health_badge,
)

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def test_demo_config_bundle_hash_guard_and_risk_gate(tmp_path: Path):
    cfg = load_strategy_cfg("configs/strategy_demo.yaml")
    assert cfg.strategy_id == "demo_cs_v0"
    assert len(cfg.features) == 12

    rng = np.random.default_rng(42)
    syms = [f"S{i}USDT" for i in range(12)]
    rows = []
    for d in range(150):
        ts = T0 + timedelta(days=d)
        for s in syms:
            feats = {f: float(rng.uniform(-0.5, 0.5)) for f in cfg.rank_features}
            y = 0.8 * feats[cfg.rank_features[0]] - 0.4 * feats[cfg.rank_features[1]] + float(rng.normal(0, 0.2))
            rows.append({"ts": ts, "symbol": s, **feats, cfg.ml_sleeve.target: y, cfg.ml_sleeve.eval_target: y * 0.01})
    u = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))

    as_of = T0 + timedelta(days=145)
    bundle = fit_v1_bundle(u, cfg, as_of_ts=as_of, num_boost_round=25, early_stopping_rounds=10, min_train_rows=100)
    mdir = tmp_path / "models" / "demo"
    bundle.save(mdir)
    loaded = V1ModelBundle.load(mdir, expected_cfg=cfg)
    p1 = bundle.predict(u.filter(pl.col("ts") == as_of))
    p2 = loaded.predict(u.filter(pl.col("ts") == as_of))
    np.testing.assert_allclose(p1["pred"].to_numpy(), p2["pred"].to_numpy(), rtol=1e-12, atol=1e-12)

    # Hash guard rejects mismatched models
    bad = mdir / "bundle.json"
    bad.write_text(bad.read_text(encoding="utf-8").replace(cfg.feature_hash, "deadbeef00000000"), encoding="utf-8")
    with pytest.raises(ValueError, match="feature hash mismatch"):
        V1ModelBundle.load(mdir, expected_cfg=cfg)

    # Risk gate & drawdown circuit breaker
    w = pl.DataFrame({
        "ts": [T0] * 4,
        "symbol": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"],
        "weight": [0.05, 0.05, -0.05, -0.05],
    })
    rep_ok, _ = check_pre_trade_risk(
        w, cfg.risk_limits, as_of_ts=T0 + timedelta(hours=1), latest_data_ts=T0, active_universe_count=50
    )
    assert rep_ok.ok and not rep_ok.halted
    rep_halt, flat = check_pre_trade_risk(
        w, cfg.risk_limits, as_of_ts=T0, latest_data_ts=T0, active_universe_count=50, trailing_24h_ret=-0.10
    )
    assert not rep_halt.ok and rep_halt.halted and flat["weight"].abs().sum() == 0.0


def test_paper_ledger_exact_reconciliation_and_execution_planner(tmp_path: Path):
    cfg = load_strategy_cfg("configs/strategy_demo.yaml")
    rng = np.random.default_rng(99)
    n_h = 72
    syms = ["A", "B", "C", "D"]
    ts_np = np.array([np.datetime64(T0.replace(tzinfo=None)) + np.timedelta64(i, "h") for i in range(n_h)])

    close = np.zeros((n_h, len(syms)))
    close[0] = [100.0, 50.0, 20.0, 10.0]
    for i in range(1, n_h):
        close[i] = close[i - 1] * (1.0 + rng.normal(0.0, 0.015, len(syms)))
    close[51:, 3] = np.nan
    funding = np.zeros((n_h, len(syms)))
    for i in range(7, n_h, 8):
        funding[i] = rng.normal(0.0002, 0.0005, len(syms))
    funding[51:, 3] = 0.0

    panel = Panel(ts=ts_np, symbols=syms, close=close, funding=funding)
    sched = {
        0: {"A": 0.30, "B": 0.20, "C": -0.30, "D": -0.20},
        24: {"A": -0.25, "B": 0.35, "C": 0.15, "D": -0.25},
        48: {"A": 0.40, "B": -0.10, "C": -0.20, "D": -0.10},
    }
    w_df = pl.DataFrame([
        {"ts": T0 + timedelta(hours=idx), "symbol": s, "weight": val}
        for idx, wm in sched.items()
        for s, val in wm.items()
    ]).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))

    bt = run_backtest(
        panel, w_df, costs=CostModel(cfg.costs.fee_bps, cfg.costs.slippage_bps, cfg.costs.funding), delay=1
    )
    valid = np.isfinite(close)
    last_bar = np.where(valid.any(axis=0), n_h - 1 - np.argmax(valid[::-1], axis=0), -1)
    alive_mat = np.arange(n_h)[:, None] < np.where(last_bar == n_h - 1, n_h, last_bar)[None, :]

    ledger = PaperLedger(tmp_path / "paper_demo", cfg)
    eq_rows = []
    for i in range(n_h):
        px = {syms[j]: float(close[i, j]) for j in range(len(syms)) if np.isfinite(close[i, j])}
        fn = {syms[j]: float(funding[i, j]) for j in range(len(syms)) if funding[i, j] != 0.0}
        alive = {syms[j] for j in range(len(syms)) if alive_mat[i, j]}
        tgt = sched.get(i - 1)
        er, _ = ledger.settle_bar(
            T0 + timedelta(hours=i), px, fn, rebalance_target=tgt, rebalance_unscaled=tgt, alive_symbols=alive
        )
        eq_rows.append(er)
    ledger.persist_batch(eq_rows, [], [w_df])

    np.testing.assert_allclose(np.array([r["equity"] for r in eq_rows]), bt.equity, rtol=1e-10, atol=1e-10)
    assert 0.25 <= compute_vol_scale([0.001, -0.001] * 200, 0.15, 336, 0.25, 1.0) <= 1.0

    # TWAP / Post-Only execution planner
    rules = {"BTCUSDT": SymbolRules("BTCUSDT", step_size=0.001, tick_size=0.1, min_notional=10.0)}
    orders = plan_rebalance_orders(
        prev_weights={"BTCUSDT": 0.0},
        target_weights={"BTCUSDT": 0.05},
        equity_usd=100000.0,
        mid_prices={"BTCUSDT": 50000.0},
        rules=rules,
        max_slice_usd=1500.0,
    )
    assert len(orders) == 4 and all(o.order_type == "LIMIT_MAKER" and o.side == "BUY" for o in orders)


def test_idempotent_vision_step_and_audit_and_health(tmp_path: Path):
    cfg = load_strategy_cfg("configs/strategy_demo.yaml")
    cfg = replace(cfg, universe=replace(cfg.universe, min_active_names=10, history_lookback_hours=760))
    syms = tuple(["BTCUSDT"] + [f"S{i}USDT" for i in range(11)])
    kl_all = _synth_klines(860, syms)

    rng = np.random.default_rng(7)
    rows = []
    for d in range(130):
        ts = T0 + timedelta(days=d)
        for s in syms:
            feats = {f: float(rng.uniform(-0.5, 0.5)) for f in cfg.rank_features}
            y = 0.5 * feats[cfg.rank_features[0]] + float(rng.normal(0, 0.2))
            rows.append({"ts": ts, "symbol": s, **feats, cfg.ml_sleeve.target: y, cfg.ml_sleeve.eval_target: y * 0.01})
    u_train = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("ms", "UTC")))
    mdir = tmp_path / "models" / "demo"
    fit_v1_bundle(u_train, cfg, as_of_ts=T0 + timedelta(days=125), num_boost_round=15, min_train_rows=100).save(mdir)

    cand_path = tmp_path / "cands.json"
    cand_path.write_text(json.dumps({"symbols": list(syms)}), encoding="utf-8")

    class _FakeFeed:
        def __init__(self, end_day: datetime) -> None:
            self.end_day = end_day
            self.calls = 0

        def latest_periods(self) -> tuple[datetime, str, str]:
            return self.end_day, "2024-01", "2024-01"

        def fetch_window(self, symbols, start_dt, end_dt, last_k, last_f):
            self.calls += 1
            end_cut = end_dt.replace(hour=23)
            empty_fn = pl.DataFrame(
                schema={"symbol": pl.Utf8, "ts": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64}
            )
            kl_map = {s: kl_all.filter((pl.col("symbol") == s) & (pl.col("ts") <= end_cut)) for s in symbols}
            return kl_map, {s: empty_fn for s in symbols}

    pdir = tmp_path / "paper" / "demo"
    f1 = _FakeFeed(datetime(2024, 2, 3, tzinfo=UTC))
    r1 = run_vision_step(cfg, mdir, pdir, candidates_path=cand_path, start_date="2024-02-02", feed=f1)
    assert r1["updated"] is True and r1["bars_settled"] == 48 and (pdir / "dashboard.html").exists()

    # Second run on same day is strictly idempotent
    r2 = run_vision_step(cfg, mdir, pdir, candidates_path=cand_path, feed=f1)
    assert r2["updated"] is False and f1.calls == 1

    # Alpha Health monitor on ledger
    h = compute_ledger_health(pdir)
    assert h["strategy_id"] == "demo_cs_v0" and ("OK" in format_health_badge(h) or h["status"] in ("OK", "WARN"))
    assert compute_psi(rng.normal(0, 1, 500), rng.normal(1.2, 1, 200)) > 0.25
    assert compute_weight_return_ic(
        pl.DataFrame({"ts": [T0] * 12, "symbol": list(syms), "weight": np.linspace(-0.05, 0.05, 12)}),
        pl.DataFrame({"ts": [T0] * 12, "symbol": list(syms), "fwd_ret": np.linspace(-0.02, 0.02, 12)}),
    ) == pytest.approx(1.0, abs=1e-6)

    # Statistical audit library checks
    strong = rng.normal(0.0020, 0.010, size=1400)
    assert deflated_sharpe_ratio(strong, n_trials=45)["dsr"] > 0.99
    mat = rng.normal(0.0, 0.01, size=(720, 8))
    mat[:, 0] = rng.normal(0.0015, 0.008, size=720)
    assert cscv_pbo(mat, n_blocks=12)["pbo"] < 0.05
    ci = block_bootstrap_ci(strong, block_len=7, n_boot=200, seed=42)
    assert ci["sharpe_p025"] < ci["sharpe_p500"] < ci["sharpe_p975"]
    ltd = leave_top_days_out(strong, drop_ks=(5, 10))
    assert ltd[0]["sharpe"] > ltd[1]["sharpe"] > ltd[2]["sharpe"]

    # Daily report formatting check
    rep, safe = check_pre_trade_risk(
        pl.DataFrame({"ts": [T0] * 2, "symbol": ["BTCUSDT", "ETHUSDT"], "weight": [0.05, -0.05]}), cfg.risk_limits
    )
    md = format_daily_report(
        strategy_id="demo_cs_v0",
        ts_str="2025-01-01 00:00 UTC",
        equity_usd=10000.0,
        initial_capital_usd=10000.0,
        day_ret=0.0,
        cum_ret=0.0,
        drawdown=0.0,
        vol_scale=1.0,
        day_turnover=0.0,
        day_cost_ret=0.0,
        day_funding_ret=0.0,
        risk=rep,
        weights=safe,
    )
    assert "demo_cs_v0" in md
