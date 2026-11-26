from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from crypto_quant.backtest import CostModel, build_panel, run_backtest

T0 = datetime(2024, 1, 1, tzinfo=UTC)
FREE = CostModel(fee_bps=0, slippage_bps=0, funding=False)


def make_klines(prices: dict[str, list[float | None]]) -> pl.DataFrame:
    rows = []
    for s, ps in prices.items():
        for i, p in enumerate(ps):
            if p is not None:
                rows.append({"symbol": s, "ts": T0 + timedelta(hours=i), "close": float(p)})
    return pl.DataFrame(rows)


def target_rows(panel, rows: dict[int, dict[str, float]]) -> np.ndarray:
    m = np.full(panel.shape, np.nan)
    for t, ws in rows.items():
        m[t] = 0.0
        for s, w in ws.items():
            m[t, panel.symbols.index(s)] = w
    return m


def test_buy_and_hold_matches_price():
    p = build_panel(make_klines({"A": [100, 110, 99, 120, 130]}))
    res = run_backtest(p, target_rows(p, {0: {"A": 1.0}}), FREE, delay=0)
    assert res.equity[-1] == pytest.approx(1.3)


def test_delay_shifts_entry():
    p = build_panel(make_klines({"A": [100, 110, 99, 120, 130]}))
    res = run_backtest(p, target_rows(p, {0: {"A": 1.0}}), FREE, delay=1)
    assert res.equity[-1] == pytest.approx(130 / 110)


def test_weights_drift_between_rebalances():
    p = build_panel(make_klines({"A": [100, 200, 200], "B": [100, 100, 50]}))
    res = run_backtest(p, target_rows(p, {0: {"A": 0.5, "B": 0.5}}), FREE, delay=0)
    # after bar 1: A doubled -> equity 1.5, weights A=2/3, B=1/3 ; bar 2: B halves -> 1.5 - 0.25
    assert res.equity[1] == pytest.approx(1.5)
    assert res.positions[1, 0] == pytest.approx(2 / 3)
    assert res.equity[2] == pytest.approx(1.25)
    assert res.turnover[1:].sum() == 0


def test_costs_charged_on_turnover():
    p = build_panel(make_klines({"A": [100] * 4}))
    cm = CostModel(fee_bps=5, slippage_bps=5, funding=False)
    res = run_backtest(p, target_rows(p, {0: {"A": 1.0}, 2: {"A": -1.0}}), cm, delay=0)
    assert res.turnover.sum() == pytest.approx(3.0)
    assert res.equity[-1] == pytest.approx((1 - 0.001) * (1 - 0.002))


def test_funding_long_pays_positive_rate():
    k = make_klines({"A": [100] * 10})
    f = pl.DataFrame({"symbol": ["A"], "ts": [T0 + timedelta(hours=8, milliseconds=1)], "funding_rate": [0.001]})
    p = build_panel(k, f)
    long = run_backtest(p, target_rows(p, {0: {"A": 1.0}}), CostModel(0, 0, True), delay=0)
    short = run_backtest(p, target_rows(p, {0: {"A": -1.0}}), CostModel(0, 0, True), delay=0)
    assert long.equity[-1] == pytest.approx(0.999)
    assert short.equity[-1] == pytest.approx(1.001)
    assert long.funding_ret[7] == pytest.approx(-0.001)  # bar opening 07:00 closes at 08:00


def test_delisted_symbol_force_closed():
    p = build_panel(make_klines({"A": [100, 100, 50, None, None], "B": [100] * 5}))
    res = run_backtest(p, target_rows(p, {0: {"A": 1.0}}), FREE, delay=0)
    assert res.positions[2, 0] == 0.0       # exited at last close
    assert res.equity[-1] == pytest.approx(0.5)


def test_long_weights_frame_input():
    p = build_panel(make_klines({"A": [100, 110, 121], "B": [100, 100, 100]}))
    w = pl.DataFrame({"ts": [T0], "symbol": ["A"], "weight": [1.0]})
    res = run_backtest(p, w, FREE, delay=0)
    assert res.equity[-1] == pytest.approx(1.21)
    s = res.stats()
    assert s["max_drawdown"] == 0.0 and s["total_return"] == pytest.approx(0.21)


def test_gap_is_held_through():
    p = build_panel(make_klines({"A": [100, None, None, 130, 130], "B": [100] * 5}))
    res = run_backtest(p, target_rows(p, {0: {"A": 1.0}, 1: {"A": 0.0}}), FREE, delay=0)
    # can't exit during the gap; the 30 % move is booked when trading resumes
    assert res.positions[2, 0] == pytest.approx(1.0)
    assert res.equity[3] == pytest.approx(1.3)
