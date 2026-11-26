"""Baseline strategies to sanity-check the data lake + backtester end to end.

Usage::

    uv run cq-backtest                         # all baselines, full history in the lake
    uv run cq-backtest --start 2023-01-01 --universe 50 --fee-bps 5 --slippage-bps 3

Baselines (rebalanced daily at 00:00 UTC, executed with a 1-bar delay):

- ``btc_hold``   : 100 % long BTCUSDT.
- ``ew_top``     : equal-weight long the top-N symbols by trailing 30d quote volume.
- ``xs_mom_7d``  : dollar-neutral cross-sectional 7-day momentum within the top-N universe
                   (long top quintile, short bottom quintile, gross leverage 1).

These are *plumbing checks*, not strategies we expect to trade.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from crypto_quant.backtest.costs import CostModel
from crypto_quant.backtest.engine import Panel, load_panel, run_backtest
from crypto_quant.config import load_data_cfg


def _trailing_sum(x: np.ndarray, n: int) -> np.ndarray:
    c = np.cumsum(np.nan_to_num(x), axis=0)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    out[: n - 1] = np.nan
    return out


def liquid_universe(panel: Panel, top_n: int, lookback_h: int = 24 * 30) -> np.ndarray:
    """Boolean (T, N): symbol is among the top-N by trailing quote volume and has a price now."""
    if panel.quote_volume is None:
        raise ValueError("panel has no quote_volume")
    adv = _trailing_sum(panel.quote_volume, lookback_h)
    adv = np.where(np.isfinite(panel.close), adv, np.nan)
    rank = np.argsort(np.argsort(-np.nan_to_num(adv, nan=-1.0), axis=1), axis=1)
    return (rank < top_n) & np.isfinite(adv) & (adv > 0)


def rebalance_rows(panel: Panel, hour: int = 0) -> np.ndarray:
    hours = panel.ts.astype("datetime64[h]").astype(np.int64) % 24
    return hours == hour


def btc_hold(panel: Panel, **_) -> np.ndarray:
    w = np.full(panel.shape, np.nan)
    j = panel.symbols.index("BTCUSDT")
    w[0] = 0.0
    w[0, j] = 1.0
    return w


def ew_top(panel: Panel, universe: np.ndarray, rows: np.ndarray, **_) -> np.ndarray:
    w = np.full(panel.shape, np.nan)
    u = universe[rows].astype(float)
    w[rows] = u / np.maximum(u.sum(axis=1, keepdims=True), 1)
    return w


def xs_momentum(panel: Panel, universe: np.ndarray, rows: np.ndarray,
                lookback_h: int = 24 * 7, q: float = 0.2, **_) -> np.ndarray:
    C = panel.close
    mom = np.full_like(C, np.nan)
    mom[lookback_h:] = C[lookback_h:] / C[:-lookback_h] - 1
    w = np.full(panel.shape, np.nan)
    for t in np.flatnonzero(rows):
        ok = universe[t] & np.isfinite(mom[t])
        idx = np.flatnonzero(ok)
        w[t] = 0.0
        k = int(len(idx) * q)
        if k < 1:
            continue
        order = idx[np.argsort(mom[t, idx])]
        w[t, order[-k:]] = 0.5 / k
        w[t, order[:k]] = -0.5 / k
    return w


STRATEGIES = {"btc_hold": btc_hold, "ew_top": ew_top, "xs_mom_7d": xs_momentum}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--universe", type=int, default=50)
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--slippage-bps", type=float, default=3.0)
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--strategies", nargs="+", choices=sorted(STRATEGIES), default=list(STRATEGIES))
    ap.add_argument("--out", help="output dir (default {lake_root}/../backtests/baselines)")
    args = ap.parse_args(argv)

    cfg = load_data_cfg(args.config)
    panel = load_panel(cfg.raw_dir, start=args.start, end=args.end)
    print(f"[cq-backtest] panel {panel.shape[0]} bars x {panel.shape[1]} symbols, "
          f"{panel.ts[0]} -> {panel.ts[-1]}")
    universe = liquid_universe(panel, args.universe)
    rows = rebalance_rows(panel)
    costs = CostModel(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps)

    out_dir = Path(args.out) if args.out else cfg.lake_root.parent / "backtests" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    for name in args.strategies:
        if name == "btc_hold" and "BTCUSDT" not in panel.symbols:
            continue
        w = STRATEGIES[name](panel, universe=universe, rows=rows)
        res = run_backtest(panel, w, costs, delay=args.delay)
        res.frame().write_parquet(out_dir / f"{name}.parquet")
        stats.append({"strategy": name, **res.stats()})

    table = pl.DataFrame(stats)
    table.write_csv(out_dir / "stats.csv")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        print(table)
    print(f"[cq-backtest] results written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
