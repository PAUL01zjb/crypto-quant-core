"""Event-ordered, matrix-based portfolio backtester for 1h bars.

Timeline convention (all UTC)::

    row t  <->  kline with open time ts[t]; close price C[t] is observed at ts[t] + 1h.

- A target-weight row at ``t`` may only use information available at C[t] (bar close).
- With ``delay=d`` the target is executed at C[t+d]. ``delay=0`` trades at the signal bar's close
  (optimistic); the default ``delay=1`` waits one bar (conservative for 1h–1d strategies).
- Between rebalances positions are held in *quantity* terms, so weights drift with prices.
- Funding with timestamp T is charged on the position held over the bar ending at T
  (long pays when the rate is positive).
- A symbol is force-closed at its final bar (delisting). Temporary data gaps are held through:
  the position can't be changed mid-gap and the price move across the gap is booked on return.

Weights are fractions of current equity: ``sum(|w|)`` is gross leverage, ``sum(w)`` net exposure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from crypto_quant.backtest.costs import CostModel

BARS_PER_YEAR = 24 * 365


# ----------------------------------------------------------------------------- data
@dataclass
class Panel:
    """Wide (T x N) market matrices on a common hourly grid."""

    ts: np.ndarray            # (T,) datetime64[ms], UTC open times
    symbols: list[str]        # (N,)
    close: np.ndarray         # (T, N) float, NaN when no bar
    funding: np.ndarray       # (T, N) float, 0 when no funding event at the bar's close
    quote_volume: np.ndarray | None = None  # (T, N) USDT turnover per bar, 0 when no bar

    @property
    def shape(self) -> tuple[int, int]:
        return self.close.shape

    def index_frame(self) -> pl.DataFrame:
        return pl.DataFrame({"ts": self.ts}).with_columns(pl.col("ts").dt.replace_time_zone("UTC"))


def _grid(df: pl.DataFrame, col: str, ts_index: pl.DataFrame, symbols: list[str], fill) -> np.ndarray:
    wide = (
        df.pivot(on="symbol", index="ts", values=col, aggregate_function="last")
        .join(ts_index, on="ts", how="right")
        .sort("ts")
    )
    for s in symbols:
        if s not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(s))
    out = wide.select(symbols)
    if fill is not None:
        out = out.fill_null(fill)
    return out.to_numpy().astype(np.float64)


def build_panel(klines: pl.DataFrame, funding: pl.DataFrame | None = None) -> Panel:
    """Build a :class:`Panel` from long-format klines (symbol, ts, close[, quote_volume]) and
    funding (symbol, ts, funding_rate)."""
    has_qv = "quote_volume" in klines.columns
    klines = klines.select("symbol", "ts", "close", *(["quote_volume"] if has_qv else []))
    symbols = sorted(klines["symbol"].unique().to_list())
    t0, t1 = klines["ts"].min(), klines["ts"].max()
    ts_index = pl.DataFrame({"ts": pl.datetime_range(t0, t1, "1h", eager=True, time_zone="UTC")})
    close = _grid(klines, "close", ts_index, symbols, None)
    close = np.where(np.isfinite(close), close, np.nan)
    qv = _grid(klines, "quote_volume", ts_index, symbols, 0.0) if has_qv else None

    fund = np.zeros_like(close)
    if funding is not None and funding.height:
        f = (
            funding.select("symbol", "ts", "funding_rate")
            # funding at T belongs to the bar that closes at T, i.e. opens at T - 1h
            .with_columns((pl.col("ts").dt.truncate("1h") - pl.duration(hours=1)).alias("ts"))
            .filter(pl.col("symbol").is_in(symbols))
            .group_by("symbol", "ts").agg(pl.col("funding_rate").sum())
        )
        fund = _grid(f, "funding_rate", ts_index, symbols, 0.0)

    return Panel(ts=ts_index["ts"].dt.replace_time_zone(None).to_numpy(), symbols=symbols,
                 close=close, funding=fund, quote_volume=qv)


def load_panel(raw_dir: Path, symbols: list[str] | None = None,
               start: str | None = None, end: str | None = None) -> Panel:
    """Load the raw lake (``{raw_dir}/klines_1h``, ``{raw_dir}/funding``) into a :class:`Panel`."""

    def scan(ds: str) -> pl.LazyFrame | None:
        d = raw_dir / ds
        if not any(d.glob("*.parquet")):
            return None
        lf = pl.scan_parquet(str(d / "*.parquet"))
        if symbols:
            lf = lf.filter(pl.col("symbol").is_in(symbols))
        if start:
            lf = lf.filter(pl.col("ts") >= pl.lit(start).str.to_datetime().dt.replace_time_zone("UTC"))
        if end:
            lf = lf.filter(pl.col("ts") < pl.lit(end).str.to_datetime().dt.replace_time_zone("UTC"))
        return lf

    k = scan("klines_1h")
    if k is None:
        raise FileNotFoundError(f"no klines under {raw_dir / 'klines_1h'}")
    f = scan("funding")
    return build_panel(
        k.select("symbol", "ts", "close", "quote_volume").collect(),
        f.select("symbol", "ts", "funding_rate").collect() if f is not None else None,
    )


def weights_to_matrix(weights: pl.DataFrame, panel: Panel) -> np.ndarray:
    """Long (ts, symbol, weight) -> (T, N) matrix; rows without any entry are NaN (= hold)."""
    idx = panel.index_frame().with_row_index("_row")
    sym_idx = {s: i for i, s in enumerate(panel.symbols)}
    w = (
        weights.with_columns(pl.col("ts").cast(idx.schema["ts"]))
        .join(idx, on="ts", how="inner")
        .filter(pl.col("symbol").is_in(list(sym_idx)))
    )
    out = np.full(panel.shape, np.nan)
    rows = w["_row"].to_numpy()
    out[np.unique(rows)] = 0.0  # a rebalance row: unspecified symbols -> flat
    cols = np.array([sym_idx[s] for s in w["symbol"].to_list()], dtype=np.int64)
    out[rows, cols] = w["weight"].to_numpy()
    return out


# ------------------------------------------------------------------------- backtest
@dataclass
class BacktestResult:
    ts: np.ndarray
    equity: np.ndarray        # (T,) equity after costs, starts at 1.0
    ret: np.ndarray           # (T,) net return per bar
    gross_ret: np.ndarray     # price pnl only
    funding_ret: np.ndarray   # funding pnl (negative = paid)
    cost_ret: np.ndarray      # trading costs (negative)
    turnover: np.ndarray      # traded notional / equity per bar
    gross_lev: np.ndarray     # sum |w| after rebalancing
    net_exp: np.ndarray       # sum w after rebalancing
    positions: np.ndarray     # (T, N) weights held over the *next* bar

    def frame(self) -> pl.DataFrame:
        return pl.DataFrame({
            "ts": self.ts, "equity": self.equity, "ret": self.ret, "gross_ret": self.gross_ret,
            "funding_ret": self.funding_ret, "cost_ret": self.cost_ret, "turnover": self.turnover,
            "gross_lev": self.gross_lev, "net_exp": self.net_exp,
        }).with_columns(pl.col("ts").dt.replace_time_zone("UTC"))

    def stats(self, bars_per_year: int = BARS_PER_YEAR) -> dict[str, float]:
        r = self.ret
        n = len(r)
        years = n / bars_per_year
        total = float(self.equity[-1] - 1.0) if n else 0.0
        cagr = float(self.equity[-1] ** (1 / years) - 1) if n and self.equity[-1] > 0 else -1.0
        vol = float(np.std(r, ddof=1) * np.sqrt(bars_per_year)) if n > 1 else 0.0
        sharpe = float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(bars_per_year)) if n > 1 and np.std(r) > 0 else 0.0
        peak = np.maximum.accumulate(self.equity)
        mdd = float(np.min(self.equity / peak - 1)) if n else 0.0
        return {
            "total_return": total,
            "cagr": cagr,
            "ann_vol": vol,
            "sharpe": sharpe,
            "max_drawdown": mdd,
            "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
            "ann_turnover": float(self.turnover.sum() / years) if years else 0.0,
            "avg_gross_lev": float(self.gross_lev.mean()) if n else 0.0,
            "ann_cost": float(self.cost_ret.sum() / years) if years else 0.0,
            "ann_funding": float(self.funding_ret.sum() / years) if years else 0.0,
        }


def run_backtest(panel: Panel, target: np.ndarray | pl.DataFrame,
                 costs: CostModel | None = None, delay: int = 1) -> BacktestResult:
    """Simulate a target-weight schedule.

    ``target``: (T, N) matrix where a row of NaN means "no rebalance" and any other row is the full
    target vector (NaN entries -> 0), or a long ``(ts, symbol, weight)`` DataFrame.
    """
    costs = costs or CostModel()
    if isinstance(target, pl.DataFrame):
        target = weights_to_matrix(target, panel)
    C, F = panel.close, panel.funding
    T, N = C.shape
    if target.shape != (T, N):
        raise ValueError(f"target shape {target.shape} != panel shape {(T, N)}")
    if delay < 0:
        raise ValueError("delay must be >= 0")

    tgt = np.full_like(target, np.nan)
    if delay:
        tgt[delay:] = target[:-delay]
    else:
        tgt[:] = target
    rebalance = ~np.all(np.isnan(tgt), axis=1)

    valid = np.isfinite(C)
    # return vs. the last valid close, so a position held across a missing bar keeps the move
    last = pl.DataFrame(C, schema=[str(i) for i in range(N)], nan_to_null=True).fill_null(strategy="forward")
    prev = np.full_like(C, np.nan)
    prev[1:] = last.to_numpy()[:-1]
    R = np.where(valid & np.isfinite(prev), C / np.where(np.isfinite(prev), prev, 1.0) - 1.0, 0.0)
    # a symbol is "delisted" from its final bar on, unless that bar is the end of the sample;
    # temporary gaps (maintenance) are held through, positions just can't be changed mid-gap
    has_bar = valid.any(axis=0)
    last_bar = np.where(has_bar, T - 1 - np.argmax(valid[::-1], axis=0), -1)
    alive = np.arange(T)[:, None] < np.where(last_bar == T - 1, T, last_bar)[None, :]
    fund_rate = F if costs.funding else np.zeros_like(F)
    crate = costs.rate

    eq = 1.0
    h = np.zeros(N)
    out = {k: np.zeros(T) for k in ("equity", "ret", "gross", "fund", "cost", "turn", "glev", "nexp")}
    pos = np.zeros((T, N))
    for t in range(T):
        # 1) mark-to-market over bar t, then funding settled at its close
        g = float(h @ R[t])
        fr = -float(h @ fund_rate[t])
        growth = 1.0 + g + fr
        if growth <= 0:  # wiped out
            growth, h = 0.0, np.zeros(N)
        else:
            h = h * (1.0 + R[t]) / growth
        # 2) rebalance at C[t]; force-flat symbols at their final bar (delisting)
        new = np.nan_to_num(tgt[t]) if rebalance[t] else h.copy()
        new = np.where(alive[t], new, 0.0)
        new = np.where(valid[t], new, h)  # cannot trade without a price this bar
        turn = float(np.abs(new - h).sum())
        c = -turn * crate
        h = new
        step = growth * (1.0 + c) if growth > 0 else 0.0
        eq_prev, eq = eq, eq * step
        out["equity"][t] = eq
        out["ret"][t] = eq / eq_prev - 1.0 if eq_prev > 0 else 0.0
        out["gross"][t], out["fund"][t], out["cost"][t] = g, fr, c
        out["turn"][t], out["glev"][t], out["nexp"][t] = turn, np.abs(h).sum(), h.sum()
        pos[t] = h

    return BacktestResult(
        ts=panel.ts, equity=out["equity"], ret=out["ret"], gross_ret=out["gross"],
        funding_ret=out["fund"], cost_ret=out["cost"], turnover=out["turn"],
        gross_lev=out["glev"], net_exp=out["nexp"], positions=pos,
    )
