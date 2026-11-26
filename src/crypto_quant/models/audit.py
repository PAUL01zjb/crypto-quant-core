"""Statistical Overfitting Audit & Adversarial Stress-Testing Library (Open-Core).

Implements reusable institutional validation primitives:
  1) Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
  2) Probability of Backtest Overfitting (PBO) via CSCV (Bailey et al. 2015)
  3) Moving-block bootstrap 95% confidence intervals (Sharpe, CAGR, MaxDD)
  4) Leave-Top-Days-Out and Leave-Top-Symbols-Out concentration tests
  5) Cross-margin liquidation, short-squeeze, flash-crash, outage, and funding shock tests
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np
import polars as pl

from crypto_quant.backtest import CostModel, Panel, run_backtest

_NORM = NormalDist(0.0, 1.0)
_EULER_GAMMA = 0.5772156649015329
DAYS_PER_YEAR = 365.0


def _daily_stats(daily_rets: np.ndarray) -> dict[str, float]:
    r = np.asarray(daily_rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 2:
        return {"sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0, "ann_vol": 0.0}
    sd = float(np.std(r, ddof=1))
    sharpe = float(np.mean(r) / sd * math.sqrt(DAYS_PER_YEAR)) if sd > 1e-12 else 0.0
    eq = np.cumprod(1.0 + r)
    years = n / DAYS_PER_YEAR
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if years > 0 and eq[-1] > 0 else -1.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peak - 1.0))
    return {"sharpe": sharpe, "cagr": cagr, "max_dd": max_dd, "ann_vol": sd * math.sqrt(DAYS_PER_YEAR)}


def deflated_sharpe_ratio(
    daily_returns: np.ndarray,
    n_trials: int,
    *,
    sr_var_daily: float | None = None,
) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) on daily returns."""
    r = np.asarray(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 10:
        return {"n_trials": n_trials, "sr_ann": 0.0, "sr0_ann": 0.0, "dsr": 0.0, "skew": 0.0, "kurtosis": 3.0}
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr_d = mu / sd if sd > 1e-12 else 0.0
    z = (r - mu) / (sd if sd > 1e-12 else 1.0)
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    var_sr = float(sr_var_daily) if sr_var_daily is not None else (1.0 / t)
    if n_trials <= 1 or var_sr <= 0.0:
        sr0_d = 0.0
    else:
        q1 = _NORM.inv_cdf(1.0 - 1.0 / n_trials)
        q2 = _NORM.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
        sr0_d = math.sqrt(var_sr) * ((1.0 - _EULER_GAMMA) * q1 + _EULER_GAMMA * q2)

    denom_sq = 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d**2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_stat = (sr_d - sr0_d) * math.sqrt(t - 1.0) / denom
    dsr = float(_NORM.cdf(z_stat))
    return {
        "n_trials": int(n_trials),
        "t_days": int(t),
        "sr_ann": float(sr_d * math.sqrt(DAYS_PER_YEAR)),
        "sr0_ann": float(sr0_d * math.sqrt(DAYS_PER_YEAR)),
        "dsr": dsr,
        "skew": skew,
        "kurtosis": kurt,
    }


def cscv_pbo(daily_return_matrix: np.ndarray, n_blocks: int = 12) -> dict[str, float]:
    """Combinatorially Symmetric Cross-Validation (Bailey et al. 2015) PBO estimate."""
    mat = np.asarray(daily_return_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("daily_return_matrix must have shape (T, M) with M >= 2")
    if n_blocks < 4 or n_blocks % 2 != 0:
        raise ValueError("n_blocks must be an even integer >= 4")
    t_len, m = mat.shape
    blk_size = t_len // n_blocks
    if blk_size < 5:
        raise ValueError("not enough daily observations for requested n_blocks")
    trimmed = mat[: blk_size * n_blocks]
    blocks = trimmed.reshape(n_blocks, blk_size, m)

    b_sum = blocks.sum(axis=1)
    b_sq = (blocks**2).sum(axis=1)
    half = n_blocks // 2
    n_half = float(half * blk_size)

    def _sr(sum_v: np.ndarray, sq_v: np.ndarray) -> np.ndarray:
        mu = sum_v / n_half
        var = np.maximum((sq_v - n_half * (mu**2)) / max(n_half - 1.0, 1.0), 1e-18)
        return mu / np.sqrt(var)

    tot_sum = b_sum.sum(axis=0)
    tot_sq = b_sq.sum(axis=0)

    logits: list[float] = []
    oos_srs: list[float] = []
    for is_idx in itertools.combinations(range(n_blocks), half):
        idx_arr = np.asarray(is_idx)
        is_sum = b_sum[idx_arr].sum(axis=0)
        is_sq = b_sq[idx_arr].sum(axis=0)
        sr_is = _sr(is_sum, is_sq)
        sr_oos = _sr(tot_sum - is_sum, tot_sq - is_sq)
        winner = int(np.argmax(sr_is))
        oos_srs.append(float(sr_oos[winner] * math.sqrt(DAYS_PER_YEAR)))
        rank = 1.0 + float(np.sum(sr_oos < sr_oos[winner])) + 0.5 * float(np.sum(sr_oos == sr_oos[winner]) - 1)
        omega = min(max(rank / (m + 1.0), 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))

    logits_arr = np.asarray(logits, dtype=np.float64)
    oos_arr = np.asarray(oos_srs, dtype=np.float64)
    return {
        "n_blocks": int(n_blocks),
        "n_strategies": int(m),
        "n_splits": int(len(logits_arr)),
        "pbo": float(np.mean(logits_arr <= 0.0)),
        "prob_oos_loss": float(np.mean(oos_arr <= 0.0)),
        "median_oos_sharpe": float(np.median(oos_arr)),
        "mean_logit": float(np.mean(logits_arr)),
    }


def block_bootstrap_ci(
    daily_returns: np.ndarray,
    *,
    block_len: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Moving-block bootstrap returning 95% CIs for annualized Sharpe, CAGR, and MaxDD."""
    r = np.asarray(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < block_len * 2:
        st = _daily_stats(r)
        return {
            "n_boot": 0,
            "block_len": block_len,
            "sharpe_p025": st["sharpe"],
            "sharpe_p500": st["sharpe"],
            "sharpe_p975": st["sharpe"],
            "cagr_p025": st["cagr"],
            "cagr_p500": st["cagr"],
            "cagr_p975": st["cagr"],
            "mdd_p025": st["max_dd"],
            "mdd_p500": st["max_dd"],
            "mdd_p975": st["max_dd"],
        }

    rng = np.random.default_rng(seed)
    n_blocks_draw = math.ceil(t / block_len)
    max_start = t - block_len + 1
    offsets = np.arange(block_len)

    sh_samples = np.empty(n_boot, dtype=np.float64)
    cagr_samples = np.empty(n_boot, dtype=np.float64)
    mdd_samples = np.empty(n_boot, dtype=np.float64)
    years = t / DAYS_PER_YEAR

    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks_draw)
        sample = r[(starts[:, None] + offsets[None, :]).ravel()[:t]]
        sd = float(np.std(sample, ddof=1))
        sh_samples[b] = float(np.mean(sample) / sd * math.sqrt(DAYS_PER_YEAR)) if sd > 1e-12 else 0.0
        eq = np.cumprod(1.0 + sample)
        cagr_samples[b] = float(eq[-1] ** (1.0 / years) - 1.0) if eq[-1] > 0 else -1.0
        mdd_samples[b] = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))

    return {
        "n_boot": int(n_boot),
        "block_len": int(block_len),
        "sharpe_p025": float(np.quantile(sh_samples, 0.025)),
        "sharpe_p500": float(np.quantile(sh_samples, 0.50)),
        "sharpe_p975": float(np.quantile(sh_samples, 0.975)),
        "cagr_p025": float(np.quantile(cagr_samples, 0.025)),
        "cagr_p500": float(np.quantile(cagr_samples, 0.50)),
        "cagr_p975": float(np.quantile(cagr_samples, 0.975)),
        "mdd_p025": float(np.quantile(mdd_samples, 0.025)),
        "mdd_p500": float(np.quantile(mdd_samples, 0.50)),
        "mdd_p975": float(np.quantile(mdd_samples, 0.975)),
    }


def leave_top_days_out(daily_returns: np.ndarray, drop_ks: tuple[int, ...] = (5, 10, 20)) -> list[dict[str, float]]:
    """Zero out the top-k highest daily returns (preserving all losing days) and recompute stats."""
    r = np.asarray(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    out = [{"drop_days": 0, **_daily_stats(r)}]
    order = np.argsort(r)[::-1]
    for k in drop_ks:
        mod = r.copy()
        mod[order[: min(k, len(mod))]] = 0.0
        out.append({"drop_days": int(k), **_daily_stats(mod)})
    return out


def leave_top_symbols_out(
    panel: Panel,
    weights: pl.DataFrame,
    costs: CostModel,
    drop_ks: tuple[int, ...] = (3, 5),
) -> list[dict]:
    """Identify top-k PnL-contributing symbols, zero their weights, and re-run exact hourly backtest."""
    bt_base = run_backtest(panel, weights, costs=costs, delay=1)
    sym_idx = {s: j for j, s in enumerate(panel.symbols)}
    t_len, n_sym = panel.close.shape
    ts_ns = panel.ts.astype("datetime64[ms]").astype(np.int64)
    ts_map = {int(v): i for i, v in enumerate(ts_ns)}
    w_mat = np.zeros((t_len, n_sym), dtype=np.float64)
    rebal_i = np.zeros(t_len, dtype=bool)
    w_ts = weights["ts"].dt.epoch("ms").to_numpy()
    for t_ms, sym, w_val in zip(w_ts, weights["symbol"].to_list(), weights["weight"].to_numpy(), strict=True):
        i = ts_map.get(int(t_ms))
        j = sym_idx.get(sym)
        if i is not None and j is not None and i + 1 < t_len:
            w_mat[i + 1, j] = float(w_val)
            rebal_i[i + 1] = True
    cur = np.zeros(n_sym, dtype=np.float64)
    held = np.zeros((t_len, n_sym), dtype=np.float64)
    for i in range(t_len):
        if rebal_i[i]:
            cur = w_mat[i].copy()
        held[i] = cur
    ret_s = np.zeros((t_len, n_sym), dtype=np.float64)
    p = panel.close
    ok = np.isfinite(p[1:]) & np.isfinite(p[:-1]) & (p[:-1] > 0)
    ret_s[1:] = np.where(ok, p[1:] / np.where(ok, p[:-1], 1.0) - 1.0, 0.0)
    pnl_by_sym = np.sum(held[:-1] * ret_s[1:] - held[:-1] * panel.funding[1:], axis=0)
    tot_pos = float(np.sum(np.maximum(pnl_by_sym, 0.0)))
    rank_idx = np.argsort(pnl_by_sym)[::-1]

    b_st = bt_base.stats()
    rows: list[dict] = [
        {
            "drop_symbols": 0,
            "dropped_names": "",
            "pnl_share_removed": 0.0,
            "sharpe": b_st["sharpe"],
            "cagr": b_st["cagr"],
            "max_dd": b_st["max_drawdown"],
        }
    ]
    for k in drop_ks:
        top_j = rank_idx[:k]
        drop_names = [panel.symbols[j] for j in top_j]
        share = float(np.sum(pnl_by_sym[top_j]) / max(tot_pos, 1e-12))
        bt_k = run_backtest(panel, weights.filter(~pl.col("symbol").is_in(drop_names)), costs=costs, delay=1)
        st_k = bt_k.stats()
        rows.append({
            "drop_symbols": int(k),
            "dropped_names": ", ".join(drop_names),
            "pnl_share_removed": share,
            "sharpe": st_k["sharpe"],
            "cagr": st_k["cagr"],
            "max_dd": st_k["max_drawdown"],
        })
    return rows


def extreme_margin_stress(
    panel: Panel,
    weights: pl.DataFrame,
    costs: CostModel,
    *,
    mmr: float = 0.015,
) -> list[dict]:
    """Adversarial extreme-event, outage, funding-shock, and cross-margin liquidation stress suite."""
    bt = run_backtest(panel, weights, costs=costs, delay=1)
    df = bt.frame()
    max_gross = float(df["gross_lev"].max())
    max_abs_net = float(df["net_exp"].abs().max())
    max_single_short = float(weights.filter(pl.col("weight") < 0)["weight"].abs().max())

    def _margin_row(
        scenario: str,
        equity_hit: float,
        gross_lev: float,
        detail: str,
        sharpe_4y: float | None = None,
    ) -> dict:
        post_eq = max(0.0, 1.0 + equity_hit)
        maint_req = mmr * gross_lev
        margin_ratio = post_eq / maint_req if maint_req > 1e-9 else 999.0
        return {
            "scenario": scenario,
            "equity_hit": equity_hit,
            "post_shock_equity": post_eq,
            "gross_lev": gross_lev,
            "margin_cushion_x": margin_ratio,
            "liquidated": bool(post_eq <= maint_req),
            "sharpe_4y": sharpe_4y,
            "detail": detail,
        }

    rows: list[dict] = []
    for mult, lbl in [(1.50, "Single_Short_Squeeze_+150%_1h"), (3.00, "Single_Short_Squeeze_+300%_1h")]:
        rows.append(
            _margin_row(
                lbl,
                -max_single_short * mult,
                max_gross,
                f"max_short={max_single_short:.2%} x +{mult:.0%} jump at peak gross={max_gross:.2f}x",
            )
        )

    flash_hit = -(max_abs_net * 0.40 + 0.05 * 0.10 + max_gross * 5.0 * 3e-4)
    rows.append(
        _margin_row(
            "Flash_Crash_-30%BTC_-40%Alts_5xSlip",
            flash_hit,
            max_gross,
            f"peak |net|={max_abs_net:.2%} x 40% + residual dispersion + 5x slippage",
        )
    )

    for d_h in (6, 24, 72):
        st_d = run_backtest(panel, weights, costs=costs, delay=d_h).stats()
        rows.append(
            _margin_row(
                f"API_Outage_Delay_{d_h}h",
                st_d["max_drawdown"],
                max_gross,
                f"delay={d_h}h: Sh={st_d['sharpe']:.2f}, CAGR={st_d['cagr']:.1%}, MDD={st_d['max_drawdown']:.1%}",
                sharpe_4y=st_d["sharpe"],
            )
        )

    f_arr = df["funding_ret"].to_numpy()
    r_arr = df["ret"].to_numpy()
    r_shock = np.clip(r_arr + np.where(f_arr < 0.0, 4.0 * f_arr, 0.0), -0.99, None)
    eq_shock = np.cumprod(1.0 + r_shock)
    mdd_shock = float(np.min(eq_shock / np.maximum.accumulate(eq_shock) - 1.0))
    sh_shock = float(np.mean(r_shock) / np.std(r_shock, ddof=1) * math.sqrt(24 * 365))
    rows.append(
        _margin_row(
            "Funding_Shock_Adverse_5x",
            mdd_shock,
            max_gross,
            f"negative funding bars x5: Sh={sh_shock:.2f}, MDD={mdd_shock:.1%}",
            sharpe_4y=sh_shock,
        )
    )
    return rows
