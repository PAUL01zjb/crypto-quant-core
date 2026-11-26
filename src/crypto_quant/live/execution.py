"""Execution planning & Maker/TWAP order-slicing module for live trading (P2/P3).

Converts target portfolio weights into exchange-compliant parent & child orders respecting
Binance USDT-M ``stepSize``, ``tickSize``, and ``minNotional``, with Post-Only Maker slicing
and Taker fallback cost estimation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolRules:
    symbol: str
    tick_size: float = 0.0001
    step_size: float = 0.001
    min_qty: float = 0.001
    min_notional: float = 5.0

    @classmethod
    def from_binance_exchange_info(cls, sym_info: dict) -> SymbolRules:
        tick, step, min_qty, min_notional = 0.0001, 0.001, 0.001, 5.0
        for f in sym_info.get("filters", []):
            ft = f.get("filterType")
            if ft == "PRICE_FILTER":
                tick = float(f.get("tickSize", tick))
            elif ft == "LOT_SIZE":
                step = float(f.get("stepSize", step))
                min_qty = float(f.get("minQty", min_qty))
            elif ft == "MIN_NOTIONAL":
                min_notional = float(f.get("notional", min_notional))
        return cls(
            symbol=str(sym_info["symbol"]),
            tick_size=tick,
            step_size=step,
            min_qty=min_qty,
            min_notional=min_notional,
        )


@dataclass(frozen=True)
class ChildOrder:
    symbol: str
    side: str               # "BUY" | "SELL"
    order_type: str         # "LIMIT_MAKER" | "MARKET_FALLBACK"
    qty: float
    limit_price: float | None
    slice_idx: int
    total_slices: int
    est_notional_usd: float


def round_step(value: float, step: float, mode: str = "floor") -> float:
    if step <= 0:
        return value
    n = value / step
    k = math.floor(n + 1e-12) if mode == "floor" else round(n)
    # Trim binary float noise cleanly based on decimal places of step
    decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return round(k * step, decimals + 2)


def plan_rebalance_orders(
    prev_weights: dict[str, float],
    target_weights: dict[str, float],
    equity_usd: float,
    mid_prices: dict[str, float],
    rules: dict[str, SymbolRules] | None = None,
    *,
    min_rebal_weight_diff: float = 0.002,
    max_slice_usd: float = 2000.0,
    maker_offset_bps: float = 1.0,
) -> list[ChildOrder]:
    """Generate exchange-compliant Maker TWAP child orders for a portfolio rebalance.

    - Skips dust trades whose ``|delta_w| < min_rebal_weight_diff`` or notional ``< min_notional``.
    - Splits orders larger than ``max_slice_usd`` into equal Post-Only Maker child slices priced
      ``maker_offset_bps`` passive of mid price (buy below mid, sell above mid).
    """
    if equity_usd <= 0:
        return []
    rules = rules or {}
    all_syms = sorted(set(prev_weights) | set(target_weights))
    orders: list[ChildOrder] = []

    for sym in all_syms:
        dw = target_weights.get(sym, 0.0) - prev_weights.get(sym, 0.0)
        if abs(dw) < min_rebal_weight_diff:
            continue
        px = mid_prices.get(sym)
        if px is None or px <= 0 or not math.isfinite(px):
            continue
        rule = rules.get(sym, SymbolRules(symbol=sym))
        notional = abs(dw) * equity_usd
        if notional < rule.min_notional:
            continue

        raw_qty = notional / px
        total_qty = round_step(raw_qty, rule.step_size, mode="floor")
        if total_qty < rule.min_qty or total_qty * px < rule.min_notional:
            continue

        side = "BUY" if dw > 0 else "SELL"
        n_slices = max(1, int(math.ceil((total_qty * px) / max(max_slice_usd, rule.min_notional))))
        # Ensure each child slice stays above min_notional
        while n_slices > 1 and (total_qty / n_slices) * px < rule.min_notional:
            n_slices -= 1

        base_slice_qty = round_step(total_qty / n_slices, rule.step_size, mode="floor")
        rem_qty = total_qty
        offset = maker_offset_bps * 1e-4
        raw_lim = px * (1.0 - offset) if side == "BUY" else px * (1.0 + offset)
        lim_px = round_step(raw_lim, rule.tick_size, mode="round")

        for k in range(n_slices):
            q = round_step(rem_qty, rule.step_size, mode="floor") if k == n_slices - 1 else base_slice_qty
            if q < rule.min_qty:
                continue
            rem_qty = max(0.0, rem_qty - q)
            orders.append(
                ChildOrder(
                    symbol=sym,
                    side=side,
                    order_type="LIMIT_MAKER",
                    qty=q,
                    limit_price=lim_px,
                    slice_idx=k,
                    total_slices=n_slices,
                    est_notional_usd=q * px,
                )
            )
    return orders


def estimate_execution_cost_bps(
    maker_fill_rate: float = 0.70,
    maker_fee_bps: float = 2.0,
    maker_slip_bps: float = 1.0,
    taker_fee_bps: float = 5.0,
    taker_slip_bps: float = 3.0,
) -> float:
    """Blended one-way execution cost in bps for hybrid Post-Only Maker + Taker fallback."""
    if not (0.0 <= maker_fill_rate <= 1.0):
        raise ValueError("maker_fill_rate must be in [0, 1]")
    maker_cost = maker_fee_bps + maker_slip_bps
    taker_cost = taker_fee_bps + taker_slip_bps
    return maker_fill_rate * maker_cost + (1.0 - maker_fill_rate) * taker_cost
