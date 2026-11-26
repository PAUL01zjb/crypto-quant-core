"""Transaction-cost model.

Defaults reflect Binance USDT-M VIP0 taker fee (5 bp) plus a conservative slippage
allowance for liquid perps. Costs are charged on traded notional (turnover).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    fee_bps: float = 5.0        # exchange fee per side, bp of notional
    slippage_bps: float = 3.0   # half-spread + impact, bp of notional
    funding: bool = True        # apply perpetual funding payments

    @property
    def rate(self) -> float:
        """Total cost per unit of traded notional."""
        return (self.fee_bps + self.slippage_bps) / 1e4
