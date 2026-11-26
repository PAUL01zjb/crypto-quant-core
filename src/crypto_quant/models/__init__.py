"""Cross-sectional ML training, evaluation, dataset builder, and statistical auditing (Open-Core)."""

from crypto_quant.models.audit import (
    block_bootstrap_ci,
    cscv_pbo,
    deflated_sharpe_ratio,
    extreme_margin_stress,
    leave_top_days_out,
    leave_top_symbols_out,
)
from crypto_quant.models.dataset import add_cs_targets_for_universe, build_daily_research_table
from crypto_quant.models.eval import cross_sectional_ic, summarize_ic
from crypto_quant.models.lgbm import WalkForwardResult, train_walk_forward
from crypto_quant.models.linear import rank_average_ensemble, train_ridge_walk_forward

__all__ = [
    "WalkForwardResult",
    "add_cs_targets_for_universe",
    "block_bootstrap_ci",
    "build_daily_research_table",
    "cross_sectional_ic",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "extreme_margin_stress",
    "leave_top_days_out",
    "leave_top_symbols_out",
    "rank_average_ensemble",
    "summarize_ic",
    "train_ridge_walk_forward",
    "train_walk_forward",
]
