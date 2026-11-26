"""Daily reporting, interactive dashboard generation, and webhook alerting (P2)."""

from crypto_quant.monitoring.alerts import format_daily_report, send_webhook
from crypto_quant.monitoring.dashboard import load_dashboard_payload, render_dashboard_html, write_dashboard
from crypto_quant.monitoring.health import (
    compute_ledger_health,
    compute_psi,
    compute_weight_return_ic,
    format_health_badge,
)

__all__ = [
    "compute_ledger_health",
    "compute_psi",
    "compute_weight_return_ic",
    "format_daily_report",
    "format_health_badge",
    "load_dashboard_payload",
    "render_dashboard_html",
    "send_webhook",
    "write_dashboard",
]
