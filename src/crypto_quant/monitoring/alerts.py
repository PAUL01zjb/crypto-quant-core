"""Daily paper/live report formatting and optional webhook alerting (Feishu / Telegram / JSON)."""

from __future__ import annotations

import os

import httpx
import polars as pl

from crypto_quant.live.risk import RiskReport


def format_daily_report(
    *,
    strategy_id: str,
    ts_str: str,
    equity_usd: float,
    initial_capital_usd: float,
    day_ret: float,
    cum_ret: float,
    drawdown: float,
    vol_scale: float,
    day_turnover: float,
    day_cost_ret: float,
    day_funding_ret: float,
    risk: RiskReport,
    weights: pl.DataFrame,
) -> str:
    """Render a concise Chinese Markdown daily trading & risk report."""
    status = "✅ 正常" if risk.ok else ("🛑 熔断平仓" if risk.halted else "⚠️ 风控告警")
    top_long = weights.filter(pl.col("weight") > 1e-6).sort("weight", descending=True).head(5)
    top_short = weights.filter(pl.col("weight") < -1e-6).sort("weight").head(5)

    def _fmt_leg(df: pl.DataFrame) -> str:
        if df.height == 0:
            return "无"
        return ", ".join(f"`{r[0]}` {r[1]:+.2%}" for r in df.select("symbol", "weight").iter_rows())

    lines = [
        f"# 纸面交易日报 · `{strategy_id}` ({ts_str})",
        "",
        f"- **运行状态**：{status}",
        f"- **账户净值**：${equity_usd:,.2f}（初始 ${initial_capital_usd:,.0f}，累计 {cum_ret:+.2%}）",
        f"- **过去 24h 收益**：{day_ret:+.2%}（资金费率 {day_funding_ret:+.3%}，交易成本 {day_cost_ret:+.3%}）",
        f"- **当前回撤**：{drawdown:.2%}",
        f"- **仓位与风控**：持仓 {risk.n_positions} 币种 ｜ 总杠杆 {risk.gross_lev:.2f}x"
        f"（Vol-Target 系数 {vol_scale:.2f}）｜ 净敞口 {risk.net_exposure:+.2%} ｜ 24h 换手 {day_turnover:.2f}x",
        f"- **Top-5 多头**：{_fmt_leg(top_long)}",
        f"- **Top-5 空头**：{_fmt_leg(top_short)}",
    ]
    if risk.warnings:
        lines.append(f"- **风控提示**：{'; '.join(risk.warnings)}")
    if risk.violations:
        lines.append(f"- **风控违例**：{'; '.join(risk.violations)}")
    return "\n".join(lines) + "\n"


def send_webhook(text: str, webhook_url: str | None = None, timeout_s: float = 10.0) -> bool:
    """Post a daily report or alert to Feishu / Telegram / generic webhook (no-op if URL unset)."""
    url = webhook_url or os.environ.get("CQ_WEBHOOK_URL")
    if not url:
        return False
    if "feishu.cn" in url or "larksuite.com" in url:
        payload = {"msg_type": "text", "content": {"text": text}}
    elif "api.telegram.org" in url:
        chat_id = os.environ.get("CQ_TELEGRAM_CHAT_ID", "")
        payload = {"chat_id": chat_id, "text": text}
    else:
        payload = {"text": text}
    r = httpx.post(url, json=payload, timeout=timeout_s)
    r.raise_for_status()
    return True
