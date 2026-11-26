"""Self-contained interactive HTML monitoring dashboard for Paper / Live ledgers (P2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


def load_dashboard_payload(paper_dir: Path) -> dict:
    """Extract compact daily series, holdings, reconciliation, and recent orders from a paper ledger."""
    pdir = Path(paper_dir)
    state = json.loads((pdir / "state.json").read_text(encoding="utf-8"))
    eq_df = pl.read_parquet(pdir / "equity.parquet").sort("ts")
    rec_path = pdir / "reconcile_summary.json"
    reconcile = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}

    # Aggregate hourly equity to daily snapshots for crisp charting
    daily = (
        eq_df.with_columns(day=pl.col("ts").dt.strftime("%Y-%m-%d"))
        .group_by("day", maintain_order=True)
        .agg(
            equity=pl.col("equity").last(),
            equity_usd=pl.col("equity_usd").last(),
            day_ret=((1.0 + pl.col("ret")).product() - 1.0),
            day_funding=pl.col("funding_ret").sum(),
            day_cost=pl.col("cost_ret").sum(),
            day_turn=pl.col("turnover").sum(),
            gross_lev=pl.col("gross_lev").mean(),
            net_exp=pl.col("net_exp").mean(),
        )
        .sort("day")
    )
    eq_arr = daily["equity"].to_numpy()
    dd_arr = eq_arr / np.maximum.accumulate(eq_arr) - 1.0
    cum_fund = np.cumsum(daily["day_funding"].to_numpy())
    cum_cost = np.cumsum(daily["day_cost"].to_numpy())

    # Overall stats from hourly returns
    r = eq_df["ret"].to_numpy()
    n = len(r)
    years = n / (24 * 365) if n else 0.0
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(r) / sd * np.sqrt(24 * 365)) if sd > 0 else 0.0
    cagr = float(eq_arr[-1] ** (1.0 / years) - 1.0) if years > 0 and eq_arr[-1] > 0 else 0.0
    h_eq = eq_df["equity"].to_numpy()
    mdd = float(np.min(h_eq / np.maximum.accumulate(h_eq) - 1.0)) if n else 0.0

    # Active positions sorted by signed weight
    pos_items = [
        {"symbol": s, "weight": float(w)}
        for s, w in state.get("positions", {}).items()
        if abs(float(w)) > 1e-4
    ]
    longs = sorted([x for x in pos_items if x["weight"] > 0], key=lambda x: x["weight"], reverse=True)[:10]
    shorts = sorted([x for x in pos_items if x["weight"] < 0], key=lambda x: x["weight"])[:10]

    # Recent simulated orders
    orders_list: list[dict] = []
    ord_path = pdir / "orders.parquet"
    if ord_path.exists():
        odf = pl.read_parquet(ord_path).sort("ts", descending=True).head(30)
        for row in odf.iter_rows(named=True):
            orders_list.append({
                "ts": row["ts"].strftime("%Y-%m-%d %H:%M"),
                "symbol": row["symbol"],
                "prev_w": round(float(row["prev_weight"]) * 100, 2),
                "tgt_w": round(float(row["target_weight"]) * 100, 2),
                "dw": round(float(row["delta_weight"]) * 100, 2),
                "notional": round(float(row["notional_usd"]), 2),
                "cost": round(float(row["est_cost_usd"]), 2),
            })

    return {
        "meta": {
            "strategy_id": state["strategy_id"],
            "version": state["version"],
            "feature_hash": state["feature_hash"],
            "last_bar_ts": state["last_bar_ts"],
            "last_train_ts": state.get("last_train_ts"),
            "initial_capital_usd": float(state["initial_capital_usd"]),
            "equity_usd": float(state["equity"] * state["initial_capital_usd"]),
            "total_return": float(state["equity"] - 1.0),
            "cagr": cagr,
            "sharpe": sharpe,
            "max_dd": mdd,
            "curr_dd": float(state["equity"] / state["hwm"] - 1.0) if state["hwm"] > 0 else 0.0,
            "n_positions": len(pos_items),
            "gross_lev": float(sum(abs(x["weight"]) for x in pos_items)),
            "net_exp": float(sum(x["weight"] for x in pos_items)),
            "reconcile_max_diff": reconcile.get("max_abs_equity_diff"),
        },
        "series": {
            "days": daily["day"].to_list(),
            "equity": [round(float(x), 5) for x in eq_arr],
            "dd_pct": [round(float(x) * 100, 3) for x in dd_arr],
            "day_ret_pct": [round(float(x) * 100, 3) for x in daily["day_ret"].to_list()],
            "gross_lev": [round(float(x), 3) for x in daily["gross_lev"].to_list()],
            "cum_fund_pct": [round(float(x) * 100, 3) for x in cum_fund],
            "cum_cost_pct": [round(float(x) * 100, 3) for x in cum_cost],
        },
        "longs": longs,
        "shorts": shorts,
        "orders": orders_list,
    }


def render_dashboard_html(payload: dict) -> str:
    """Render a self-contained theme-aware interactive HTML dashboard (Tailwind + Canvas)."""
    data_json = json.dumps(payload, ensure_ascii=False)
    m = payload["meta"]
    title = f"Paper Trading Monitor · {m['strategy_id']} v{m['version']}"
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-4 md:p-6">
  <div class="max-w-6xl mx-auto space-y-4">
    <div class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
      <div>
        <h1 class="text-lg font-semibold tracking-tight">{title}</h1>
        <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
          Frozen Hash <code class="font-mono">{m["feature_hash"]}</code> · Last Bar {m["last_bar_ts"] or "-"}
          · Active Positions: {m["n_positions"]}
        </p>
      </div>
      <div class="flex items-center gap-2 text-xs">
        <span id="badge-reconcile"
          class="px-2.5 py-1 rounded-full bg-[var(--card)] border border-[var(--border)] font-mono"></span>
        <div class="inline-flex rounded-lg border border-[var(--border)] bg-[var(--card)] p-0.5">
          <button data-range="30" class="rng-btn px-2.5 py-1 rounded-md">30D</button>
          <button data-range="90" class="rng-btn px-2.5 py-1 rounded-md">90D</button>
          <button data-range="0"
            class="rng-btn px-2.5 py-1 rounded-md bg-[var(--primary)] text-[var(--primary-foreground)]">ALL</button>
        </div>
      </div>
    </div>

    <div id="kpi-grid" class="grid grid-cols-2 md:grid-cols-6 gap-3"></div>

    <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
      <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-medium">净值曲线与回撤（Net Equity &amp; Drawdown）</span>
          <span id="hover-eq" class="font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <canvas id="cv-eq" class="w-full h-56 block"></canvas>
        <canvas id="cv-dd" class="w-full h-24 block"></canvas>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-medium">因果风控杠杆 &amp; 费率/成本累计</span>
          <span class="font-mono text-[var(--muted-foreground)]">VT 15%</span>
        </div>
        <canvas id="cv-lev" class="w-full h-36 block"></canvas>
        <canvas id="cv-cf" class="w-full h-36 block"></canvas>
      </div>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
        <div class="text-xs font-medium mb-3">当前 Top-10 多头持仓</div>
        <div id="long-bars" class="space-y-1.5 text-xs"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
        <div class="text-xs font-medium mb-3">当前 Top-10 空头持仓</div>
        <div id="short-bars" class="space-y-1.5 text-xs"></div>
      </div>
    </div>

    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4">
      <div class="flex items-center justify-between mb-2">
        <span class="text-xs font-medium">最近模拟调仓流水（Top 30）</span>
        <span class="text-xs text-[var(--muted-foreground)]">Taker 5+3bp 成本模型</span>
      </div>
      <div class="overflow-x-auto">
        <table class="w-full text-xs text-left border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <th class="py-1.5 pr-3">时间 (UTC)</th>
              <th class="py-1.5 pr-3">币种</th>
              <th class="py-1.5 pr-3 text-right">调前权重</th>
              <th class="py-1.5 pr-3 text-right">目标权重</th>
              <th class="py-1.5 pr-3 text-right">变动</th>
              <th class="py-1.5 pr-3 text-right">名义额 (USD)</th>
              <th class="py-1.5 text-right">预估成本</th>
            </tr>
          </thead>
          <tbody id="orders-body" class="font-mono tabular-nums"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const DATA = {data_json};
    let activeRange = 0;

    function cssVar(name) {{
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888';
    }}

    function renderKPIs() {{
      const m = DATA.meta;
      const badge = document.getElementById('badge-reconcile');
      if (m.reconcile_max_diff !== null && m.reconcile_max_diff !== undefined) {{
        badge.textContent = '回测对账误差 ' + m.reconcile_max_diff.toExponential(2);
      }} else {{
        badge.textContent = 'Live Paper Mode';
      }}
      const items = [
        ['账户净值', '$' + m.equity_usd.toLocaleString(undefined, {{maximumFractionDigits: 2}}),
          (m.total_return >= 0 ? '+' : '') + (m.total_return * 100).toFixed(2) + '% 累计'],
        ['年化 Sharpe', m.sharpe.toFixed(2), 'CAGR ' + (m.cagr * 100).toFixed(1) + '%'],
        ['最大回撤', (m.max_dd * 100).toFixed(2) + '%', '当前 ' + (m.curr_dd * 100).toFixed(2) + '%'],
        ['当前总杠杆', m.gross_lev.toFixed(2) + 'x', '净敞口 ' + (m.net_exp * 100).toFixed(2) + '%'],
        ['持仓币种', String(m.n_positions), 'Top-50 纯币池'],
        ['累计费率 / 成本',
          '+' + DATA.series.cum_fund_pct[DATA.series.cum_fund_pct.length - 1].toFixed(2) + '%',
          '成本 ' + DATA.series.cum_cost_pct[DATA.series.cum_cost_pct.length - 1].toFixed(2) + '%'],
      ];
      document.getElementById('kpi-grid').innerHTML = items.map(([k, v, sub]) => `
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3">
          <div class="text-xs text-[var(--muted-foreground)]">${{k}}</div>
          <div class="text-base font-semibold font-mono tabular-nums mt-1">${{v}}</div>
          <div class="text-xs text-[var(--muted-foreground)] font-mono mt-0.5">${{sub}}</div>
        </div>
      `).join('');
    }}

    function renderBars(elId, rows, colorVar) {{
      const maxW = Math.max(...rows.map(r => Math.abs(r.weight)), 0.01);
      document.getElementById(elId).innerHTML = rows.map(r => {{
        const pct = (Math.abs(r.weight) / maxW * 100).toFixed(1);
        return `
          <div class="flex items-center gap-2">
            <span class="w-24 font-mono truncate">${{r.symbol}}</span>
            <div class="flex-1 h-2.5 rounded bg-[var(--background)] overflow-hidden">
              <div style="width:${{pct}}%;background:var(${{colorVar}})" class="h-full rounded"></div>
            </div>
            <span class="w-16 text-right font-mono tabular-nums">${{(r.weight * 100).toFixed(2)}}%</span>
          </div>`;
      }}).join('');
    }}

    function renderOrders() {{
      document.getElementById('orders-body').innerHTML = DATA.orders.map(o => `
        <tr class="border-b border-[var(--border)]/50">
          <td class="py-1.5 pr-3 text-[var(--muted-foreground)]">${{o.ts}}</td>
          <td class="py-1.5 pr-3 font-medium">${{o.symbol}}</td>
          <td class="py-1.5 pr-3 text-right">${{o.prev_w.toFixed(2)}}%</td>
          <td class="py-1.5 pr-3 text-right">${{o.tgt_w.toFixed(2)}}%</td>
          <td class="py-1.5 pr-3 text-right" style="color:var(${{o.dw >= 0 ? '--success' : '--error'}})">
            ${{o.dw >= 0 ? '+' : ''}}${{o.dw.toFixed(2)}}%
          </td>
          <td class="py-1.5 pr-3 text-right">$${{o.notional.toFixed(1)}}</td>
          <td class="py-1.5 text-right text-[var(--muted-foreground)]">$${{o.cost.toFixed(2)}}</td>
        </tr>
      `).join('');
    }}

    function sliceSeries(arr) {{
      return activeRange > 0 ? arr.slice(-activeRange) : arr;
    }}

    function drawLineChart(canvasId, seriesList, opts = {{}}) {{
      const cv = document.getElementById(canvasId);
      const dpr = window.devicePixelRatio || 1;
      const w = cv.clientWidth || 500;
      const h = cv.clientHeight || 150;
      cv.width = w * dpr;
      cv.height = h * dpr;
      const ctx = cv.getContext('2d');
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      const pad = {{l: 48, r: 12, t: 10, b: 22}};
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;
      const allVals = seriesList.flatMap(s => s.vals);
      let vmin = opts.min !== undefined ? opts.min : Math.min(...allVals);
      let vmax = opts.max !== undefined ? opts.max : Math.max(...allVals);
      if (Math.abs(vmax - vmin) < 1e-9) {{ vmax += 1; vmin -= 1; }}
      const span = vmax - vmin;
      const n = seriesList[0].vals.length;
      const xOf = i => pad.l + (n > 1 ? (i / (n - 1)) * pw : pw / 2);
      const yOf = v => pad.t + ph - ((v - vmin) / span) * ph;

      ctx.strokeStyle = cssVar('--border');
      ctx.fillStyle = cssVar('--muted-foreground');
      ctx.font = '11px monospace';
      ctx.lineWidth = 1;
      for (let g = 0; g <= 3; g++) {{
        const y = pad.t + (g / 3) * ph;
        const val = vmax - (g / 3) * span;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillText(opts.fmt ? opts.fmt(val) : val.toFixed(2), 4, y + 4);
      }}

      const days = sliceSeries(DATA.series.days);
      if (days.length > 1) {{
        ctx.fillText(days[0], pad.l, h - 6);
        ctx.fillText(days[days.length - 1], w - pad.r - 68, h - 6);
      }}

      seriesList.forEach(s => {{
        ctx.strokeStyle = cssVar(s.color);
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        s.vals.forEach((v, i) => {{
          const x = xOf(i), y = yOf(v);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
        if (s.fill) {{
          const base = yOf(Math.min(Math.max(0, vmin), vmax));
          ctx.lineTo(xOf(n - 1), base);
          ctx.lineTo(xOf(0), base);
          ctx.closePath();
          ctx.globalAlpha = 0.18;
          ctx.fillStyle = cssVar(s.color);
          ctx.fill();
          ctx.globalAlpha = 1.0;
        }}
      }});
    }}

    function drawAll() {{
      const s = DATA.series;
      drawLineChart('cv-eq', [{{vals: sliceSeries(s.equity), color: '--chart-1'}}], {{fmt: v => v.toFixed(2) + 'x'}});
      drawLineChart('cv-dd', [{{vals: sliceSeries(s.dd_pct), color: '--error', fill: true}}],
                    {{max: 0, fmt: v => v.toFixed(1) + '%'}});
      drawLineChart('cv-lev', [{{vals: sliceSeries(s.gross_lev), color: '--chart-2', fill: true}}],
                    {{min: 0, max: 1.1, fmt: v => v.toFixed(2) + 'x'}});
      drawLineChart('cv-cf', [
        {{vals: sliceSeries(s.cum_fund_pct), color: '--success'}},
        {{vals: sliceSeries(s.cum_cost_pct), color: '--warning'}},
      ], {{fmt: v => v.toFixed(1) + '%'}});
    }}

    document.querySelectorAll('.rng-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        activeRange = Number(btn.dataset.range);
        document.querySelectorAll('.rng-btn').forEach(b => {{
          b.className = 'rng-btn px-2.5 py-1 rounded-md';
        }});
        btn.className = 'rng-btn px-2.5 py-1 rounded-md bg-[var(--primary)] text-[var(--primary-foreground)]';
        drawAll();
      }});
    }});

    renderKPIs();
    renderBars('long-bars', DATA.longs, '--success');
    renderBars('short-bars', DATA.shorts, '--error');
    renderOrders();
    drawAll();
    window.addEventListener('resize', drawAll);
    window.addEventListener('themechange', drawAll);
  </script>
</body>
</html>
"""


def write_dashboard(paper_dir: Path, out_html: Path) -> Path:
    payload = load_dashboard_payload(paper_dir)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_dashboard_html(payload), encoding="utf-8")
    return out_html
