"""CLI for frozen strategy paper trading: train / replay / step / status.

Usage::

    # 1) Train & freeze latest v1 model bundle from Drive/local lake
    CQ_LAKE_ROOT=/tmp/cq_lake uv run cq-paper train --model-dir /tmp/models/v1

    # 2) Run deterministic historical paper replay + backtest reconciliation
    CQ_LAKE_ROOT=/tmp/cq_lake uv run cq-paper replay --start 2026-06-01 \
        --paper-dir /tmp/paper/v1 --model-dir /tmp/models/v1

    # 3) Run daily live paper step against Binance USDT-M REST (supports HTTPS_PROXY)
    uv run cq-paper step --paper-dir ./paper/v1 --model-dir ./models/v1

    # 4) Inspect current paper ledger status & latest report
    uv run cq-paper status --paper-dir ./paper/v1
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from crypto_quant.config import load_data_cfg
from crypto_quant.live.config import load_strategy_cfg
from crypto_quant.live.model_store import fit_v1_bundle
from crypto_quant.live.paper import run_lake_replay, run_live_step, run_vision_step
from crypto_quant.models.dataset import add_cs_targets_for_universe, build_daily_research_table


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--strategy", default="configs/strategy_demo.yaml")
        p.add_argument("--data-config", default="configs/data.yaml")

    p_train = sub.add_parser("train", help="Train and save frozen v1 model bundle from data lake")
    _add_common(p_train)
    p_train.add_argument("--model-dir", required=True, type=Path)
    p_train.add_argument("--as-of", help="UTC ISO date cutoff (default: latest timestamp in lake)")

    p_rep = sub.add_parser("replay", help="Run historical paper replay + backtest reconciliation")
    _add_common(p_rep)
    p_rep.add_argument("--start", required=True, help="replay start date YYYY-MM-DD")
    p_rep.add_argument("--end", help="replay end date YYYY-MM-DD (default: latest)")
    p_rep.add_argument("--paper-dir", required=True, type=Path)
    p_rep.add_argument("--model-dir", required=True, type=Path)

    p_step = sub.add_parser("step", help="Execute one live daily paper-trading step via Binance REST")
    _add_common(p_step)
    p_step.add_argument("--paper-dir", required=True, type=Path)
    p_step.add_argument("--model-dir", required=True, type=Path)
    p_step.add_argument("--base-url", help="override Binance fapi base URL")
    p_step.add_argument("--proxy", help="override HTTPS proxy URL")
    p_step.add_argument("--webhook", help="Feishu/Telegram/generic webhook URL")
    p_step.add_argument("--dry-run", action="store_true", help="compute signal & report without writing state")

    p_vis = sub.add_parser(
        "step-vision", help="Zero-proxy, idempotent T+1 paper step via data.binance.vision"
    )
    _add_common(p_vis)
    p_vis.add_argument("--paper-dir", required=True, type=Path)
    p_vis.add_argument("--model-dir", required=True, type=Path)
    p_vis.add_argument("--candidates", default="configs/vision_candidates_demo.json", type=Path)
    p_vis.add_argument("--start-date", help="initial start date YYYY-MM-DD when creating a brand-new ledger")
    p_vis.add_argument("--workers", type=int, default=24)
    p_vis.add_argument("--webhook", help="Feishu/Telegram/generic webhook URL")
    p_vis.add_argument("--dry-run", action="store_true")

    p_stat = sub.add_parser("status", help="Display current paper-trading status & daily report")
    p_stat.add_argument("--paper-dir", required=True, type=Path)

    p_dash = sub.add_parser("dashboard", help="Render standalone interactive HTML monitoring dashboard")
    p_dash.add_argument("--paper-dir", required=True, type=Path)
    p_dash.add_argument("--out", required=True, type=Path)

    args = ap.parse_args(argv)

    if args.cmd == "dashboard":
        from crypto_quant.monitoring import write_dashboard

        out = write_dashboard(args.paper_dir, args.out)
        print(f"[cq-paper] dashboard written -> {out.resolve()}")
        return

    if args.cmd == "status":
        st_path = args.paper_dir / "state.json"
        if not st_path.exists():
            print(f"[cq-paper] no ledger state found under {args.paper_dir}")
            return
        rep = args.paper_dir / "daily_report.md"
        if rep.exists():
            print(rep.read_text(encoding="utf-8"))
        st = json.loads(st_path.read_text(encoding="utf-8"))
        print(
            f"state: strategy={st['strategy_id']} v={st['version']} hash={st['feature_hash']} "
            f"eq={st['equity']:.4f} (${st['equity'] * st['initial_capital_usd']:,.2f}) "
            f"last_bar={st['last_bar_ts']} n_pos={len(st['positions'])}"
        )
        return

    cfg = load_strategy_cfg(args.strategy)

    if args.cmd == "train":
        dcfg = load_data_cfg(args.data_config)
        daily, _ = build_daily_research_table(
            dcfg.raw_dir,
            horizons=(cfg.ml_sleeve.horizon_h,),
            delay_h=cfg.ml_sleeve.delay_h,
            rebalance_hour=cfg.universe.rebalance_hour_utc,
            pure_crypto=cfg.universe.pure_crypto,
            market_symbol=cfg.universe.market_symbol,
            use_premium=False,
            use_metrics=cfg.universe.use_metrics,
        )
        u = add_cs_targets_for_universe(
            daily, list(cfg.features), universe_n=cfg.universe.top_n, horizons=(cfg.ml_sleeve.horizon_h,)
        )
        as_of = datetime.fromisoformat(args.as_of).replace(tzinfo=UTC) if args.as_of else u["ts"].max()
        assert isinstance(as_of, datetime)
        bundle = fit_v1_bundle(u, cfg, as_of_ts=as_of)
        bundle.save(args.model_dir)
        print(
            f"[cq-paper] saved frozen bundle {cfg.strategy_id} (hash={cfg.feature_hash}) "
            f"trained_at={bundle.trained_at} lambda={bundle.ridge_lambda} -> {args.model_dir.resolve()}"
        )
        return

    if args.cmd == "replay":
        dcfg = load_data_cfg(args.data_config)
        summary = run_lake_replay(
            dcfg.raw_dir,
            cfg,
            args.paper_dir,
            args.model_dir,
            start_date=args.start,
            end_date=args.end,
        )
        print("\n=== Paper Replay & Backtest Reconciliation ===")
        print(json.dumps(summary, indent=2))
        rep = args.paper_dir / "daily_report.md"
        if rep.exists():
            print("\n" + rep.read_text(encoding="utf-8"))
        return

    if args.cmd == "step":
        risk, report = run_live_step(
            cfg,
            args.model_dir,
            args.paper_dir,
            base_url=args.base_url,
            proxy=args.proxy,
            webhook_url=args.webhook,
            dry_run=args.dry_run,
        )
        print(report)
        if not risk.ok:
            raise SystemExit(2)
        return

    if args.cmd == "step-vision":
        res = run_vision_step(
            cfg,
            args.model_dir,
            args.paper_dir,
            candidates_path=args.candidates,
            start_date=args.start_date,
            webhook_url=args.webhook,
            workers=args.workers,
            dry_run=args.dry_run,
        )
        if not res["updated"]:
            print(
                f"[cq-paper] step-vision already up to date: last_bar={res['last_bar_ts']} "
                f"equity=${res['equity_usd']:,.2f}"
            )
            return
        print(res["report"])
        print(
            f"[cq-paper] step-vision settled {res['bars_settled']}h ({res['days_rebalanced']} rebalances) "
            f"-> last_bar={res['last_bar_ts']} eq=${res['equity_usd']:,.2f}"
        )


if __name__ == "__main__":
    main()
