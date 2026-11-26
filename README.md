# crypto-quant-core

[![CI](https://github.com/PAUL01zjb/crypto-quant-core/actions/workflows/ci.yml/badge.svg)](https://github.com/PAUL01zjb/crypto-quant-core/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Open-Core Crypto Quantitative Research, Backtesting, Auditing & Paper-Trading Framework**
面向中低频加密永续合约的**半开源量化研究、防泄漏回测、对抗式审计与纸面交易核心框架**。

---

## Architecture / 系统架构

```mermaid
flowchart LR
    A["Market Data Lake<br/>Binance Vision / Macro / Metrics"] --> B["Causal Feature Pipeline<br/>Pluggable Demo & Custom Factors"]
    B --> C["Purged Walk-Forward ML<br/>LightGBM + Ridge Ensemble"]
    C --> D["Portfolio & Risk Gate<br/>Inv-Vol · Vol-Targeting · Circuit Breakers"]
    D --> E["Vectorized Backtest Engine<br/>Hourly MTM · Funding · Delistings"]
    D --> F["Paper Trading Ledger<br/>Idempotent T+1 Vision & Live REST"]
    E --> G["Adversarial Audit Suite<br/>DSR · CSCV PBO · Bootstrap · Margin Stress"]
    F --> H["Monitoring & Alpha Health<br/>Interactive HTML · PSI · HHI · N_eff"]
```

## Engineering Highlights / 工程特性

- **Strict Anti-Leakage Discipline（严格防未来函数）**：
  - Expanding Purged Walk-Forward splits (`Train → Purge → Val → Purge → Test`) eliminating label overlap across horizons.
  - Strictly causal Vol Targeting computed from lagged unscaled returns without feedback oscillation.
- **Machine-Precision Reconciliation（研究与交易引擎精准对账）**：
  - Bar-by-bar [`PaperLedger`](src/crypto_quant/live/paper.py) matches vectorized [`run_backtest`](src/crypto_quant/backtest/engine.py) accounting (hourly quantity-drift mark-to-market, funding settlement, forced delisting exits, execution delay) to `< 1e-12` max absolute equity difference.
- **Zero-Proxy Incremental Data Ingestion（免代理增量数据湖）**：
  - Atomic Zstd Parquet ingestion from `data.binance.vision` (`klines_1h`, `funding`, `premium_1h`, `metrics_1h`) plus causal macro/stablecoin pipelines and non-crypto perpetual filtering.
- **Institutional Auditing & Read-Only Monitoring（机构级审计与健康监控）**：
  - Built-in Deflated Sharpe Ratio (DSR), CSCV Probability of Backtest Overfitting (PBO), moving-block bootstrap CIs, leave-top-days/symbols stress tests, and cross-margin liquidation stress testing (`src/crypto_quant/models/audit.py`).
  - Read-only Alpha health monitor tracking concentration (`HHI`, `N_eff`, Top-5 share), turnover drift, feature distribution shift (`PSI`), and realized cross-sectional RankIC (`src/crypto_quant/monitoring/health.py`).
- **Idempotent Paper Execution & Risk Gate（幂等纸面引擎与交易前风控）**：
  - Pre-trade risk gate enforcing single-name caps, gross leverage bounds, net exposure limits, stale-data halts, and 24h drawdown circuit breakers, plus TWAP/Post-Only child-order planning (`src/crypto_quant/live/execution.py`).

---

## Open-Core Boundary / 半开源边界说明

This public repository ships the **complete engineering infrastructure and a generic textbook demo strategy** (`configs/strategy_demo.yaml`). Proprietary production alpha factor formulas, live multi-sleeve configurations, historical research notebooks, private model weights, and live deployment accounts are maintained in a separate private repository.

| Module | Included in `crypto-quant-core` (Public) | Kept Private |
| :--- | :---: | :---: |
| Data Lake Ingestion, Parsers & Quality Audit | Yes | — |
| Vectorized Hourly Backtest & Cost/Funding Engine | Yes | — |
| Purged Walk-Forward Splits, LGBM + Ridge & Audit Library | Yes | Private research logs & experiment grids |
| Portfolio Construction, Vol Targeting & Risk Gate | Yes | — |
| Idempotent Paper Ledger, Feeds, Execution Planner & Dashboard | Yes | Private cloud sync & live credentials |
| Feature Pipeline & Strategy Config | Generic OHLCV/funding demo (`strategy_demo.yaml`) | Proprietary alpha factors, live weights & frozen models |

---

## Quickstart / 快速上手

```bash
# 1. Install with uv (Python 3.11+)
uv sync --extra dev

# 2. Run linter & unit test suite
uv run ruff check .
uv run pytest -q

# 3. Inspect CLI entrypoints
uv run cq-download --help
uv run cq-quality --help
uv run cq-paper --help
```

### Pluggable Strategy Config Example

See [`configs/strategy_demo.yaml`](configs/strategy_demo.yaml) for a minimal, runnable multi-sleeve strategy specification using generic OHLCV and funding features. Replace or extend `src/crypto_quant/features/pipeline.py` with your own causal factors to plug custom alpha signals directly into the walk-forward trainer, backtester, and paper ledger.

---

## Disclaimer / 免责声明

This software is provided for educational and quantitative engineering research purposes only and does not constitute financial or investment advice. Cryptocurrency perpetual futures carry significant risk of loss.
