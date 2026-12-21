# Turks-CaicosMFTB — ETF Intraday Trading System

A modular, production-oriented ETF intraday trading system built in five phases:
data pipeline → backtester + legacy baseline → math/ML strategies → paper trading
with full risk and monitoring → a gated path to LIVE. Heavy math, the order book,
OMS, risk checks and execution planning live in a C++17 core exposed to Python via
pybind11, so research, backtests and live trading share the same compiled code.

> **Status:** Phases 1–3 are complete and verified. The Phase 4 paper-trading stack
> (execution gateway, risk controls, monitoring) and the Phase 5 LIVE gate are
> implemented and covered by offline/mocked tests. **LIVE trading is locked by
> default** (`live.enabled: false`, `live.acknowledge_risk: false`) and the paper
> gate requires 30 qualifying live-data paper sessions that have not been run yet.
> Everything in this repository has so far been exercised on clearly labelled
> **synthetic** data — none of it demonstrates real alpha.

---

## Repository structure

```
Turks-CaicosMFTB/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/                      # layered YAML config (base + section files + mode)
│   ├── base.yaml                 # paths, session calendar, execution, logging
│   ├── universe.yaml             # ETF universe + liquidity filters
│   ├── costs.yaml                # commission / spread / slippage model
│   ├── risk.yaml                 # hard limits, loss limits, kill switch, stress, mode guard
│   ├── strategies.yaml           # per-strategy parameters (mean reversion, stat arb, ...)
│   ├── ml.yaml                   # walk-forward windows, LightGBM params, labels
│   ├── monitoring.yaml           # alert channels, batching, summaries, stagnation
│   ├── events.yaml               # macro-event blackout calendar (seed — verify dates)
│   ├── fundamentals.yaml
│   ├── backtest.yaml             # BACKTEST mode overrides
│   ├── paper.yaml                # PAPER mode: paper gate thresholds, account type
│   └── live.yaml                 # LIVE mode: explicit flags + starter size limits
├── sql/migrations/
│   ├── 0001_core.sql             # warehouse schema (bars, features, orders, risk, ...)
│   └── 0002_indexes.sql
├── cpp/                          # C++17 core + pybind11 module + native tests
│   ├── CMakeLists.txt
│   ├── include/etf/              # types, indicators, stats, stochastic, order book,
│   │                             # risk, oms, execution
│   ├── src/                      # corresponding .cpp implementations
│   ├── bindings/pybind_module.cpp
│   └── tests/test_core.cpp
├── scripts/
│   └── build_cpp.py              # configure + build + copy extension + run native tests
├── src/etf_system/
│   ├── cli.py                    # CLI entry point (all command groups)
│   ├── config.py                 # YAML layering + env overrides + secrets
│   ├── core_bridge.py            # numpy-facing bridge to the compiled etf_core
│   ├── timeutils.py              # NYSE calendar, America/New_York + DST helpers
│   ├── events.py                 # EventCalendar / blackout windows
│   ├── data/                     # schema, DuckDB/PostgreSQL stores, ingestion,
│   │                             # synthetic generator, CSV / Alpaca / Databento adapters,
│   │                             # corporate actions, quality checks, universe filter
│   ├── features/                 # feature engineering (technical, vol, VWAP, order book, ...)
│   ├── costs/                    # shared cost model
│   ├── backtest/                 # engine, SimBroker, metrics, reports, persistence
│   ├── strategies/               # independent strategy modules:
│   │                             #   legacy, sanity (buy&hold / sma cross),
│   │                             #   mean_reversion, stat_arb, stochastic_control,
│   │                             #   ml_strategy, ensemble + registry + shared helpers
│   ├── ml/                       # causal ML features/labels, native LightGBM + numpy
│   │                             # fallbacks, purged/embargoed walk-forward pipeline
│   ├── execution/                # broker adapter interface, Alpaca adapter, IBKR stub,
│   │                             # LiveExecutionGateway (risk -> OMS -> broker),
│   │                             # live readiness report
│   ├── risk/                     # KillSwitch, LossGuard, StressMonitor, RiskController,
│   │                             # ModeGuard (BACKTEST / PAPER / LIVE)
│   ├── monitoring/               # channels (console/Telegram/Discord/email),
│   │                             # MonitoringSystem (alerts, batches, summaries, decay)
│   └── paper/                    # PaperTradingEngine + paper gate evaluation
├── dashboard/                    # read-only Streamlit monitoring dashboard (separate tests/README)
└── tests/                        # pytest suite (185 tests) — isolated, no network/credentials
```

Generated at runtime and intentionally **not committed** (see `.gitignore`):
`data/` (DuckDB warehouse, Parquet datasets, raw files, state), `reports/`,
`cpp/build/` and the compiled extension (`*.pyd` / `*.so`).

---

## Requirements and setup

* Python 3.10+ (developed and tested on 3.12)
* A C++17 compiler, CMake and Ninja (the Python `cmake`, `ninja` and `pybind11`
  packages are listed in `requirements.txt`, so no system install is required if
  wheels are available; a compiler such as MSVC build tools or MSYS2/MinGW g++ is still needed).

```powershell
git clone https://github.com/Mabisyo/Turks-CaicosMFTB.git
cd Turks-CaicosMFTB
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Build the C++17 core, copy the extension into src/etf_system and run native tests
python scripts/build_cpp.py
# If a Windows Application Control policy blocks freshly built executables,
# build + copy the extension without launching the native test binary instead:
# python scripts/build_cpp.py --no-tests

# Make the package importable in this shell (from the project root)
$env:PYTHONPATH = "src"
```

Bash/macOS/Linux equivalents: `export PYTHONPATH=src`, and run
`python scripts/build_cpp.py` with your compiler on `PATH`.

The compiled extension is not stored in git; `core_bridge.py` raises a clear
error telling you to run `scripts/build_cpp.py` if it is missing.

---

## Quick start (synthetic data, offline)

All commands below run from the repository root with `PYTHONPATH=src`. They
use synthetic data (`source='synthetic'`), need no credentials or network, and
write to `data/` and `reports/`.

```powershell
# 1. Generate and ingest synthetic 1-minute bars (default 120 sessions, 8 ETFs)
python -m etf_system.cli data ingest-synthetic
python -m etf_system.cli data status

# 2. Compute features (persisted to the warehouse + Parquet)
python -m etf_system.cli features build

# 3. Backtests (use --etfs or --symbols for your own list of 1-10 ETFs)
python -m etf_system.cli backtest run --strategy legacy --etfs SPY,QQQ
python -m etf_system.cli backtest run --strategy mean_reversion --etfs SPY,IWM
python -m etf_system.cli backtest run --strategy stat_arb --etfs SPY,IVV
python -m etf_system.cli backtest list

# 4. Walk-forward ML (purged/embargoed; models saved under data/state/ml)
python -m etf_system.cli ml train --symbols SPY,QQQ --no-persist
python -m etf_system.cli ml list

# 5. Risk controls / kill switch
python -m etf_system.cli --mode paper risk status
python -m etf_system.cli --mode paper risk killswitch trip --reason "manual drill"
python -m etf_system.cli --mode paper risk killswitch reset --by operator --equity 100000

# 6. Paper trading session(s) and the LIVE gate report
python -m etf_system.cli paper run --strategy legacy --etfs SPY,QQQ --start 2025-01-06 --end 2025-01-09
# Intraday PAPER session runner: polls the configured live vendor through the regular day
python -m etf_system.cli paper intraday --strategy legacy --etfs SPY,QQQ
# Offline replay of stored warehouse bars for one session (no live vendor polling)
python -m etf_system.cli paper intraday --strategy legacy --etfs SPY,QQQ --date 2025-01-08 --once --no-fetch
python -m etf_system.cli paper gate      # exits 1 while blocked; writes reports/paper_gate.json

# 7. LIVE readiness (exits 1 while blocked; never connects unless ready)
python -m etf_system.cli live readiness  # writes reports/live_readiness.json
python -m etf_system.cli live run        # refuses before any broker connection while blocked
```

### CLI groups

| Group | Commands |
|---|---|
| `data` | `ingest-synthetic`, `ingest-csv`, `ingest-alpaca`, `ingest-databento`, `status` |
| `features` | `build` |
| `backtest` | `run --strategy ... --etfs ...` (`--symbols` is an alias), `list` |
| `ml` | `train`, `list` |
| `risk` | `status`, `killswitch status\|trip\|reset` |
| `paper` | `run` (stored multi-session replay), `intraday` (poll live vendor through the trading day), `gate` (always loads the PAPER config) |
| `live` | `readiness`, `run` (always loads the LIVE config) |

Global flag: `--mode {backtest,paper,live}` (default `backtest`; used by `risk`
and data/backtest/feature commands).

### User-supplied ETF universe (up to 10 symbols)

Backtesting (`backtest run`), paper trading (`paper run`, `paper intraday`),
ML (`ml train`), feature builds and ingestion accept a user ETF list via:

1. CLI: `--etfs SPY,QQQ,IWM` (alias `--symbols`; comma/space separated)
2. Environment: `ETF_ETFS=SPY,QQQ,IWM` or `ETF_SYMBOLS=...`, or layered
   `ETF_UNIVERSE__CUSTOM__SYMBOLS='[SPY, QQQ, IWM]'`
3. Config: `universe.custom.symbols` in `configs/universe.yaml` (or a mode
   override)

Precedence is **CLI > env > config**; when none is supplied the existing default
universe (`universe.defaults` / `paper.symbols` / strategy universe) is used.
Lists are uppercased and validated: 1-10 unique tickers, ticker format, and
known leveraged/inverse/ETN instruments (e.g. TQQQ, SQQQ, SPXL) are rejected.
Unknown/unlisted tickers are allowed but flagged with a warning in the universe
metadata. Summaries and paper reports include a `universe` block
(`source=custom|default|synthetic_fallback`, `requested`, `symbols`,
`fallback`, `fallback_reason`, `warnings`).

**Explicit synthetic fallback (troubleshooting only).** If a user list fails
validation, or its symbols have no warehouse data in the requested range, the
run logs a warning and switches to `universe.custom.fallback_symbols` (default
the 8 synthetic ETFs) with deterministic synthetic data. The fallback is
recorded in JSON output, `paper_days.report_json`, monitoring `logs`, and the
paper gate; synthetic bars keep `source='synthetic'` and **never count toward
the 30-day LIVE gate**. Missing fallback symbols are auto-ingested only when
`universe.custom.auto_ingest_synthetic: true` (default). Set
`universe.custom.fallback_to_synthetic: false` or pass `--no-fallback` to fail
closed instead.

`paper intraday` waits for the regular session open, polls the configured live
vendor (`paper.data_source`/`paper.feed`, e.g. Alpaca) for the ETF list with
warm-up lookback, ingests bars/quotes, evaluates PAPER snapshots during the day
without persisting per-poll rows, and performs one persistent final run (plus
session data-quality evaluation and gate report) after the close. `--once`
evaluates immediately; `--no-fetch` replays stored warehouse bars; polling and
session quality settings live under `paper.intraday`.

### Tests

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests -q -W ignore     # 196 passed (~1 min)
```

`python scripts/build_cpp.py` also builds and runs the native C++ test binary
(`etf_core_tests`); `--no-tests` skips executing it (useful when a machine's
Application Control policy blocks locally built executables). Tests are fully
isolated: each uses a temporary directory, synthetic data and mock
HTTP/SMTP/broker objects; no network or credentials.

---

## Monitoring dashboard (read-only)

`dashboard/` contains a separate **read-only** Streamlit + Plotly + SQLAlchemy
monitoring dashboard (Overview, Today, Strategies, Trades, Risk,
Alerts & Health, Live vs Backtest). It reads the dashboard tables/views described
in [`dashboard/README.md`](dashboard/README.md); it never places orders or
modifies trading data. The optional kill-switch request form is disabled by
default and, when enabled, only inserts one `PENDING` row into
`kill_switch_requests` for a risk process to consume.

```powershell
cd dashboard
python -m pip install -r requirements.txt
python -m etf_dashboard.seed --reset
python -m streamlit run streamlit_app.py
```

The dashboard uses its own demo schema and a deterministic mock-data seeder; an
ETL from the trading warehouse into those tables/views is not implemented yet
(see the mapping assumptions in `dashboard/README.md`). Dashboard tests:
`cd dashboard && python -m pytest tests -q -W ignore`.

---

## Configuration and secrets

`load_config(mode)` deep-merges `base`, `universe`, `costs`, `risk`, `strategies`,
`ml`, `monitoring`, then the mode file (`backtest` / `paper` / `live`).

* Override any config value with an environment variable named
  `ETF_<SECTION>__<KEY>` (case-insensitive, `yaml` parsed), e.g.
  `ETF_RISK__LOSS_LIMITS__DAILY_LOSS_LIMIT=1500`.
* Override a configured path with `ETF_<PATHNAME>_DIR`, e.g. `ETF_DATA_DIR`,
  `ETF_REPORTS_DIR`, `ETF_WAREHOUSE_DIR`.
* **Secrets are read from the environment only** (never stored in YAML):

| Integration | Environment variables |
|---|---|
| Alpaca market data | `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` |
| Alpaca broker (paper/live) | same Alpaca keys; PAPER mode uses the paper endpoint, LIVE uses the live endpoint and refuses account-type mismatches |
| Databento data | `DATABENTO_API_KEY` (requires optional `databento` package) |
| Telegram alerts | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` |
| Discord alerts | `DISCORD_WEBHOOK_URL` |
| Email alerts | `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `ALERT_EMAIL_FROM`, `ALERT_EMAIL_TO` |
| PostgreSQL warehouse | `ETF_WAREHOUSE_DSN` (otherwise DuckDB at `paths.warehouse`; needs optional `psycopg`) |
| External kill switch | `ETF_KILL_SWITCH_FILE` (or `risk.kill_switch.external_file`) |

Unconfigured alert channels report `sent=False, error='not configured'` and are
recorded in SQL rather than failing silently.

---

## What each phase delivers

### Phase 1 — Data pipeline
* Versioned SQL migrations (`0001_core`, `0002_indexes`) applied automatically on
  warehouse open; DuckDB default, PostgreSQL selectable by DSN.
* Ingestion adapters behind one interface: synthetic generator (default, clearly
  tagged), CSV, Alpaca (bars + quotes, raw and adjusted feeds), Databento.
* Split/dividend-adjusted bars for research vs unadjusted bars + corporate-action
  handling for execution; ex-dividend modelling; cost model.
* NYSE calendar and session handling with `America/New_York` timestamps and DST,
  early closes, auction windows, no-entry opening/closing ranges.
* Data-quality checks (gaps, bad ticks, zero volume, stale quotes, wide spreads,
  DQ table) and liquidity/eligibility universe filtering.
* Provenance is tracked per bar (`source`), which the paper gate relies on.

### Phase 2 — Backtester + legacy baseline
* Event-driven `BacktestEngine` over 1-minute bars with `SimBroker` (latency,
  next-quote/bar fills, partial fills, order slicing, commission/slippage, flatten
  before the close by default, no overnight unless explicitly enabled).
* Metrics: total/annualised return, Sharpe, Sortino, max drawdown, win rate,
  profit factor, turnover and more; SQL + Parquet persistence; Markdown/CSV reports
  under `reports/BT-.../`.
* Legacy vote baseline (`legacy`): BUY/SELL/HOLD from the described indicator
  voting rules. Sanity strategies (`buy_and_hold`, `sma_cross`) and a strategy
  registry with independent, testable modules.

### Phase 3 — Math/ML strategies (walk-forward OOS only)
* `mean_reversion`: VWAP / Bollinger z-score entries with volatility, spread and
  regime filters.
* `stat_arb`: cointegration/Kalman-filter pairs stat arb (lagged signal, z-score
  thresholds). *The NAV premium/discount leg is not implemented because no NAV
  data source exists in this project — see Limitations.*
* `stochastic_control`: OU calibration with optimal entry/exit thresholds and
  inventory-aware sizing (Avellaneda–Stoikov / HJB helpers in the C++ core).
* `ml` (`MLStrategy`): causal feature matrix, cost-aware forward-return labels,
  purged + embargoed walk-forward splits, LightGBM (native booster API, so
  scikit-learn is not required) with numpy logistic/ridge fallbacks and an
  optional small numpy MLP sequence model, feature importance + permutation
  importance, model artifacts and `ml_models` persistence.
* `ensemble`: combines strategy scores weighted by recent out-of-sample
  performance. All strategies emit targets only and go through the same risk and
  execution path.

### Phase 4 — Paper trading stack
* `risk/`: latched `KillSwitch` (manual, risk, stale data, disconnect, latency,
  repeated rejects, external file, SQL-persisted state), `LossGuard` (daily,
  weekly, max-drawdown → flatten & halt until manual re-enable), `StressMonitor`
  (volatility spike, gap, spread widening, circuit breaker, macro-event blackout),
  `RiskController` and `ModeGuard`.
* C++ `RiskEngine` / `OrderManager` / `ExecutionEngine` are synced from Python so
  pretrade checks, position limits, buying-power/settled-cash checks, no-short
  handling and risk-reducing flatten orders run in compiled code; `SimBroker`
  and `LiveExecutionGateway` call the same core.
* `execution/`: `BrokerAdapter` interface, Alpaca adapter (account, positions,
  quotes, orders, cancel, with injectable HTTP session for tests), clearly failing
  IBKR stub (needs proprietary `ibapi`), `LiveExecutionGateway` (mode check →
  readiness → risk → OMS → broker; rejects stale/wide quotes, blackout windows,
  duplicates; emergency flatten), `live_readiness`.
* `monitoring/`: console/Telegram/Discord/email channels, alert dedupe and rate
  limits, batched trade notifications, hourly + EOD summaries written to
  `reports/summaries/`, stagnation alerts (stale data, no signals, no trades),
  performance/drawdown decay versus backtest expectation, heartbeats, all logged
  to SQL so reports can be regenerated.
* `paper/`: `PaperTradingEngine` runs sessions through the backtest mechanics in
  PAPER mode with the risk controller, monitoring, per-session `paper_days` rows
  (provenance, completeness, DQ, risk breaches, kill-switch events, drawdown),
  and evaluates/writes the gate report. `IntradayPaperRunner` (`paper intraday`)
  polls the configured live vendor throughout the regular trading day for the
  supplied ETF list and persists the final session at the close; synthetic
  fallback remains explicit, logged, and excluded from the gate.

### Phase 5 — LIVE readiness gate (starter size only)
* `evaluate_paper_gate` requires **≥ 30 qualifying trading days** of paper
  sessions where: bars came from the configured live vendor (`alpaca` /
  `databento` — synthetic rows are recorded but never count), sessions are
  complete (≥ 95%), no data-quality failures, no risk breaches, no kill-switch
  events, a 5% max-drawdown ceiling, all required heartbeats/components present,
  `paper.count_toward_gate: true`, and no unresolved kill switch.
* `liveReadiness` / `ModeGuard` require a passing `reports/paper_gate.json`, an
  explicit `live.enabled: true` and `live.acknowledge_risk: true`, and enforce
  starter-size limits (default: SPY and QQQ only, 1 share per order, 5 shares per
  symbol, $5,000 notional and gross exposure caps).
* `live run` re-checks readiness before creating a warehouse connection or broker
  gateway; while blocked it exits non-zero and contacts no broker.
* Real elapsed paper trading (≥ 30 trading days), real credentials and a real
  live account are **not** available in this repository/workspace, so LIVE has
  not been and must not be enabled without them.

---

## Assumptions, caveats and limitations

* **Synthetic data only.** The demo warehouse was generated by
  `ingest_synthetic`; it intentionally contains mean-reverting and cointegrated
  structure. Any backtest numbers on it (e.g. positive stat-arb PnL) are
  synthetic artefacts and are not evidence of real performance. Every synthetic
  bar is tagged `source='synthetic'` and never counts toward the paper gate.
* **Legacy baseline parity.** No original legacy script existed in the
  workspace, so `legacy` was reproduced from the described BUY/SELL/HOLD voting
  rules and configured thresholds. Exact parity requires the original script.
* **NAV premium/discount.** No ETF NAV feed/credentials exist here, so the
  premium/discount intraday stat-arb leg is documented as unavailable; the pairs
  (cointegration) leg is implemented and tested.
* **No broker/vendor credentials.** Alpaca data/broker adapters and alert
  channels are tested against local mock servers/objects. Nothing has been sent
  to a real Alpaca, Telegram, Discord or SMTP endpoint. PostgreSQL migrations and
  upserts have not been run against a live server.
* **IBKR** is an explicit stub and raises `BrokerNotConfigured` until the
  proprietary `ibapi` package and a gateway are supplied.
* **Event calendar.** `configs/events.yaml` is a 2025 seed for development.
  Verify/update dates against official BLS/BEA/Fed calendars (or point at a
  maintained feed) before any LIVE run.
* **Machine-specific scikit-learn issue.** On the development machine an
  Application Control policy blocks one of scikit-learn's compiled extensions,
  which breaks `lightgbm.sklearn`. The ML code therefore trains LightGBM through
  its native `lightgbm.train` API and computes ROC AUC itself; scikit-learn is
  not imported anywhere in the codebase.
* **Rebuild after clone.** The compiled `etf_core` extension and generated data
  are not versioned. Run `python scripts/build_cpp.py` after cloning and before
  importing `etf_system`.

## Before any real LIVE run — checklist

1. Provide real vendor/broker credentials via environment variables and verify
   the Alpaca (or other) adapter against the paper endpoint.
2. Ingest real, licensed market data and confirm `source` labels and data quality.
3. Run the paper engine daily for **at least 30 trading sessions** with
   `paper.data_source` pointing at the live vendor; review `paper_days`,
   heartbeats, alerts and summaries.
4. Pass `python -m etf_system.cli paper gate` (review `reports/paper_gate.json`).
5. Update `configs/events.yaml`, review `configs/risk.yaml` limits, and only then
   set `live.enabled: true` and `live.acknowledge_risk: true` in `configs/live.yaml`.
6. Confirm `python -m etf_system.cli live readiness` exits 0 and `live run` starts
   with the smallest starter size (SPY/QQQ, 1 share per order).
