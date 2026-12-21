# ETF Trading Monitor — read-only dashboard

A clean, mobile-friendly **Streamlit** dashboard for monitoring the ETF intraday
trading system in this repository. It uses **Plotly** for charts and
**SQLAlchemy** for data access, and it is strictly **read-only**: it cannot
place orders or modify trading data. The only optional write is a separate,
disabled-by-default *kill-switch request* row (see [Kill switch](#kill-switch)).

Pages (multi-page navigation in the sidebar):

| Page | What it shows |
| --- | --- |
| **Overview** | Today / week / month / all-time net PnL, win rate, drawdown, open exposure, equity curve, today's intraday PnL, mode + system-status badges |
| **Today** | Latest session intraday PnL, ETF price chart with BUY/SELL fill markers, open positions, live trade feed |
| **Strategies** | Per-strategy PnL, win rate, Sharpe, max drawdown, average trade, trades, capital weights over time |
| **Trades** | Filterable / sortable fills table, CSV export, PnL-per-trade and holding-time histograms, weekday × hour heatmap |
| **Risk** | Loss / drawdown / position / exposure utilization vs limits, drawdown history, risk-event timeline, kill-switch status and optional request form |
| **Alerts & Health** | Component status, feed/broker latency, heartbeat age, stagnation check, searchable alerts and logs |
| **Live vs Backtest** | Range-rebased cumulative returns, slippage and fill rate vs backtest expectation, performance-decay flags per strategy |

Shared UX: dark theme by default with a light toggle, green gains / red losses,
global sidebar date-range + ticker + strategy filters, auto-refresh every
10–30 s during US market hours (configurable, paused when the market is closed),
manual **Refresh now**, "last updated" timestamps, hover tooltips, plain-English
chart captions, and inline empty/error states when data or the database is
missing.

---

## Quick start

```bash
cd dashboard
python -m pip install -r requirements.txt

# 1) Create realistic demo data in dashboard/data/dashboard.sqlite
python -m etf_dashboard.seed --reset

# 2) Configure login (see "Authentication"). Nothing is stored in code.
copy .env.example .env          # Windows  (cp .env.example .env on Unix)
#   either set DASHBOARD_PASSWORD=... / DASHBOARD_ACCESS_TOKEN=... in .env
#   or, for local-only testing on localhost, set DASHBOARD_AUTH_ENABLED=false

# 3) Run (binds to localhost:8501 by default).
#    Use `python -m streamlit` if the `streamlit` shim is not on your PATH.
python -m streamlit run streamlit_app.py
```

Open <http://localhost:8501>.

### Troubleshooting startup

* **`streamlit` is not recognized** — use `python -m streamlit run streamlit_app.py`.
  The Microsoft Store Python install does not add its Scripts directory to
  `PATH`; the module form always works.
* **“No credentials are configured”** — authentication is enabled by default and
  fails closed. For localhost-only testing, put `DASHBOARD_AUTH_ENABLED=false`
  in `dashboard/.env` and restart. Otherwise set `DASHBOARD_PASSWORD` or
  `DASHBOARD_ACCESS_TOKEN` in `.env`.
* **Port 8501 is already in use** — run
  `python -m streamlit run streamlit_app.py --server.port 8502`.
* **“Schema is not initialised” or empty pages** — run
  `python -m etf_dashboard.seed --reset` from `dashboard/`.
* **Windows Smart App Control blocks compiled test binaries / scikit-learn** —
  this does not affect the dashboard (pure Python). See the repository root
  README / use `python scripts/build_cpp.py --no-tests`.

> The dashboard only reads the database. `seed --reset` is a **separate CLI**
> that drops/recreates the dashboard schema and fills it with demo data.

---

## Project structure

```
dashboard/
├── streamlit_app.py              # entrypoint: st.navigation multi-page app + login gate
├── config.yaml                   # non-secret defaults (theme, refresh, limits/deploy flags)
├── .env.example                  # template for secrets & env overrides (copy to .env)
├── requirements.txt              # Streamlit, Plotly, SQLAlchemy, pandas, ...
├── .streamlit/config.toml        # localhost bind, dark base theme, no usage stats
├── pages/                        # one thin script per page (Overview, Today, ...)
│   ├── overview.py  today.py  strategies.py  trades.py
│   └── risk.py  health.py  live_vs_backtest.py
├── etf_dashboard/
│   ├── config.py                 # YAML + .env parsing, env expansion, URL masking
│   ├── schema.py                 # SQLAlchemy Core schema + pre-aggregated views
│   ├── db.py                     # read-only Database facade (SQLite/PostgreSQL/DuckDB)
│   ├── cache.py                  # small TTL cache for the query layer
│   ├── queries.py                # all read-only SQL queries + Filters
│   ├── seed.py                   # realistic mock-data seeder (CLI)
│   ├── theme.py                  # dark/light palettes, CSS, Plotly styling, formatting
│   ├── components.py             # sidebar filters, badges, KPI cards, charts, states
│   ├── auth.py                   # PBKDF2 password/token login (CLI: hash a password)
│   ├── killswitch.py             # read status + optional request-only INSERT
│   └── views/                    # page render logic (overview, today, strategies, ...)
└── tests/                        # 23 tests: schema, queries, read-only, auth, kill switch, AppTest UI
```

Generated data/secrets such as `dashboard/data/`, `dashboard/.env` and
`dashboard/.streamlit/secrets.toml` are git-ignored.

---

## Database configuration

The default is a local SQLite file `dashboard/data/dashboard.sqlite` (relative
paths are resolved against `dashboard/`). Set `DASHBOARD_DATABASE_URL` in
`dashboard/.env` or the environment to point at another database:

| Backend | URL example | Driver |
| --- | --- | --- |
| SQLite (default) | `sqlite:///data/dashboard.sqlite` | stdlib |
| PostgreSQL (recommended) | `postgresql+psycopg://dashboard_ro:***@host:5432/etf_dashboard` | `psycopg[binary]` |
| DuckDB (optional) | `duckdb:///data/warehouse.duckdb` | `duckdb-engine` |

PostgreSQL and DuckDB drivers are optional and not installed by default. The
seeded demo and the test-suite run against SQLite; DuckDB via SQLAlchemy is
supported by the code path but **not exercised locally** (the optional
`duckdb-engine` driver was not installed). The schema avoids dialect-specific
SQL (standard `SELECT`/`WITH`, `ROW_NUMBER()` views) so it works on all three.

For production, create a **read-only PostgreSQL role**, e.g.:

```sql
CREATE ROLE dashboard_ro LOGIN PASSWORD '...';
GRANT CONNECT ON DATABASE etf_dashboard TO dashboard_ro;
GRANT USAGE ON SCHEMA public TO dashboard_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO dashboard_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO dashboard_ro;
```

The dashboard additionally forces every connection into read-only mode
(SQLite `PRAGMA query_only = ON`, PostgreSQL `SET SESSION CHARACTERISTICS AS
TRANSACTION READ ONLY`, DuckDB `default_transaction_read_only`) and its
`Database.read_df` rejects anything that is not a single `SELECT` / `WITH`
statement.

---

## Assumed schema (and mapping to the trading warehouse)

The dashboard expects the tables below, created by `etf_dashboard.schema`
(SQLAlchemy Core; works on SQLite/PostgreSQL/DuckDB) and populated by the
seeder. **Assumptions are flagged explicitly** where the trading system's
warehouse schema differs.

| Dashboard table / view | Purpose / columns | Source & assumptions |
| --- | --- | --- |
| `fills` | `fill_id, order_id, ts_utc, session_date, symbol, strategy, side, qty, price, commission, fees, slippage_bps, pnl, holding_seconds, mode` | Same name as warehouse `fills`. **Assumptions:** `pnl` is net realised PnL after costs on closing fills (NULL on opens); `session_date`, `slippage_bps`, `holding_seconds` exist; `mode` is upper-case. Map existing rows through SQL views if column names differ. |
| `orders` | `order_id, ts_utc, session_date, strategy, symbol, side, order_type, qty, status, filled_qty, avg_fill_price, mode, reject_reason` | Same name as warehouse `orders`. Used for fill-rate math (`filled_qty / qty`). |
| `positions` + `v_latest_positions` view | snapshots with `snapshot_id` PK, `as_of_ts, session_date, mode, strategy, symbol, qty, avg_price, market_price, market_value, unrealized_pnl, realized_pnl, exposure`; unique `(as_of_ts, mode, strategy, symbol)` | Warehouse `positions` is a position table; the dashboard expects **snapshots** and reads the latest row per `(mode, strategy, symbol)` via `v_latest_positions`. |
| `prices_intraday` | `session_date, symbol, ts_utc, price, volume` | Dashboard convenience copy of intraday bars (`bars` has `interval` + OHLCV); seeder stores 5-minute closes for the last 5 sessions. |
| `pnl_daily` | daily `net_pnl, gross_pnl, costs, equity, drawdown, trades_count, winning_trades, losing_trades, win_rate, gross_exposure, net_exposure` per `(session_date, mode, strategy)`; `strategy='ALL'` = portfolio | **Assumption:** pre-aggregated daily table. Warehouse only has tick-level `pnl`; an ETL/view must produce this (the seeder derives it from fills). `strategy='ALL'` rows drive portfolio cards/equity; per-strategy rows drive strategy filters. |
| `pnl_intraday` | `ts_utc, session_date, mode, strategy, day_pnl_cum, equity, drawdown` | **Assumption:** intraday snapshots (seeded every 5 minutes for the last 10 sessions) with `strategy='ALL'` portfolio rows and per-strategy rows. |
| `strategy_performance` + `v_strategy_latest` | per `(session_date, mode, strategy)`: `daily_pnl, cumulative_pnl, win_rate, sharpe, max_drawdown, avg_trade, trade_count, capital_weight` | **Assumption:** pre-computed table (seed computes expanding metrics + daily allocation weights); `v_strategy_latest` picks the newest row per mode/strategy. |
| `risk_limits` | `limit_key, limit_value, unit, description, mode` | **Assumption:** new table seeded from `configs/risk.yaml` (`daily_loss_limit=3000`, `weekly_loss_limit=6000`, `max_drawdown_limit=10000`, `max_notional_per_symbol=200000`, `max_gross_exposure=500000`, `max_net_exposure=250000`). Warehouse has no limits table. |
| `risk_events` | `event_id, ts_utc, session_date, mode, severity, rule, symbol, message, action, details_json` | Warehouse `risk_events` has these columns (severity/rule/message/action/details_json/session_date/mode). |
| `kill_switch_events` | `event_id, ts_utc, session_date, mode, source, reason, active, resolved_ts, resolved_by` | Warehouse table has the same core fields (`details_json` instead of `session_date`); add/map `session_date` in a view. Status = any `active` row; otherwise inactive. |
| `kill_switch_requests` | `request_id, ts_utc, session_date, requested_by, reason, status, source` | **NEW dashboard table & assumption:** there is **no consumer in the trading system yet**. A separate risk process must poll `PENDING` rows and act; the dashboard never executes anything. |
| `alerts` | `alert_id, ts_utc, session_date, channel, severity, category, message, sent, error, mode` | Warehouse `alerts` fields + `session_date` (add via view). |
| `logs` | `log_id, ts_utc, session_date, level, component, message, mode` | Warehouse `logs` fields (dashboard expects `component`/`level` naming; map in a view if different). |
| `system_health` + `v_latest_health` | `component, ts_utc, session_date, status, latency_ms, message, details_json, mode` | **NEW table & assumption:** a health heartbeat table (seeded components: `data_feed, broker, risk_engine, execution_gateway, strategy_engine, heartbeat`). Related existing tables `heartbeats(component, ts_utc, status, details_json)` and `system_state` are key/value shaped and not identical. |
| `backtest_results` | `run_id, strategy, session_date, cumulative_return, daily_return, slippage_bps, fill_rate` (`strategy='ALL'` = portfolio) | **NEW pre-aggregated table & assumption:** derived from backtest outputs; warehouse `backtest_runs` holds run metadata only. |
| `system_mode` | single active row `mode` (`BACKTEST`/`PAPER`/`LIVE`), `updated_ts, updated_by` | Warehouse `system_state` is key/value; **mode casing differs**: trading warehouse uses lower-case `backtest/paper/live`, dashboard uses upper-case. |
| `instruments` | `symbol, name, asset_class, sector` | Warehouse `instruments` has these + more columns. |
| `v_daily_portfolio_pnl`, `v_daily_fill_rate`, `v_latest_positions`, `v_latest_health`, `v_strategy_latest` | Pre-aggregated SQL views for fast reads | Created by `schema.create_schema`; drop/recreated on seed `--reset`. |

**Other assumptions**

* All timestamps are stored in UTC; `session_date` is the America/New_York
  trading date and is used for every date-range filter. Display times are
  converted to New York time (`app.timezone`).
* Symbol (ticker) filters apply to fills, orders, positions, prices and risk
  events. The PnL tables are aggregated by strategy only (no symbol dimension),
  so portfolio/strategy charts are not ticker-filtered. This is noted in the
  charts where relevant.
* **There is no automatic ETL from the trading system's DuckDB/PostgreSQL
  warehouse to these dashboard tables yet.** The seeder creates a complete,
  internally coherent demo dataset (fills sum to daily PnL, intraday curves end
  at daily PnL, positions mark to the latest intraday price, backtests share
  session dates). Connecting to real data means creating these tables/views and
  populating them from the trading system (or pointing at views with the same
  names).
* Mode label: the dashboard reads the latest `system_mode` row; if missing it
  defaults to `PAPER`.

---

## Demo data

```bash
cd dashboard
python -m etf_dashboard.seed --reset                 # 90 business days, PAPER, seed 51
python -m etf_dashboard.seed --reset --mode LIVE --db postgresql+psycopg://...
```

The seeder is deterministic for a given `--seed` and generates:

* 8 ETFs, 5 strategies (`stat_arb`, `mean_reversion`, `stochastic_control`,
  `ml_ensemble`, `legacy`), ~90 business days ending at the latest weekday
  (~12k fills, ~12.5k orders), 6 open positions on the latest session;
* realistic trade PnLs with commissions/fees, a stress day (~80% of the daily
  loss limit), risk events, kill-switch history (inactive), alerts (including
  an unconfigured Telegram channel), logs, and system-health samples with a
  **WARN** broker-latency component so the header shows an amber status;
* 5-minute intraday prices for the last 5 sessions and intraday PnL for the
  last 10 sessions;
* backtest results where `ml_ensemble`'s recent live edge has deliberately
  decayed, so the Live vs Backtest page demonstrates **DECAY** flags; the other
  strategies typically show **OK** or **WATCH** depending on the date range;
* a fresh `heartbeat` health record dated "now" so the header is healthy even
  when the market is closed. The "Today"/latest session is the latest weekday
  present in the data (not necessarily the calendar date).

All demo values are synthetic and are **not** evidence of real performance.

---

## Configuration & environment variables

Non-secret defaults live in `dashboard/config.yaml`. Secrets are read only from
the environment or `dashboard/.env` (git-ignored) and are never in code.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DASHBOARD_DATABASE_URL` | `sqlite:///data/dashboard.sqlite` | Read-only database URL |
| `DASHBOARD_WRITER_DATABASE_URL` | empty (= database URL) | **Only** used for the optional kill-switch request INSERT; use a role with INSERT on `kill_switch_requests` only |
| `DASHBOARD_CACHE_TTL_SECONDS` | `10` | Query cache TTL (seconds) |
| `DASHBOARD_AUTH_ENABLED` | `true` | Login gate on/off (use `false` only for localhost development) |
| `DASHBOARD_PASSWORD` | unset | Plain password (compare in memory) |
| `DASHBOARD_PASSWORD_HASH` | unset | PBKDF2 hash: `python -m etf_dashboard.auth --hash` |
| `DASHBOARD_ACCESS_TOKEN` | unset | Long random token accepted in the login box |
| `DASHBOARD_REFRESH_SECONDS` | `15` | Auto-refresh interval, clamped to 10–30 |
| `DASHBOARD_KILL_SWITCH_ENABLED` | `false` | Enable the optional request-only kill-switch form |

`config.yaml` also controls theme default (`dark`), market hours / timezone for
auto-refresh + stagnation checks, `starting_capital` (100000) and the decay
thresholds (`decay_watch_pct: 0.01`, `decay_alert_pct: 0.025`).
`.env.example` documents the variables; copy it to `.env`.

---

## Read-only safety model

1. **Recommended:** connect with a database user that only has `SELECT`.
2. **Driver level:** every read connection is switched to read-only mode
   (`PRAGMA query_only`, `default_transaction_read_only`, PostgreSQL
   `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY`).
3. **Application level:** `db.Database.read_df()` accepts only one statement,
   starting with `SELECT` or `WITH`, with no semicolons and no write/DDL/admin
   keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `ATTACH`,
   `COPY`, `CALL`, `SET`, `BEGIN`, ...). Bind parameters are used everywhere.
4. **Kill switch requests** use a separate on-demand engine created only by
   `killswitch.submit_request` and only `INSERT` one row into
   `kill_switch_requests`. No code in `dashboard/` references broker adapters,
   order placement or position mutation.

Tests verify rejected writes, blocked raw writes on the read-only engine, and
that a kill-switch request changes no fills/orders/positions/kill-switch state.

---

## Authentication

Login is enabled by default and **fails closed** if no credential is configured.
Set one or more of `DASHBOARD_PASSWORD`, `DASHBOARD_PASSWORD_HASH` (generate with
`python -m etf_dashboard.auth --hash`) or `DASHBOARD_ACCESS_TOKEN` in
`dashboard/.env`/environment. The login box accepts the password or the access
token. Sessions expire after `auth.session_minutes` (default 480) and a **Log
out** button is in the sidebar. For local-only testing on localhost you may set
`DASHBOARD_AUTH_ENABLED=false`; never do that on a network-exposed instance.

---

## Kill switch

* Disabled by default (`kill_switch.enabled: false`), and the dashboard shows
  only the status/read-only explanation.
* When explicitly enabled (`DASHBOARD_KILL_SWITCH_ENABLED=true`), the **Risk**
  page shows a form requiring a reason and the exact typed confirmation phrase
  (`TRIP KILL SWITCH`, configurable via `kill_switch.confirm_phrase`). Submitting
  inserts one `PENDING` row into `kill_switch_requests` (source `dashboard`,
  requested_by, reason, timestamp) and nothing else. It does **not** cancel
  orders, flatten positions or halt trading by itself.
* **Integration assumption to implement:** the trading system's risk process
  must poll `kill_switch_requests` for `PENDING` rows, act (flatten/halt) and
  mark them `CONSUMED`/`REJECTED`. No such consumer exists in the repository
  yet; the request flow is provided as an audited stub for that integration.
* For least privilege, set `DASHBOARD_WRITER_DATABASE_URL` to a role that has
  `INSERT` only on `kill_switch_requests` (and `SELECT` if needed by your
  consumer), not the read-only role.

---

## Performance at scale

* All dashboard tables carry indexes for the common access paths (session date,
  symbol, strategy, mode, component+ts, order/alert/log timestamps).
* Charts read pre-aggregated tables/views (`pnl_daily`, `pnl_intraday`,
  `strategy_performance`, `v_daily_portfolio_pnl`, `v_daily_fill_rate`,
  `v_latest_*`) rather than scanning raw fills/bars.
* Query results are cached for a configurable TTL (`DASHBOARD_CACHE_TTL_SECONDS`,
  default 10 s; long-lived metadata 30–60 s); **Refresh now** clears the cache,
  and live pages refresh through `st.fragment(run_every=...)` only during market
  hours. Alerts/logs/events queries are limited to recent rows (300/300/200).
* For millions of rows, use PostgreSQL with an ETL/rollup job that maintains
  the pre-aggregated tables (or turn the heavy views into materialized views
  refreshed on a schedule). Keep the read-only role on a read replica if
  desired. `query_timeout_seconds` (default 15) is applied for SQLite busy
  timeout; set PostgreSQL `statement_timeout` on the read-only role for a hard
  server-side cap.

---

## Secure remote access

* Default bind is **localhost only** (`dashboard/.streamlit/config.toml`).
* Do **not** bind Streamlit directly to `0.0.0.0` on an untrusted network.
  For remote access, keep it on localhost/private network and put it behind a
  **VPN** or an **HTTPS reverse proxy** (e.g., nginx/Caddy) that terminates TLS,
  enforces authentication/rate limits and restricts source IPs. Streamlit's
  built-in login is a lightweight gate; the proxy/VPN is the primary network
  control. Example Caddy/nginx config should enable HTTPS, forward
  WebSocket upgrade headers (`/_stcore/stream`), and not expose the database.
* Keep `.env` permissions restricted; rotate `DASHBOARD_PASSWORD` /
  `DASHBOARD_ACCESS_TOKEN`; prefer `DASHBOARD_PASSWORD_HASH` or a proxy SSO
  where available. Never commit `.env` or `secrets.toml`.

---

## Tests

```bash
cd dashboard
python -m pytest tests -q -W ignore
```

23 tests cover: schema creation and seed counts, data coherence, determinism,
read-only SQL validation and raw-write blocking, kill-switch validation and
single-row request insert, auth hashing/verification/fail-closed/session expiry,
config env expansion/clamping/URL masking, market-hours logic, decay flags,
TTL cache, query filters, and Streamlit **AppTest** smoke tests for all seven
pages plus login (fail-closed, wrong password, successful password) and
missing-schema handling. The trading system's own tests are unchanged. The
dashboard tests use isolated temporary SQLite databases and need no network or
credentials.

---

## Known limitations / next steps

* No live/paper ETL from the trading warehouse yet (schema is documented and
  seeded with coherent mock data; real tables/views must be populated).
* The kill-switch request consumer in the trading risk process is not
  implemented here.
* DuckDB via `duckdb-engine` and PostgreSQL with `psycopg` were not run against
  live servers locally (no drivers/servers installed); generated SQL is standard
  and the read-only/expansion logic is tested on SQLite.
* Holiday calendar for "market open" is weekdays + configured hours only (no
  exchange holiday list); the stagnation check is paused when the market is
  considered closed.
* Ticker filters do not apply to PnL charts because the pre-aggregated PnL
  tables have no symbol dimension.
