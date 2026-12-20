-- 0001_core.sql : core schema for the ETF intraday trading system.
-- Portable SQL written for PostgreSQL; the same DDL is applied to DuckDB for
-- local research. All timestamps are UTC (TIMESTAMPTZ); exchange-local time is
-- derived in the application from the America/New_York timezone database.

CREATE TABLE IF NOT EXISTS schema_migrations (
  version TEXT PRIMARY KEY,
  applied_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS instruments (
  symbol TEXT PRIMARY KEY,
  name TEXT,
  asset_class TEXT DEFAULT 'ETF',
  sector TEXT,
  group_name TEXT,
  leveraged BOOLEAN DEFAULT FALSE,
  inverse BOOLEAN DEFAULT FALSE,
  etn BOOLEAN DEFAULT FALSE,
  expense_ratio DOUBLE PRECISION,
  inception DATE,
  active BOOLEAN DEFAULT TRUE,
  updated_at TIMESTAMPTZ
);

-- Intraday bars. Research uses is_adjusted = TRUE rows (split and dividend
-- adjusted); execution uses is_adjusted = FALSE rows plus corporate_actions.
CREATE TABLE IF NOT EXISTS bars (
  symbol TEXT NOT NULL,
  interval TEXT NOT NULL,
  ts_utc TIMESTAMPTZ NOT NULL,
  ts_et TIMESTAMPTZ NOT NULL,
  session_date DATE NOT NULL,
  open DOUBLE PRECISION NOT NULL,
  high DOUBLE PRECISION NOT NULL,
  low DOUBLE PRECISION NOT NULL,
  close DOUBLE PRECISION NOT NULL,
  volume DOUBLE PRECISION NOT NULL,
  vwap DOUBLE PRECISION,
  trades BIGINT,
  is_adjusted BOOLEAN NOT NULL,
  adj_factor DOUBLE PRECISION DEFAULT 1.0,
  source TEXT,
  ingested_at TIMESTAMPTZ,
  PRIMARY KEY (symbol, interval, ts_utc, is_adjusted)
);

CREATE TABLE IF NOT EXISTS quotes (
  symbol TEXT NOT NULL,
  ts_utc TIMESTAMPTZ NOT NULL,
  bid DOUBLE PRECISION,
  ask DOUBLE PRECISION,
  bid_size DOUBLE PRECISION,
  ask_size DOUBLE PRECISION,
  last DOUBLE PRECISION,
  exchange TEXT,
  source TEXT,
  PRIMARY KEY (symbol, ts_utc)
);

CREATE TABLE IF NOT EXISTS trades (
  symbol TEXT NOT NULL,
  ts_utc TIMESTAMPTZ NOT NULL,
  price DOUBLE PRECISION NOT NULL,
  size DOUBLE PRECISION NOT NULL,
  exchange TEXT,
  conditions TEXT,
  source TEXT,
  PRIMARY KEY (symbol, ts_utc, price, size)
);

CREATE TABLE IF NOT EXISTS corporate_actions (
  symbol TEXT NOT NULL,
  ex_date DATE NOT NULL,
  action_type TEXT NOT NULL,
  value DOUBLE PRECISION NOT NULL,
  dividend_type TEXT,
  currency TEXT DEFAULT 'USD',
  record_date DATE,
  pay_date DATE,
  source TEXT,
  raw_json TEXT,
  PRIMARY KEY (symbol, ex_date, action_type)
);

CREATE TABLE IF NOT EXISTS fundamentals (
  symbol TEXT NOT NULL,
  as_of_date DATE NOT NULL,
  forward_pe DOUBLE PRECISION,
  pb DOUBLE PRECISION,
  beta DOUBLE PRECISION,
  dividend_yield DOUBLE PRECISION,
  profit_margin DOUBLE PRECISION,
  source TEXT,
  PRIMARY KEY (symbol, as_of_date)
);

CREATE TABLE IF NOT EXISTS features (
  symbol TEXT NOT NULL,
  ts_utc TIMESTAMPTZ NOT NULL,
  feature_set TEXT NOT NULL,
  feature_name TEXT NOT NULL,
  value DOUBLE PRECISION,
  PRIMARY KEY (symbol, ts_utc, feature_set, feature_name)
);

CREATE TABLE IF NOT EXISTS signals (
  signal_id TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  strategy TEXT NOT NULL,
  symbol TEXT NOT NULL,
  side TEXT,
  target_qty DOUBLE PRECISION,
  target_notional DOUBLE PRECISION,
  strength DOUBLE PRECISION,
  horizon_bars INTEGER,
  price DOUBLE PRECISION,
  reason TEXT,
  features_json TEXT,
  mode TEXT,
  session_date DATE
);

CREATE TABLE IF NOT EXISTS orders (
  order_id TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  strategy TEXT,
  symbol TEXT NOT NULL,
  side TEXT NOT NULL,
  order_type TEXT,
  qty DOUBLE PRECISION NOT NULL,
  limit_price DOUBLE PRECISION,
  tif TEXT,
  status TEXT NOT NULL,
  filled_qty DOUBLE PRECISION DEFAULT 0,
  avg_fill_price DOUBLE PRECISION,
  broker_order_id TEXT,
  mode TEXT,
  reason TEXT,
  reject_reason TEXT,
  is_entry BOOLEAN DEFAULT TRUE,
  updated_at TIMESTAMPTZ,
  session_date DATE
);

CREATE TABLE IF NOT EXISTS fills (
  fill_id TEXT PRIMARY KEY,
  order_id TEXT,
  ts_utc TIMESTAMPTZ NOT NULL,
  symbol TEXT NOT NULL,
  side TEXT NOT NULL,
  qty DOUBLE PRECISION NOT NULL,
  price DOUBLE PRECISION NOT NULL,
  commission DOUBLE PRECISION DEFAULT 0,
  fees DOUBLE PRECISION DEFAULT 0,
  slippage DOUBLE PRECISION DEFAULT 0,
  liquidity TEXT,
  strategy TEXT,
  mode TEXT,
  session_date DATE
);

CREATE TABLE IF NOT EXISTS positions (
  as_of_ts TIMESTAMPTZ NOT NULL,
  mode TEXT NOT NULL,
  strategy TEXT NOT NULL,
  symbol TEXT NOT NULL,
  qty DOUBLE PRECISION NOT NULL,
  avg_price DOUBLE PRECISION,
  market_price DOUBLE PRECISION,
  market_value DOUBLE PRECISION,
  realized_pnl DOUBLE PRECISION,
  unrealized_pnl DOUBLE PRECISION,
  PRIMARY KEY (as_of_ts, mode, strategy, symbol)
);

CREATE TABLE IF NOT EXISTS pnl (
  ts_utc TIMESTAMPTZ NOT NULL,
  mode TEXT NOT NULL,
  strategy TEXT NOT NULL,
  symbol TEXT NOT NULL,
  realized_pnl DOUBLE PRECISION,
  unrealized_pnl DOUBLE PRECISION,
  fees DOUBLE PRECISION,
  net_pnl DOUBLE PRECISION,
  gross_exposure DOUBLE PRECISION,
  net_exposure DOUBLE PRECISION,
  equity DOUBLE PRECISION,
  drawdown DOUBLE PRECISION,
  PRIMARY KEY (ts_utc, mode, strategy, symbol)
);

CREATE TABLE IF NOT EXISTS risk_events (
  event_id TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  severity TEXT,
  rule TEXT,
  symbol TEXT,
  message TEXT,
  action TEXT,
  details_json TEXT,
  mode TEXT,
  session_date DATE
);

CREATE TABLE IF NOT EXISTS kill_switch_events (
  event_id TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  source TEXT,
  reason TEXT,
  active BOOLEAN,
  resolved_ts TIMESTAMPTZ,
  resolved_by TEXT,
  mode TEXT,
  details_json TEXT
);

CREATE TABLE IF NOT EXISTS account_snapshots (
  ts_utc TIMESTAMPTZ NOT NULL,
  mode TEXT NOT NULL,
  account_type TEXT,
  buying_power DOUBLE PRECISION,
  regt_buying_power DOUBLE PRECISION,
  daytrading_buying_power DOUBLE PRECISION,
  margin_used DOUBLE PRECISION,
  cash DOUBLE PRECISION,
  settled_cash DOUBLE PRECISION,
  unsettled_cash DOUBLE PRECISION,
  day_trades_used INTEGER,
  day_trade_limit INTEGER,
  pdt_flag BOOLEAN,
  shorting_enabled BOOLEAN,
  positions_json TEXT,
  source TEXT,
  PRIMARY KEY (ts_utc, mode)
);

CREATE TABLE IF NOT EXISTS logs (
  log_id TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  level TEXT,
  component TEXT,
  message TEXT,
  context_json TEXT,
  mode TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
  alert_id TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  channel TEXT,
  severity TEXT,
  category TEXT,
  message TEXT,
  sent BOOLEAN,
  error TEXT,
  mode TEXT
);

CREATE TABLE IF NOT EXISTS data_quality (
  check_id TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  symbol TEXT,
  check_type TEXT,
  severity TEXT,
  passed BOOLEAN,
  details_json TEXT,
  session_date DATE,
  source TEXT
);

CREATE TABLE IF NOT EXISTS event_calendar (
  event_ts_utc TIMESTAMPTZ PRIMARY KEY,
  event_type TEXT,
  importance TEXT,
  name TEXT,
  source TEXT
);

CREATE TABLE IF NOT EXISTS paper_days (
  session_date DATE PRIMARY KEY,
  mode TEXT,
  data_source TEXT,
  live_data BOOLEAN,
  started_ts TIMESTAMPTZ,
  ended_ts TIMESTAMPTZ,
  complete_session BOOLEAN,
  signals INTEGER,
  orders INTEGER,
  fills INTEGER,
  net_pnl DOUBLE PRECISION,
  max_drawdown DOUBLE PRECISION,
  risk_breaches INTEGER,
  data_quality_ok BOOLEAN,
  kill_switch_events INTEGER,
  report_json TEXT
);

CREATE TABLE IF NOT EXISTS heartbeats (
  component TEXT PRIMARY KEY,
  ts_utc TIMESTAMPTZ NOT NULL,
  status TEXT,
  details_json TEXT
);

CREATE TABLE IF NOT EXISTS system_state (
  key TEXT PRIMARY KEY,
  value TEXT,
  updated_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS ml_models (
  model_id TEXT PRIMARY KEY,
  trained_ts TIMESTAMPTZ,
  strategy TEXT,
  train_start DATE,
  train_end DATE,
  test_start DATE,
  test_end DATE,
  params_json TEXT,
  metrics_json TEXT,
  feature_importance_json TEXT,
  artifact_path TEXT
);

CREATE TABLE IF NOT EXISTS backtest_runs (
  run_id TEXT PRIMARY KEY,
  created_ts TIMESTAMPTZ,
  strategy TEXT,
  config_json TEXT,
  start_date DATE,
  end_date DATE,
  metrics_json TEXT,
  report_path TEXT
);
