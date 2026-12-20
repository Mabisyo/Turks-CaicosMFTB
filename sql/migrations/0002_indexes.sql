-- 0002_indexes.sql : query-path indexes (ignored gracefully by DuckDB if unsupported).

CREATE INDEX IF NOT EXISTS idx_bars_symbol_date ON bars (symbol, session_date);
CREATE INDEX IF NOT EXISTS idx_bars_date ON bars (session_date);
CREATE INDEX IF NOT EXISTS idx_quotes_symbol_ts ON quotes (symbol, ts_utc);
CREATE INDEX IF NOT EXISTS idx_trades_symbol_ts ON trades (symbol, ts_utc);
CREATE INDEX IF NOT EXISTS idx_features_ts ON features (ts_utc);
CREATE INDEX IF NOT EXISTS idx_signals_strategy_ts ON signals (strategy, ts_utc);
CREATE INDEX IF NOT EXISTS idx_signals_session ON signals (session_date);
CREATE INDEX IF NOT EXISTS idx_orders_session ON orders (session_date);
CREATE INDEX IF NOT EXISTS idx_fills_session ON fills (session_date);
CREATE INDEX IF NOT EXISTS idx_fills_strategy ON fills (strategy);
CREATE INDEX IF NOT EXISTS idx_pnl_mode_ts ON pnl (mode, ts_utc);
CREATE INDEX IF NOT EXISTS idx_risk_events_ts ON risk_events (ts_utc);
CREATE INDEX IF NOT EXISTS idx_risk_events_session ON risk_events (session_date);
CREATE INDEX IF NOT EXISTS idx_logs_ts ON logs (ts_utc);
CREATE INDEX IF NOT EXISTS idx_dq_session ON data_quality (session_date);
