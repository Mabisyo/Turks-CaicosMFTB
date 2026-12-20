"""ETF intraday trading system.

Phases
------
1. Data pipeline (ingestion, corporate actions, warehouse, quality, universe).
2. Backtester + event-driven simulation using the C++ core.
3. Math/ML strategies with walk-forward out-of-sample validation.
4. Paper trading stack (risk, monitoring, kill switch, paper gate).
5. LIVE mode (explicit opt-in, passing paper gate, smallest size).
"""

__version__ = "0.1.0"
