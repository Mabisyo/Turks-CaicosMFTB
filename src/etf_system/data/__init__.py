"""Data layer: warehouse, ingestion, corporate actions, quality, universe."""

from .corporate_actions import (
    DIVIDEND,
    MERGER,
    SPINOFF,
    SPLIT,
    CorporateAction,
    CorporateActionCalendar,
    actions_to_frame,
    adjust_bars,
    compute_adjustment_factors,
    frame_to_actions,
    raw_multiplier,
)
from .quality import DataQualityChecker, QualityIssue, QualityReport, check_stale_feed
from .store import (
    DataWarehouse,
    DuckDBWarehouse,
    ParquetStore,
    PostgresWarehouse,
    apply_migrations,
    new_id,
    open_warehouse,
    write_json,
)
from .synthetic import generate_synthetic_data, synthetic_corporate_actions
from .universe import (
    MAX_CUSTOM_ETFS,
    CustomUniverse,
    Instrument,
    LiquidityMetrics,
    UniverseDataError,
    UniverseError,
    UniverseFilter,
    UniversePlan,
    UniverseSelection,
    build_universe_from_data,
    compute_liquidity_metrics,
    instruments_frame,
    load_instruments,
    make_fallback_plan,
    parse_symbol_list,
    resolve_universe_plan,
    synthetic_fallback_enabled,
    synthetic_fallback_symbols,
    validate_custom_universe,
)

__all__ = [
    "DIVIDEND", "MERGER", "SPINOFF", "SPLIT",
    "CorporateAction", "CorporateActionCalendar", "actions_to_frame", "adjust_bars",
    "compute_adjustment_factors", "frame_to_actions", "raw_multiplier",
    "DataQualityChecker", "QualityIssue", "QualityReport", "check_stale_feed",
    "DataWarehouse", "DuckDBWarehouse", "ParquetStore", "PostgresWarehouse", "apply_migrations",
    "new_id", "open_warehouse", "write_json",
    "generate_synthetic_data", "synthetic_corporate_actions",
    "Instrument", "LiquidityMetrics", "UniverseFilter", "UniverseSelection",
    "build_universe_from_data", "compute_liquidity_metrics", "instruments_frame", "load_instruments",
    "MAX_CUSTOM_ETFS", "UniverseError", "UniverseDataError", "CustomUniverse", "UniversePlan",
    "parse_symbol_list", "validate_custom_universe", "synthetic_fallback_enabled",
    "synthetic_fallback_symbols", "make_fallback_plan", "resolve_universe_plan",
]
