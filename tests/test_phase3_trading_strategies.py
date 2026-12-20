"""Tests for Phase 3 strategy modules (mean reversion, stat arb, stochastic control, ensemble).

All frames are synthetic, deterministic and session-aligned (09:30-16:00 ET
built as UTC timestamps), so no network or user data is touched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import etf_system.strategies.ensemble as ensemble_mod
import etf_system.strategies.stochastic_control as sc_mod
from etf_system.strategies import SIGNAL_COLUMNS, available_strategies, build_strategy, get_strategy_class
from etf_system.strategies.ensemble import EnsembleStrategy, cap_weights, softmax_weights, waterfill
from etf_system.strategies.mean_reversion import MeanReversionStrategy
from etf_system.strategies.stat_arb import StatArbStrategy
from etf_system.strategies.stochastic_control import StochasticControlStrategy


# --------------------------------------------------------------------- helpers
def session_index(n_days: int, bars_per_day: int = 390, start_date: str = "2025-01-02") -> pd.DatetimeIndex:
    days = pd.bdate_range(start_date, periods=n_days)
    chunks = []
    for d in days:
        start = pd.Timestamp(f"{d.date()} 09:30", tz="America/New_York").tz_convert("UTC")
        chunks.append(pd.date_range(start, periods=bars_per_day, freq="1min", tz="UTC"))
    return pd.DatetimeIndex(np.concatenate([c.to_numpy() for c in chunks]))


def make_symbol_frame(symbol: str, close: np.ndarray, ts: pd.DatetimeIndex, *, spread: float | None = 1.5,
                      volume: np.ndarray | None = None, seed: int = 0) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    n = len(close)
    rng = np.random.default_rng(seed)
    session_date = pd.Series(ts).dt.tz_convert("America/New_York").dt.date.to_numpy()
    mins = np.concatenate([np.arange(390, dtype=float) for _ in range(n // 390 + 1)])[:n]
    out = {
        "symbol": symbol,
        "ts_utc": ts,
        "session_date": session_date,
        "open": close * (1.0 + rng.normal(0.0, 0.0003, n)),
        "high": close * 1.0015,
        "low": close * 0.9985,
        "close": close,
        "raw_close": close,
        "volume": rng.lognormal(5.0, 0.4, n) if volume is None else np.asarray(volume, dtype=float),
        "vwap_session": pd.Series(close).rolling(20, min_periods=1).mean().to_numpy(),
        "minutes_since_open": mins,
        "time_of_day": mins / 390.0,
        "book_imbalance": rng.normal(0.0, 0.2, n),
    }
    if spread is not None:
        out["spread_bps"] = np.full(n, float(spread))
    return pd.DataFrame(out)


def oscillating_frame(n_days: int = 2, symbol: str = "SPY", *, period: int = 40, seed: int = 1,
                      spread: float | None = 1.5) -> pd.DataFrame:
    """Quiet trend + 40-bar sine wave: VWAP deviations and Bollinger bands oscillate."""
    rng = np.random.default_rng(seed)
    ts = session_index(n_days)
    n = len(ts)
    k = np.arange(n) % 390
    noise = rng.normal(0.0, 0.0006, n)
    logp = 0.006 * np.sin(2.0 * np.pi * k / period) + np.cumsum(noise) * 0.3
    close = 100.0 * np.exp(logp)
    return make_symbol_frame(symbol, close, ts, spread=spread, seed=seed)


def ou_frame(symbol: str = "SPY", n_days: int = 2, *, phi: float = 0.90, sigma: float = 0.012,
             price: float = 400.0, seed: int = 5, spread: float | None = 2.0) -> pd.DataFrame:
    """Log-price follows a mean-reverting OU process -> stationary mean-reverting deviations."""
    rng = np.random.default_rng(seed)
    ts = session_index(n_days)
    n = len(ts)
    k = np.arange(n) % 390
    x = np.zeros(n)
    for i in range(1, n):
        if k[i] != 0:
            x[i] = 0.90 * x[i - 1] + rng.normal(0.0, sigma)
    del phi
    close = price * np.exp(x)
    return make_symbol_frame(symbol, close, ts, spread=spread, seed=seed)


def pair_frames(n_days: int = 3, *, seed: int = 5, x_vol: float = 0.00005, phi: float = 0.85,
                sigma: float = 0.35) -> pd.DataFrame:
    """Cointegrated synthetic pair SPY (y) / IVV (x): y = x + stationary AR(1) spread."""
    rng = np.random.default_rng(seed)
    ts = session_index(n_days)
    n = len(ts)
    x = 500.0 * np.exp(np.cumsum(rng.normal(0.0, x_vol, n)))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = phi * spread[i - 1] + rng.normal(0.0, sigma)
    y = x + spread
    return pd.concat(
        [make_symbol_frame("SPY", y, ts, spread=1.5, seed=seed),
         make_symbol_frame("IVV", x, ts, spread=1.5, seed=seed + 1)],
        ignore_index=True,
    ).sort_values(["ts_utc", "symbol"]).reset_index(drop=True)


PAIR_PARAMS = {
    "pairs": [{"id": "TEST", "y": "SPY", "x": "IVV", "lookback_bars": 80, "entry_z": 1.8,
               "exit_z": 0.4, "stop_z": 4.0}],
    "min_gate_bars": 60,
    "gate_eval_interval_bars": 30,
}


def assert_contract(sig: pd.DataFrame, frame: pd.DataFrame) -> None:
    assert len(sig) == len(frame)
    for col in SIGNAL_COLUMNS:
        assert col in sig.columns, col
    assert set(pd.unique(sig["action"])) <= {"BUY", "SELL", "HOLD"}
    assert np.isfinite(sig["target_qty"].to_numpy(dtype=float)).all()
    s = sig["strength"].to_numpy(dtype=float)
    assert np.isfinite(s).all() and (s >= 0.0).all() and (s <= 1.0).all()
    assert (pd.to_datetime(sig["decision_ts"], utc=True)
            - pd.to_datetime(sig["ts_utc"], utc=True) == pd.Timedelta(minutes=1)).all()
    assert (sig["symbol"].astype(str).to_numpy() == frame["symbol"].astype(str).str.upper().to_numpy()).all()
    assert (pd.to_datetime(sig["ts_utc"], utc=True).to_numpy()
            == pd.to_datetime(frame["ts_utc"], utc=True).to_numpy()).all()
    # targets change only on BUY / SELL rows (per symbol, in timestamp order within the frame)
    for sym, part in sig.groupby(sig["symbol"].astype(str)):
        prev = 0.0
        for row in part.itertuples(index=False):
            tgt = float(row.target_qty)
            act = row.action
            if act == "HOLD":
                assert tgt == pytest.approx(prev), (sym, row.ts_utc, tgt, prev)
            prev = tgt


def assert_prefix_equal(strategy_factory, frame: pd.DataFrame, cutoff: pd.Timestamp, cols: list[str]) -> None:
    full = strategy_factory().generate(frame)
    prefix_frame = frame[pd.to_datetime(frame["ts_utc"], utc=True) <= cutoff].reset_index(drop=True)
    part = strategy_factory().generate(prefix_frame)
    fpref = full[pd.to_datetime(full["ts_utc"], utc=True) <= cutoff].reset_index(drop=True)
    assert len(part) == len(fpref) and len(part) > 0
    for col in cols:
        a, b = fpref[col].to_numpy(), part[col].to_numpy()
        if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
            assert np.allclose(a.astype(float), b.astype(float), equal_nan=True), col
        else:
            assert list(a) == list(b), col


# -------------------------------------------------------------------- registry
def test_phase3_strategies_registered_and_resolve_from_config(cfg):
    for name in ("mean_reversion", "stat_arb", "stochastic_control", "ml", "ensemble"):
        assert name in available_strategies()
    assert get_strategy_class("mean_reversion") is MeanReversionStrategy
    assert get_strategy_class("MEAN_REVERSION") is MeanReversionStrategy
    assert get_strategy_class("stat_arb") is StatArbStrategy
    assert get_strategy_class("stochastic_control") is StochasticControlStrategy
    assert get_strategy_class("ensemble") is EnsembleStrategy

    mr = build_strategy("mean_reversion", cfg)
    assert mr.params["entry_z"] == 2.0 and mr.params["base_order_shares"] == 50

    sa = build_strategy("stat_arb", cfg)
    assert sa.params["zscore_window"] == 60 and sa.params["min_cost_edge_mult"] == 2.0

    sc = build_strategy("stochastic_control", cfg)
    assert sc.params["gamma"] == 0.1 and sc.params["ou_window"] == 90
    assert sc.params["target_symbols"] == ["SPY", "QQQ", "XLF", "XLE"]

    # explicit per-run overrides are kept separate from config values
    over = build_strategy("stochastic_control", cfg, params={"max_entry": 1.5, "hjb_sizing": False})
    assert over.params["max_entry"] == 1.5 and over.params["hjb_sizing"] is False
    assert over.params["gamma"] == 0.1
    assert over.explicit_params == {"max_entry": 1.5, "hjb_sizing": False}

    ml = build_strategy("ml", cfg)
    assert ml.params["entry_prob_threshold"] == 0.58 and ml.explicit_params == {}
    ens = build_strategy("ensemble", cfg)
    assert ens.params["risk_budget_total"] == 0.9 and ens.params["rebalance_bars"] == 390


# --------------------------------------------------------------- mean reversion
def test_mean_reversion_entries_exits_gates_and_schema(cfg):
    frame = oscillating_frame(2, spread=1.5)
    st = build_strategy("mean_reversion", cfg, params={"allow_short": True})
    sig = st.generate(frame)
    assert_contract(sig, frame)
    acts = sig["action"].value_counts().to_dict()
    assert acts.get("BUY", 0) >= 5 and acts.get("SELL", 0) >= 5
    assert set(np.unique(sig["target_qty"])) == {0.0, 50.0, -50.0}
    assert (sig["horizon_bars"] == 30).all()

    # warm-up: indicators unavailable
    assert (sig["action"].iloc[:20] == "HOLD").all()
    assert (sig["target_qty"].iloc[:20] == 0.0).all()
    assert set(sig["_state"].iloc[:20]) <= {"warmup"}

    longs = sig[sig["reason"].str.startswith("enter_long")]
    shorts = sig[sig["reason"].str.startswith("enter_short")]
    assert len(longs) > 0 and len(shorts) > 0
    assert (longs["target_qty"] == 50.0).all() and (longs["action"] == "BUY").all()
    assert (shorts["target_qty"] == -50.0).all() and (shorts["action"] == "SELL").all()
    # entry z-score at/beyond the entry threshold, exits converged around the mean
    assert (longs["_z"] <= -2.0 + 1e-9).all()
    assert (shorts["_z"] >= 2.0 - 1e-9).all()
    assert longs["_realized_vol"].between(0.02, 0.80).all()
    exits = sig[sig["_state"] == "exit_meanrev"]
    assert len(exits) >= 5
    assert (exits["_z"].abs() <= 0.3 + 1e-9).all()
    assert (exits["target_qty"] == 0.0).all()
    # entries never happen inside the opening / pre-close windows
    entry_rows = sig[sig["_state"].isin(["enter_long", "enter_short"])]
    mins = frame.loc[entry_rows.index, "minutes_since_open"].to_numpy()
    assert (mins >= 20.0).all() and (mins <= 380.0).all()
    # every session is flat during the final 10 minutes
    k = np.arange(len(frame)) % 390
    assert (sig["target_qty"].to_numpy()[k >= 380] == 0.0).all()
    blocked_states = sig["_state"].astype(str)
    assert blocked_states.str.startswith("blocked:").any()

    # quote gate: wide spread and missing spread column both block entries
    wide = frame.copy()
    wide["spread_bps"] = 50.0
    sig_wide = build_strategy("mean_reversion", cfg, params={"allow_short": True}).generate(wide)
    assert (sig_wide["action"] == "HOLD").all()
    assert (sig_wide["target_qty"] == 0.0).all()
    assert sig_wide["reason"].str.contains("spread=50.0>8").any()

    missing = frame.drop(columns=["spread_bps"])
    sig_missing = build_strategy("mean_reversion", cfg, params={"allow_short": True}).generate(missing)
    assert (sig_missing["target_qty"] == 0.0).all()
    assert sig_missing["reason"].str.contains("no_quote").any()

    # long-only mode never emits a short target
    sig_long = build_strategy("mean_reversion", cfg, params={"allow_short": False}).generate(frame)
    assert (sig_long["target_qty"] >= 0.0).all()
    assert not sig_long["reason"].str.startswith("enter_short").any()
    assert sig_long["reason"].str.contains("short_disabled").any()

    # volatility regime floor blocks every entry
    quiet = build_strategy("mean_reversion", cfg, params={"vol_min": 5.0}).generate(frame)
    assert (quiet["target_qty"] == 0.0).all()
    assert quiet["reason"].str.contains("rvol=").any()

    # trend filter blocks fading; entry sizing honours order / position caps
    capped = build_strategy("mean_reversion", cfg, params={
        "allow_short": True, "base_order_shares": 300, "max_position_shares": 20,
    }).generate(frame)
    assert set(np.unique(capped["target_qty"])) == {0.0, 20.0, -20.0}
    assert (capped["target_qty"].abs() <= 20.0).all()


def test_mean_reversion_causal_prefix_and_flatten_reason(cfg):
    frame = oscillating_frame(2)
    factory = lambda: build_strategy("mean_reversion", cfg, params={"allow_short": True})  # noqa: E731
    cutoff = pd.Timestamp("2025-01-02 18:30", tz="UTC")
    assert_prefix_equal(factory, frame, cutoff, [
        "target_qty", "action", "strength", "reason", "_z", "_z_bb", "_realized_vol", "_state",
    ])
    # with a non-causal/truncated prefix the warm-up and subsequent decisions are identical
    full = factory().generate(frame)
    part = factory().generate(frame[pd.to_datetime(frame["ts_utc"], utc=True) <= cutoff].reset_index(drop=True))
    assert list(part["action"]) == list(full.loc[part.index, "action"])


# -------------------------------------------------------------------- stat arb
def test_stat_arb_cointegrated_pair_entries_exits_and_market_neutral_legs(cfg):
    frame = pair_frames(3)
    sa = build_strategy("stat_arb", cfg, params=PAIR_PARAMS)
    sig = sa.generate(frame)
    assert_contract(sig, frame)
    rep = sa.report()
    info = rep["pairs"][0]
    assert info["status"] == "ok" and info["entries"] >= 2 and info["exits"] >= 2
    assert info["gate_evals"] > 0 and info["gate_pass"] > 0
    assert (sig["horizon_bars"] == 120).all()

    # diagnostics columns for the pair exist for both symbols
    for col in ("z_TEST", "beta_TEST", "gate_TEST", "open_TEST"):
        assert col in sig.columns
    assert np.isfinite(sig["z_TEST"]).any() and sig["gate_TEST"].isin([0, 1]).all()

    # on entry rows the y and x legs are market-neutral (opposite signs for a positive beta,
    # |x_leg| ~= |beta| * |y_leg| within rounding) and stay inside the per-leg cap
    changed = sig[sig["reason"].str.contains("enter_")]
    assert len(changed) > 0
    for ts, grp in changed.groupby("ts_utc"):
        if len(grp) != 2:
            continue
        by = grp.set_index("symbol")
        y_t, x_t = float(by.loc["SPY", "target_qty"]), float(by.loc["IVV", "target_qty"])
        beta = float(by.loc["SPY", "beta_TEST"])
        assert y_t != 0.0 and x_t != 0.0
        assert np.sign(x_t) == -np.sign(beta) * np.sign(y_t)
        assert abs(abs(x_t) - abs(beta * y_t)) <= 1.0
        assert abs(y_t) <= 1000.0 and abs(x_t) <= 1000.0
        # per-pair diagnostics live on the y-symbol rows; the pair-level gate is shared
        assert bool(by.loc["SPY", "gate_TEST"])
        assert bool(by.loc["SPY", "open_TEST"]) and not bool(by.loc["IVV", "open_TEST"])
        # z-score at entry meets the configured threshold
        assert abs(float(by.loc["SPY", "z_TEST"])) >= 1.8 - 1e-6
    # exits return both legs to flat
    exits = sig[sig["reason"].str.contains("exit_")]
    assert len(exits) > 0
    assert (exits["target_qty"] == 0.0).all()
    # every session ends flat
    last_ts = pd.to_datetime(frame["ts_utc"], utc=True).dt.tz_convert("America/New_York").dt.date
    assert (last_ts == last_ts.max()).any()


def test_stat_arb_skips_bad_pairs_cost_filter_gate_and_netting(cfg):
    # missing symbol + insufficient history are reported, never crash
    small = pair_frames(1).iloc[:40].reset_index(drop=True)  # 20 timestamps per symbol
    params = {
        "pairs": [
            {"id": "MISS", "y": "SPY", "x": "VOO", "lookback_bars": 80},
            {"id": "SHORT", "y": "SPY", "x": "IVV", "lookback_bars": 80, "entry_z": 1.8},
        ],
        "min_gate_bars": 5,
    }
    sa = build_strategy("stat_arb", cfg, params=params)
    sig = sa.generate(small)
    rep = {p["id"]: p for p in sa.report()["pairs"]}
    assert rep["MISS"]["status"] == "skipped_missing_symbol"
    assert rep["SHORT"]["status"] == "skipped_insufficient_bars"
    assert (sig["target_qty"] == 0.0).all()

    frame = pair_frames(3)
    # cost filter: require an impossible edge multiple -> zero entries
    costly = build_strategy("stat_arb", cfg, params={**PAIR_PARAMS, "min_cost_edge_mult": 1e6})
    sig_c = costly.generate(frame)
    assert (sig_c["target_qty"] == 0.0).all()
    assert costly.report()["pairs"][0]["entries"] == 0

    # cointegration gate: impossible ADF threshold -> gate never passes, no entries
    no_gate_params = {
        "pairs": [{**PAIR_PARAMS["pairs"][0], "cointegration_pvalue_proxy": -100.0}],
        "min_gate_bars": 60, "gate_eval_interval_bars": 30,
    }
    no_gate = build_strategy("stat_arb", cfg, params=no_gate_params)
    sig_ng = no_gate.generate(frame)
    assert (sig_ng["target_qty"] == 0.0).all()
    assert no_gate.report()["pairs"][0]["gate_pass"] == 0

    # wide quotes block entries on both legs
    wide = frame.copy()
    wide["spread_bps"] = 99.0
    sig_w = build_strategy("stat_arb", cfg, params=PAIR_PARAMS).generate(wide)
    assert (sig_w["target_qty"] == 0.0).all()

    # netting: two identical pairs sharing both symbols open in the same direction -> targets add
    single = build_strategy("stat_arb", cfg, params=PAIR_PARAMS).generate(frame)
    s_entry = single[single["reason"].str.contains("enter_")]
    first_entry_ts = s_entry["ts_utc"].iloc[0]
    base = s_entry[s_entry["ts_utc"] == first_entry_ts].set_index("symbol")["target_qty"].to_dict()
    two_params = {
        "pairs": [
            {"id": "A", "y": "SPY", "x": "IVV", "lookback_bars": 80, "entry_z": 1.8, "exit_z": 0.4, "stop_z": 4.0},
            {"id": "B", "y": "SPY", "x": "IVV", "lookback_bars": 80, "entry_z": 1.8, "exit_z": 0.4, "stop_z": 4.0},
        ],
        "min_gate_bars": 60, "gate_eval_interval_bars": 30, "max_pairs_open": 3,
    }
    two = build_strategy("stat_arb", cfg, params=two_params)
    sig2 = two.generate(frame)
    assert two.report()["pairs"][0]["entries"] >= 1 and two.report()["pairs"][1]["entries"] >= 1
    e2 = sig2[(sig2["ts_utc"] == first_entry_ts) & sig2["reason"].str.contains("enter_")].set_index("symbol")
    assert e2.loc["SPY", "target_qty"] == pytest.approx(2.0 * base["SPY"])
    assert e2.loc["IVV", "target_qty"] == pytest.approx(2.0 * base["IVV"])
    # max_pairs_open honours position caps
    assert abs(e2.loc["SPY", "target_qty"]) <= 1000.0 and abs(e2.loc["IVV", "target_qty"]) <= 1000.0


def test_stat_arb_kalman_hedge_and_causal_prefix(cfg):
    frame = pair_frames(2)
    kalman_params = {
        "pairs": [{"id": "K", "y": "SPY", "x": "IVV", "lookback_bars": 80, "hedge": "kalman",
                   "entry_z": 1.8, "exit_z": 0.4, "stop_z": 4.0}],
        "min_gate_bars": 60, "gate_eval_interval_bars": 30, "hedge": "kalman",
    }
    sa = build_strategy("stat_arb", cfg, params=kalman_params)
    sig = sa.generate(frame)
    assert_contract(sig, frame)
    info = sa.report()["pairs"][0]
    assert info["status"] == "ok"
    assert np.isfinite(sig["z_K"]).any() and np.isfinite(sig["beta_K"]).any()

    cutoff = pd.Timestamp("2025-01-03 18:00", tz="UTC")
    factory = lambda: build_strategy("stat_arb", cfg, params=PAIR_PARAMS)  # noqa: E731
    assert_prefix_equal(factory, frame, cutoff, [
        "target_qty", "action", "strength", "reason", "z_TEST", "beta_TEST", "gate_TEST", "open_TEST",
    ])


# ----------------------------------------------------------- stochastic control
def test_stochastic_control_ou_gate_hjb_sizing_and_cadence(cfg, monkeypatch):
    frame = ou_frame("SPY", 2)
    params = {"ou_window": 40, "max_entry": 1.5, "allow_short": True}
    sc_mod._OU_CACHE.clear()
    calls = {"n": 0}
    real_thresholds = sc_mod.cb.ou_optimal_thresholds

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real_thresholds(*args, **kwargs)

    monkeypatch.setattr(sc_mod.cb, "ou_optimal_thresholds", counted)

    st = build_strategy("stochastic_control", cfg, params=params)
    sig = st.generate(frame)
    assert_contract(sig, frame)
    diag = st.last_diagnostics_
    assert diag["allow_short"] is True and diag["hjb_sizing"] is True
    acts = sig["action"].value_counts().to_dict()
    assert acts.get("BUY", 0) >= 3 and acts.get("SELL", 0) >= 3
    # expensive OU threshold optimisation is evaluated on the session/cadence clock, never per bar
    assert 1 <= diag["ou_evals"] <= 4
    assert calls["n"] <= diag["ou_evals"]
    # HJB sizing is called for entries/resizes only, not on every held bar
    assert diag["hjb_calls"] >= diag["entries"] >= 3

    entries = sig[sig["reason"].str.startswith("enter_")]
    assert len(entries) > 0
    assert entries["target_qty"].abs().between(1.0, 150.0).all()
    assert np.allclose(entries["target_qty"].abs(), np.round(entries["target_qty"].abs()))
    assert (entries["_entry_thr"] - 1.5).abs().lt(1e-9).all()
    assert sig["_gate"].astype(bool).sum() > 500
    assert (sig["_stop_thr"].dropna() > sig["_entry_thr"].dropna()).all()
    assert (sig["_tp_thr"].dropna() > 0.0).all()
    assert (sig["_theta"].dropna() > 0.005).all()
    # warm-up / gate-off rows are flat HOLD
    assert (sig["target_qty"].iloc[:78] == 0.0).all()
    assert (sig["action"].iloc[:78] == "HOLD").all()

    # long-only mode suppresses shorts
    long_only = build_strategy("stochastic_control", cfg, params={
        "ou_window": 40, "max_entry": 1.5, "allow_short": False, "hjb_sizing": False,
    })
    sig_l = long_only.generate(frame)
    assert (sig_l["target_qty"] >= 0.0).all()
    assert not sig_l["reason"].str.startswith("enter_short").any()
    # fixed-size mode uses exactly max_position_shares; HJB mode sized below/at the cap
    long_entries = sig_l[sig_l["reason"].str.startswith("enter_long")]
    assert (long_entries["target_qty"] == 150.0).all()
    assert long_only.last_diagnostics_["hjb_calls"] == 0

    # gate fail: half-life/theta gate rejects -> always gate_off, no trades
    off = build_strategy("stochastic_control", cfg, params={
        "ou_window": 40, "max_entry": 1.5, "min_theta": 1.0,
    })
    sig_off = off.generate(frame)
    assert (sig_off["target_qty"] == 0.0).all()
    assert (sig_off["_state"].iloc[78:] == "gate_off").all()
    assert off.last_diagnostics_["entries"] == 0

    # spread and quote gates block entries without emitting targets
    wide = frame.copy()
    wide["spread_bps"] = 50.0
    sig_wide = build_strategy("stochastic_control", cfg, params={**params, "max_spread_bps": 8.0}).generate(wide)
    assert (sig_wide["target_qty"] == 0.0).all()
    assert sig_wide["reason"].str.contains("spread=50.0>").any()

    missing = frame.drop(columns=["spread_bps"])
    sig_miss = build_strategy("stochastic_control", cfg, params={**params, "max_spread_bps": 0.5}).generate(missing)
    assert (sig_miss["target_qty"] == 0.0).all()
    assert sig_miss["reason"].str.contains("no_quote").any()


def test_stochastic_control_target_symbols_max_hold_and_causal_prefix(cfg):
    # two independent OU symbols: targeting only QQQ keeps SPY flat
    spy = ou_frame("SPY", 2, seed=5)
    qqq = ou_frame("QQQ", 2, seed=9)
    both = pd.concat([spy, qqq], ignore_index=True).sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
    sc = build_strategy("stochastic_control", cfg, params={
        "ou_window": 40, "max_entry": 1.5, "allow_short": True, "target_symbols": ["QQQ"],
    })
    sig = sc.generate(both)
    assert_contract(sig, both)
    assert (sig.loc[sig["symbol"] == "SPY", "target_qty"] == 0.0).all()
    assert (sig.loc[sig["symbol"] == "QQQ", "action"] != "HOLD").any()
    assert sc.last_diagnostics_["target_symbols"] == ["QQQ"]

    # max holding period forces exits even when z has not reverted
    st = build_strategy("stochastic_control", cfg, params={
        "ou_window": 40, "max_entry": 1.5, "allow_short": True, "max_hold_bars": 1,
    })
    sig_h = st.generate(spy)
    assert_contract(sig_h, spy)
    exits = sig_h[sig_h["_state"] == "exit_max_hold"]
    assert len(exits) > 0
    assert (exits["target_qty"] == 0.0).all()

    factory = lambda: build_strategy("stochastic_control", cfg, params={  # noqa: E731
        "ou_window": 40, "max_entry": 1.5, "allow_short": True,
    })
    cutoff = pd.Timestamp("2025-01-02 19:00", tz="UTC")
    assert_prefix_equal(factory, spy, cutoff, [
        "target_qty", "action", "strength", "reason", "_z", "_theta", "_half_life",
        "_gate", "_entry_thr", "_tp_thr", "_stop_thr", "_state",
    ])


# -------------------------------------------------------------------- ensemble
def test_ensemble_weight_helpers():
    w = softmax_weights(np.array([1.0, 1.0]), 1.0)
    assert np.allclose(w, [0.5, 0.5])
    w2 = softmax_weights(np.array([2.0, 0.0, np.nan]), 1.0)
    assert w2[0] > w2[1] > 0 and w2[2] == 0.0 and w2.sum() == pytest.approx(1.0)
    assert np.allclose(softmax_weights(np.array([np.nan, np.nan]), 1.0), [0.5, 0.5])
    # lower temperature sharpens weights
    sharp = softmax_weights(np.array([1.0, 0.0]), 0.1)
    assert sharp[0] > softmax_weights(np.array([1.0, 0.0]), 1.0)[0]

    capped = cap_weights(np.array([0.7, 0.2, 0.1]), max_weight=0.5)
    assert capped.sum() == pytest.approx(1.0)
    assert capped.max() <= 0.5 + 1e-9
    # excess above the cap is redistributed proportionally across the remaining weights
    assert np.allclose(capped, [0.5, 0.2 / 0.3 * 0.5, 0.1 / 0.3 * 0.5])
    floored = cap_weights(np.array([0.98, 0.01, 0.01]), max_weight=0.6, min_weight=0.1)
    assert floored.sum() == pytest.approx(1.0)
    assert floored.max() <= 0.6 + 1e-9 and floored.min() >= 0.1 - 1e-9

    alloc = waterfill(np.array([1.0, 2.0, 3.0]), total=1.0, cap=0.4)
    assert alloc.sum() == pytest.approx(1.0) and alloc.max() <= 0.4 + 1e-12
    assert waterfill(np.array([1.0, 1.0]), total=0.5, cap=0.5).tolist() == pytest.approx([0.25, 0.25])
    assert waterfill(np.array([0.0, 0.0]), total=1.0, cap=0.5).tolist() == [0.0, 0.0]
    # cap binds: 3 names, budget 1.5, cap 0.3 -> 0.3 each, remaining 0.6 unallocated
    alloc_cap = waterfill(np.array([1.0, 1.0, 1.0]), total=1.5, cap=0.3)
    assert np.allclose(alloc_cap, [0.3, 0.3, 0.3])


def test_ensemble_real_members_caps_tolerance_flatten_and_causality(cfg):
    frame = oscillating_frame(2)
    params = {
        "members": ["legacy", "mean_reversion"],
        "member_params": {"mean_reversion": {"allow_short": True}},
        "rebalance_bars": 30,
        "min_oos_bars": 20,
        "lookback_bars": 120,
        "risk_budget_total": 0.9,
        "max_symbol_weight": 0.35,
        "max_weight": 0.9,
    }
    ens = build_strategy("ensemble", cfg, params=params)
    sig = ens.generate(frame)
    assert_contract(sig, frame)
    assert "_w_legacy" in sig.columns and "_w_mean_reversion" in sig.columns
    assert len(ens.weight_history_) >= 5

    # weights sum to one, respect the clip and only eligible members get weight
    for item in ens.weight_history_:
        w = np.array(list(item["weights"].values()))
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0.0).all() and (w <= 0.9 + 1e-9).all()
        assert set(item["weights"]) == {"legacy", "mean_reversion"}
    assert ens.last_diagnostics_["member_errors"] == {}
    assert set(ens.member_summary_) == {"legacy", "mean_reversion"}

    # rebalances happen on the configured cadence and at session open
    reb_t = np.flatnonzero(sig["_rebalanced"].to_numpy() == 1)
    assert reb_t[0] == 0
    gaps = np.diff(reb_t)
    # gaps are either >= rebalance_bars or a session-open rebalance after the close flatten
    for t, g in zip(reb_t[1:], gaps):
        assert g >= 30 or (t % 390) == 0
    assert 390 in reb_t

    # gross and per-symbol notional caps (using _equity at that bar and raw close)
    price = frame["close"].to_numpy(dtype=float)
    tgt = sig["target_qty"].to_numpy(dtype=float)
    eq = sig["_equity"].to_numpy(dtype=float)
    assert (eq > 0).all()
    for t in reb_t:
        notional = abs(tgt[t]) * price[t]
        assert notional <= 0.35 * eq[t] + 1e-6
        assert abs(tgt[t]) <= 0.9 * eq[t] / price[t] + 1.0
        assert abs(tgt[t] - round(tgt[t])) < 1e-9
    # session close flatten: last 10 bars of every session flat, flatten events recorded
    k = np.arange(len(frame)) % 390
    assert (tgt[k >= 380] == 0.0).all()
    assert ens.last_diagnostics_["flatten_events"] >= 1
    flat_changes = sig[sig["reason"] == "flatten_session_close"]
    assert len(flat_changes) >= 1 and (flat_changes["action"].isin(["BUY", "SELL"])).all()

    # large tolerance / minimum notional suppresses small rebalance changes
    blocked_tol = build_strategy("ensemble", cfg, params={**params, "rebalance_tolerance_shares": 1e9})
    sig_tol = blocked_tol.generate(frame)
    assert (sig_tol["target_qty"] == 0.0).all() and (sig_tol["action"] == "HOLD").all()
    blocked_min = build_strategy("ensemble", cfg, params={**params, "min_order_notional": 1e15})
    assert (blocked_min.generate(frame)["target_qty"] == 0.0).all()

    # a failing/unknown member is isolated and reported; the remaining member still trades
    broken = build_strategy("ensemble", cfg, params={**params, "members": ["legacy", "no_such_strategy"]})
    sig_b = broken.generate(frame)
    assert "no_such_strategy" in broken.last_diagnostics_["member_errors"]
    assert "legacy" in broken.last_diagnostics_["members"]
    assert (sig_b["action"] != "HOLD").any()

    # causality: prefix of the ensemble output equals a run on the truncated frame
    cutoff = pd.Timestamp("2025-01-03 16:00", tz="UTC")
    factory = lambda: build_strategy("ensemble", cfg, params=params)  # noqa: E731
    assert_prefix_equal(factory, frame, cutoff, [
        "target_qty", "action", "strength", "reason", "_equity", "_gross_frac", "_rebalanced",
        "_w_legacy", "_w_mean_reversion",
    ])


def test_ensemble_weights_respond_to_member_performance(cfg, monkeypatch):
    class FakeMember:
        def __init__(self, sign: float):
            self.sign = float(sign)

        def generate(self, features, *, context=None):
            out = features[["symbol", "ts_utc"]].copy().reset_index(drop=True)
            out["target_qty"] = self.sign * 100.0
            return out

    original = ensemble_mod.build_strategy

    def fake_build(name, cfg=None, *, params=None):
        return FakeMember(1.0 if name == "good" else -1.0)

    monkeypatch.setattr(ensemble_mod, "build_strategy", fake_build)
    ts = session_index(1)
    n = len(ts)
    rng = np.random.default_rng(2)
    px = 100.0 * np.exp(np.linspace(0.0, 0.03, n) + np.cumsum(rng.normal(0.0, 0.0004, n)))
    frame = make_symbol_frame("SPY", px, ts, seed=2)
    ens = build_strategy("ensemble", cfg, params={
        "members": ["good", "bad"], "rebalance_bars": 20, "min_oos_bars": 20,
        "lookback_bars": 80, "max_weight": 0.9, "min_weight": 0.0, "temperature": 1.0,
        "decay": 0.999, "risk_budget_total": 0.5, "max_symbol_weight": 0.5, "use_sharpe": True,
    })
    try:
        sig = ens.generate(frame)
    finally:
        monkeypatch.setattr(ensemble_mod, "build_strategy", original)
    history = ens.weight_history_
    # fallback equal weights before any member has enough out-of-sample history
    assert history[0]["weights"] == pytest.approx({"good": 0.5, "bad": 0.5})
    # after 20 bars the consistently profitable member dominates up to the cap
    later = history[1]["weights"]
    assert later["good"] == pytest.approx(0.9) and later["bad"] == pytest.approx(0.1)
    assert ens.weights_["good"] == pytest.approx(0.9)
    # the ensemble therefore trades long after the first rebalance and flattens into the close
    assert (sig["target_qty"].iloc[20:40] > 0).all()
    assert (sig["target_qty"].iloc[380:] == 0.0).all()
    # use_sharpe=False path still ranks by mean return
    ens2 = build_strategy("ensemble", cfg, params={
        "members": ["good", "bad"], "rebalance_bars": 20, "min_oos_bars": 20,
        "lookback_bars": 80, "max_weight": 0.9, "temperature": 1.0, "decay": 0.999,
        "use_sharpe": False, "risk_budget_total": 0.5, "max_symbol_weight": 0.5,
    })
    monkeypatch.setattr(ensemble_mod, "build_strategy", fake_build)
    try:
        ens2.generate(frame)
    finally:
        monkeypatch.setattr(ensemble_mod, "build_strategy", original)
    assert ens2.weights_["good"] > ens2.weights_["bad"]
