"""Tests for strategy modules, the strategy registry and signal contracts (Phase 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_system.strategies import (
    SIGNAL_COLUMNS,
    BuyAndHoldStrategy,
    LegacyVoteStrategy,
    Signal,
    SmaCrossStrategy,
    Strategy,
    available_strategies,
    build_strategy,
    get_strategy_class,
)

VOTE_LABELS = ("trend", "cross", "macd", "rsi", "vol", "vwap")


def make_frame(
    close,
    *,
    open_=None,
    volume=None,
    vwap=None,
    symbol: str = "AAA",
    start: str = "2025-01-02 14:30",
) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    n = len(close)
    ts = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    open_ = close.copy() if open_ is None else np.asarray(open_, dtype=float)
    volume = np.full(n, 1000.0) if volume is None else np.asarray(volume, dtype=float)
    vwap = close.copy() if vwap is None else np.asarray(vwap, dtype=float)
    return pd.DataFrame({
        "symbol": symbol,
        "ts_utc": ts,
        "session_date": ts.tz_convert("America/New_York").date,
        "open": open_,
        "high": np.maximum(open_, close) + 0.05,
        "low": np.minimum(open_, close) - 0.05,
        "close": close,
        "raw_close": close,
        "volume": volume,
        "vwap_session": vwap,
    })


def uptrend_frame(n: int = 90) -> pd.DataFrame:
    close = 100.0 + 0.5 * np.arange(n)
    volume = np.full(n, 100.0)
    volume[-1] = 2000.0  # high-volume candle confirms the up move
    return make_frame(close, open_=close - 0.1, volume=volume, vwap=close - 0.2)


def downtrend_frame(n: int = 90) -> pd.DataFrame:
    close = 200.0 - 0.5 * np.arange(n)
    volume = np.full(n, 100.0)
    volume[-1] = 2000.0
    return make_frame(close, open_=close + 0.2, volume=volume, vwap=close + 0.2)


def noisy_frame(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.concatenate([np.full(n // 4, 0.0025), np.full(n // 4, -0.0025), np.zeros(n - 2 * (n // 4))])
    ret = drift + rng.normal(0.0, 0.0012, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[100.0], close[:-1]]) * (1.0 + rng.normal(0.0, 0.0004, n))
    volume = rng.lognormal(mean=5.0, sigma=0.6, size=n)
    spike = rng.random(n) < 0.12
    volume[spike] *= 4.0
    vwap = pd.Series(close).rolling(20, min_periods=1).mean().to_numpy()
    return make_frame(close, open_=open_, volume=volume, vwap=vwap)


def parse_votes(reason: str) -> dict[str, int]:
    # format: "score=+4/6 trend+1 cross+1 macd+1 rsi-1 vol+1 vwap+1"
    tokens = reason.split(" ")[1:]
    out = {}
    for token in tokens:
        for lab in VOTE_LABELS:
            if token.startswith(lab):
                out[lab] = int(token[len(lab):])
    return out


# --------------------------------------------------------------------- registry
def test_registry_resolves_strategies_and_merges_config(cfg):
    names = available_strategies()
    for expected in ("legacy", "buy_and_hold", "sma_cross", "mean_reversion", "stat_arb",
                     "stochastic_control", "ml", "ensemble"):
        assert expected in names
    st = build_strategy("legacy", cfg)
    assert isinstance(st, LegacyVoteStrategy)
    assert st.params["order_shares"] == 20.0
    assert st.params["buy_threshold"] == 2
    assert st.params["allow_short"] is False
    assert st.params["rsi_oversold"] == 30.0
    # per-run parameter overrides win over config
    over = build_strategy("legacy", cfg, params={"order_shares": 5.0, "allow_short": True})
    assert isinstance(over, LegacyVoteStrategy)
    assert over.params["order_shares"] == 5.0 and over.params["allow_short"] is True
    # names are case-insensitive; unknown names raise
    assert isinstance(build_strategy("LEGACY", cfg), LegacyVoteStrategy)
    with pytest.raises(KeyError):
        get_strategy_class("no_such_strategy")
    assert isinstance(build_strategy("sma_cross", cfg), SmaCrossStrategy)
    assert isinstance(build_strategy("buy_and_hold", cfg), BuyAndHoldStrategy)
    # Strategy is abstract
    with pytest.raises(TypeError):
        Strategy()  # type: ignore[abstract]
    assert Signal("SPY", "BUY", 10.0).to_dict()["side"] == "BUY"


def test_signal_contract_columns_are_present():
    sig = build_strategy("legacy", None).generate(uptrend_frame())
    for col in SIGNAL_COLUMNS:
        assert col in sig.columns, col
    assert len(sig) == 90
    assert set(sig["action"].unique()) <= {"BUY", "SELL", "HOLD"}
    assert pd.api.types.is_datetime64_any_dtype(sig["ts_utc"])
    assert (sig["decision_ts"] - sig["ts_utc"] == pd.Timedelta(minutes=1)).all()
    assert (sig["horizon_bars"] == 5).all()


# ----------------------------------------------------------------------- legacy
def test_legacy_uptrend_votes_and_buy_sizing():
    sig = LegacyVoteStrategy().generate(uptrend_frame())
    last = sig.iloc[-1]
    # trend: close>sma20, cross: sma20>sma50, macd: line>signal, rsi: overbought -> contrarian -1,
    # volume: high-volume up candle -> +1, vwap: close>session vwap -> +1  => score +4
    assert last["reason"] == "score=+4/6 trend+1 cross+1 macd+1 rsi-1 vol+1 vwap+1"
    assert parse_votes(last["reason"]) == {"trend": 1, "cross": 1, "macd": 1, "rsi": -1, "vol": 1, "vwap": 1}
    assert last["_score"] == pytest.approx(4.0)
    assert last["action"] == "BUY"
    assert last["target_qty"] == pytest.approx(20.0)
    assert last["strength"] == pytest.approx(4.0 / 6.0)
    assert last["price"] == pytest.approx(uptrend_frame()["raw_close"].iloc[-1])
    # diagnostics are populated on valid rows
    assert np.isfinite(last["_sma_fast"]) and last["_sma_fast"] > last["_sma_slow"]
    assert np.isfinite(last["_rsi"]) and last["_rsi"] > 70.0
    assert np.isfinite(last["_vol_ratio"]) and last["_vol_ratio"] > 1.5

    # warm-up: missing indicators -> HOLD, flat target, zero strength
    first = sig.iloc[0]
    assert first["action"] == "HOLD" and first["target_qty"] == 0.0 and first["strength"] == 0.0
    assert "warmup" in first["reason"]
    warm = sig.iloc[:49]  # sma50 unavailable before index 49
    assert (warm["action"] == "HOLD").all()
    assert (warm["target_qty"] == 0.0).all()
    # from the first valid BUY the long target is established and then held
    assert (sig["target_qty"].iloc[50:] == 20.0).all()
    assert sig["action"].iloc[50] == "BUY"


def test_legacy_downtrend_votes_and_sell_without_short():
    sig = LegacyVoteStrategy().generate(downtrend_frame())
    last = sig.iloc[-1]
    assert last["reason"] == "score=-4/6 trend-1 cross-1 macd-1 rsi+1 vol-1 vwap-1"
    assert last["action"] == "SELL"
    assert last["strength"] == pytest.approx(-4.0 / 6.0)
    # long/flat mode: a SELL targets flat, never a short
    assert (sig["target_qty"] == 0.0).all()

    short_sig = LegacyVoteStrategy({"allow_short": True}).generate(downtrend_frame())
    assert short_sig.iloc[-1]["action"] == "SELL"
    assert short_sig.iloc[-1]["target_qty"] == pytest.approx(-20.0)
    assert (short_sig["target_qty"].iloc[:49] == 0.0).all()
    assert (short_sig["target_qty"].iloc[49:] == -20.0).all()


def test_legacy_vote_breakdown_changes_with_vwap_and_volume():
    base = uptrend_frame()
    sig = LegacyVoteStrategy().generate(base)
    assert parse_votes(sig.iloc[-1]["reason"])["vwap"] == 1

    # close below session VWAP flips only the vwap vote -> score +2, still BUY
    f = uptrend_frame()
    f.loc[f.index[-1], "vwap_session"] = f.loc[f.index[-1], "close"] + 1.0
    sig2 = LegacyVoteStrategy().generate(f)
    votes = parse_votes(sig2.iloc[-1]["reason"])
    assert votes["vwap"] == -1 and votes["trend"] == 1 and votes["vol"] == 1
    assert sig2.iloc[-1]["_score"] == pytest.approx(2.0)
    assert sig2.iloc[-1]["action"] == "BUY"

    # average volume (no spike) removes the volume vote -> score +3
    f = uptrend_frame()
    f.loc[f.index[-1], "volume"] = 100.0
    sig3 = LegacyVoteStrategy().generate(f)
    assert parse_votes(sig3.iloc[-1]["reason"])["vol"] == 0
    assert sig3.iloc[-1]["_score"] == pytest.approx(3.0)
    assert sig3.iloc[-1]["action"] == "BUY"

    # raising the buy threshold above the score suppresses the BUY (max score here is +4)
    strict = LegacyVoteStrategy({"buy_threshold": 5}).generate(uptrend_frame())
    assert strict.iloc[-1]["action"] == "HOLD"
    assert (strict["target_qty"] == 0.0).all()
    assert (LegacyVoteStrategy({"buy_threshold": 6}).generate(uptrend_frame())["action"] == "HOLD").all()


def test_legacy_state_machine_and_position_caps():
    frame = noisy_frame()
    sig = LegacyVoteStrategy({"order_shares": 17, "max_position_shares": 25}).generate(frame)
    actions = sig["action"].to_numpy()
    targets = sig["target_qty"].to_numpy()
    assert set(actions) == {"BUY", "SELL", "HOLD"}
    assert set(np.unique(targets)) == {0.0, 17.0}
    # long/flat state machine: BUY -> +order_shares, SELL -> 0, HOLD -> unchanged
    cur = 0.0
    for i in range(len(sig)):
        if not np.isfinite(sig["_score"].iloc[i]):
            assert actions[i] == "HOLD" and targets[i] == 0.0
            continue
        if actions[i] == "BUY":
            cur = 17.0
        elif actions[i] == "SELL":
            cur = 0.0
        assert targets[i] == pytest.approx(cur), i
    assert (targets <= 25.0).all()

    # order size is capped by max_position_shares
    capped = LegacyVoteStrategy({"order_shares": 100, "max_position_shares": 25}).generate(frame)
    assert capped["target_qty"].max() == pytest.approx(25.0)

    # allow_short state machine: SELL opens -order_shares when not already short
    short = LegacyVoteStrategy({"order_shares": 17, "allow_short": True}).generate(frame)
    assert short["target_qty"].min() == pytest.approx(-17.0)
    cur = 0.0
    for i in range(len(short)):
        if not np.isfinite(short["_score"].iloc[i]):
            continue
        a = short["action"].iloc[i]
        if a == "BUY":
            cur = 17.0
        elif a == "SELL":
            cur = -17.0
        assert short["target_qty"].iloc[i] == pytest.approx(cur), i


def test_legacy_treats_each_symbol_independently_and_is_causal():
    a = uptrend_frame(90)
    b = downtrend_frame(90).assign(symbol="BBB")
    single_a = LegacyVoteStrategy().generate(a)
    single_b = LegacyVoteStrategy().generate(b)
    # interleave the two symbols by timestamp exactly like the feature frame
    mixed = pd.concat([a, b], ignore_index=True).sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
    both = LegacyVoteStrategy().generate(mixed)
    for sym, ref in (("AAA", single_a), ("BBB", single_b)):
        got = both[both["symbol"] == sym].reset_index(drop=True)
        for col in ("session_date", "target_qty", "action", "strength", "reason", "price"):
            if col == "price":
                assert np.allclose(got[col], ref[col])
            else:
                assert list(got[col]) == list(ref[col]), (sym, col)

    frame = noisy_frame()
    full = LegacyVoteStrategy().generate(frame)
    n = 150
    part = LegacyVoteStrategy().generate(frame.iloc[:n].reset_index(drop=True))
    for col in ("target_qty", "action", "strength", "reason"):
        assert list(part[col]) == list(full[col].iloc[:n]), col


# ------------------------------------------------------------------ buy_and_hold
def test_buy_and_hold_equal_weight_targets_from_raw_close():
    a = make_frame([100.0, 101.0, 102.0], symbol="AAA")
    b = make_frame([50.0, 51.0, 52.0], symbol="BBB")
    frame = pd.concat([a, b], ignore_index=True).sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
    st = BuyAndHoldStrategy({"starting_cash": 100_000.0, "allocation_pct": 0.95}, cfg=None)
    sig = st.generate(frame)
    assert len(sig) == len(frame)
    # equal notional: 47,500 per symbol at each symbol's first raw close
    assert sig.iloc[0]["symbol"] == "AAA" and sig.iloc[0]["target_qty"] == 475.0
    assert sig.iloc[0]["action"] == "BUY" and sig.iloc[0]["strength"] == 1.0
    assert sig.iloc[0]["price"] == pytest.approx(100.0)
    assert sig.iloc[1]["symbol"] == "BBB" and sig.iloc[1]["target_qty"] == 950.0
    assert sig.iloc[1]["action"] == "BUY" and sig.iloc[1]["price"] == pytest.approx(50.0)
    # held for the rest of the sample
    after = sig[sig["ts_utc"] > sig["ts_utc"].iloc[0]]
    assert after["target_qty"].tolist() == [950.0 if s == "BBB" else 475.0 for s in after["symbol"]]
    assert (after["action"] == "HOLD").all()

    # restricting symbols invests the full allocation in the remaining symbol
    only = BuyAndHoldStrategy(
        {"starting_cash": 100_000.0, "allocation_pct": 0.95, "symbols": ["AAA"]}, cfg=None
    ).generate(frame)
    aaa = only[only["symbol"] == "AAA"]
    assert aaa["target_qty"].iloc[0] == 950.0
    assert (only[only["symbol"] == "BBB"]["target_qty"] == 0.0).all()
    assert (only[only["symbol"] == "BBB"]["action"] == "HOLD").all()

    # default cash comes from strategies.capital.starting_cash when not overridden
    cfg = {"strategies": {"capital": {"starting_cash": 50_000.0}, "buy_and_hold": {"allocation_pct": 0.5}}}
    from_cfg = BuyAndHoldStrategy(cfg=cfg).generate(frame[frame["symbol"] == "AAA"])
    assert from_cfg["target_qty"].iloc[0] == pytest.approx(250.0)  # 25,000 / 100


# --------------------------------------------------------------------- sma_cross
def test_sma_cross_trades_on_trend_reversal_and_respects_caps():
    n = 140
    close = np.concatenate([100.0 + 0.5 * np.arange(70), 135.0 - 0.6 * np.arange(70)])
    frame = make_frame(close)
    st = SmaCrossStrategy({"sma_fast": 20, "sma_slow": 50, "order_shares": 20, "max_position_shares": 20}, cfg=None)
    sig = st.generate(frame)
    assert (sig["target_qty"].iloc[:49] == 0.0).all()
    assert (sig["action"].iloc[:49] == "HOLD").all()
    # once slow SMA is available in the uptrend, go long 20 shares
    assert sig["target_qty"].iloc[49] == 20.0
    assert sig["action"].iloc[49] == "BUY"
    assert "sma20>sma50" in sig["reason"].iloc[49]
    assert (sig["target_qty"].iloc[49:81] == 20.0).all()
    # at the end of the sustained decline the target is flat again
    assert sig["target_qty"].iloc[-1] == 0.0
    sells = sig[sig["action"] == "SELL"]
    assert len(sells) == 1
    assert sells.index[0] > 49 and "flat" in sells["reason"].iloc[0]
    assert sells["target_qty"].iloc[0] == 0.0
    # target changes only on BUY/SELL rows
    changed = sig["target_qty"].diff().fillna(sig["target_qty"]) != 0.0
    assert set(sig.loc[changed, "action"]) <= {"BUY", "SELL"}
    assert (sig["target_qty"] <= 20.0).all()

    # order size is capped by max_position_shares and can be configured
    capped = SmaCrossStrategy({"sma_fast": 10, "sma_slow": 20, "order_shares": 100, "max_position_shares": 30},
                              cfg=None).generate(frame)
    assert capped["target_qty"].max() == pytest.approx(30.0)
    small = SmaCrossStrategy({"sma_fast": 10, "sma_slow": 20, "order_shares": 5}, cfg=None).generate(frame)
    assert small["target_qty"].max() == pytest.approx(5.0)
    # price column shows the raw execution close
    assert sig["price"].iloc[50] == pytest.approx(close[50])
