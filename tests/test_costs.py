"""Tests for the transaction-cost model (Phase 2)."""

from __future__ import annotations

import math

import pytest

from etf_system.costs import BUY, SELL, CostModel, CostEstimate


def _model(**cost_sections) -> CostModel:
    return CostModel({"costs": cost_sections} if cost_sections else None)


# ------------------------------------------------------------------ commissions
def test_commission_per_share_with_minimum_and_cap():
    m = CostModel()
    # 20 sh * $0.0035 = $0.07 -> minimum $0.35
    assert m.commission(20, 100.0, BUY) == pytest.approx(0.35)
    # 200 sh * $0.0035 = $0.70
    assert m.commission(200, 100.0, BUY) == pytest.approx(0.70)
    # 2000 sh * $0.0035 = $7.00
    assert m.commission(2000, 100.0, SELL) == pytest.approx(7.00)
    # zero qty / invalid price -> 0
    assert m.commission(0, 100.0, BUY) == 0.0
    assert m.commission(100, 0.0, BUY) == 0.0

    # max_pct_notional cap binds: 1% of 100 sh * $1 = $1, configured cap 0.1%
    m2 = CostModel({"costs": {"commission": {"mode": "per_share", "per_share": 0.05, "min_per_order": 0.0,
                                             "max_pct_notional": 0.001}}})
    # uncapped 100 * 0.05 = 5.0, capped at 0.001 * 100 * 1.0 = 0.1
    assert m2.commission(100, 1.0, BUY) == pytest.approx(0.1)


def test_commission_modes():
    zero = CostModel({"costs": {"commission": {"mode": "zero"}}})
    assert zero.commission(1000, 100.0, BUY) == 0.0

    per_order = CostModel({"costs": {"commission": {"mode": "per_order", "per_order": 1.0, "min_per_order": 2.0}}})
    assert per_order.commission(1000, 100.0, BUY) == pytest.approx(2.0)
    assert per_order.commission(10, 100.0, BUY) == pytest.approx(2.0)

    with pytest.raises(ValueError):
        CostModel({"costs": {"commission": {"mode": "mystery"}}}).commission(10, 100.0, BUY)


def test_regulatory_fees_sell_only_with_taf_cap():
    m = CostModel()
    assert m.regulatory_fees(1000, 100.0, BUY) == 0.0
    # Sell 100 @ $200 = $20,000: SEC 0.0000278*20000 + TAF min(0.0166, 8.30)
    sell = m.regulatory_fees(100, 200.0, SELL)
    assert sell == pytest.approx(0.0000278 * 20_000 + 0.000166 * 100)
    # TAF cap at $8.30 for huge share counts
    huge = m.regulatory_fees(100_000, 50.0, SELL)
    assert huge == pytest.approx(0.0000278 * 5_000_000 + 8.30)

    # CAT fee applies to both sides when configured
    m2 = CostModel({"costs": {"regulatory": {"cat_fee_per_share": 0.0001, "sec_fee_rate": 0.0,
                                             "finra_taf_per_share": 0.0}}})
    assert m2.regulatory_fees(500, 10.0, BUY) == pytest.approx(0.05)
    assert m2.regulatory_fees(500, 10.0, SELL) == pytest.approx(0.05)


# --------------------------------------------------------------------- spread
def test_estimate_buy_crosses_spread_and_is_worse_for_taker():
    m = CostModel()
    est = m.estimate(100, BUY, reference_price=100.0, bid=99.99, ask=100.01, adv=1_000_000,
                     sigma_daily=0.01, bar_range_pct=0.002)
    assert isinstance(est, CostEstimate)
    assert est.qty == 100.0 and not est.was_capped
    assert est.mid == pytest.approx(100.0)
    assert est.touch == pytest.approx(100.01)
    # execution price = ask + slippage + impact (buy pays up)
    assert est.execution_price > 100.01 > est.mid
    assert est.spread_cost == pytest.approx(100 * (100.01 - 100.0))
    assert est.slippage_cost > 0.0 and est.impact_cost > 0.0
    # implicit cost equals the price concession vs mid
    assert est.implicit_cost == pytest.approx(100 * (est.execution_price - est.mid), rel=1e-9)
    assert est.commission == pytest.approx(0.35)
    assert est.regulatory_fees == 0.0
    assert est.total_cost == pytest.approx(est.commission + est.regulatory_fees + est.implicit_cost)
    assert est.total_bps == pytest.approx(est.total_cost / (100 * est.mid) * 1e4)


def test_estimate_sell_hits_bid_and_pays_regulatory_fees():
    m = CostModel()
    est = m.estimate(100, SELL, reference_price=100.0, bid=99.99, ask=100.01, adv=1_000_000,
                     sigma_daily=0.01, bar_range_pct=0.002)
    assert est.touch == pytest.approx(99.99)
    assert est.execution_price < 99.99 < est.mid
    assert est.spread_cost == pytest.approx(100 * (100.0 - 99.99))
    assert est.regulatory_fees > 0.0
    assert est.implicit_cost == pytest.approx(100 * (est.mid - est.execution_price), rel=1e-9)


def test_estimate_falls_back_to_config_spread_without_quotes():
    m = CostModel({"costs": {"spread": {"use_quote_spread": True, "fallback_spread_bps": 2.0},
                             "slippage": {"base_bps": 0.0, "volatility_coef": 0.0},
                             "impact": {"model": "none"}}})
    # no impact, no slippage: buy at ref + half fallback spread (2 bps / 2 = 1 bp = $0.01)
    est = m.estimate(10, BUY, reference_price=100.0, bid=None, ask=None, adv=None)
    assert est.mid == pytest.approx(100.0)
    assert est.touch == pytest.approx(100.01)
    assert est.execution_price == pytest.approx(est.touch)
    assert est.spread_cost == pytest.approx(10 * 0.01)

    sell = m.estimate(10, SELL, reference_price=100.0, bid=float("nan"), ask=float("nan"), adv=None)
    assert sell.touch == pytest.approx(99.99)
    assert sell.execution_price == pytest.approx(99.99)

    # fallback spread can be disabled -> configured touch is used even with quotes
    m2 = CostModel({"costs": {"spread": {"use_quote_spread": False, "fallback_spread_bps": 2.0},
                              "slippage": {"base_bps": 0.0, "volatility_coef": 0.0},
                              "impact": {"model": "none"}}})
    est2 = m2.estimate(10, BUY, reference_price=100.0, bid=99.99, ask=100.01, adv=None)
    assert est2.mid == pytest.approx(100.0)
    assert est2.execution_price == pytest.approx(100.01)

    # with quotes enabled the quoted ask/bid is crossed instead
    m3 = CostModel({"costs": {"spread": {"use_quote_spread": True, "fallback_spread_bps": 50.0},
                              "slippage": {"base_bps": 0.0, "volatility_coef": 0.0},
                              "impact": {"model": "none"}},
                    "commission": {"mode": "zero"}})
    est3 = m3.estimate(10, BUY, reference_price=100.0, bid=99.99, ask=100.02, adv=None)
    assert est3.mid == pytest.approx(100.005)
    assert est3.execution_price == pytest.approx(100.02)


# --------------------------------------------------------------------- impact
def test_square_root_impact_formula_and_scaling():
    m = CostModel()  # coefficient 0.7, sigma floor 0.002
    q, adv = 10_000, 1_000_000
    expected = 0.7 * 0.01 * math.sqrt(q / adv) * 1e4
    assert m.impact_bps(q, adv, 0.01) == pytest.approx(expected)
    # sigma below the floor uses the floor
    assert m.impact_bps(q, adv, 0.0) == pytest.approx(0.7 * 0.002 * math.sqrt(q / adv) * 1e4)
    # sqrt scaling in qty and 1/sqrt scaling in ADV
    assert m.impact_bps(4 * q, adv, 0.01) == pytest.approx(2 * expected)
    assert m.impact_bps(q, 4 * adv, 0.01) == pytest.approx(0.5 * expected)
    # no impact model or no liquidity data
    assert m.impact_bps(q, None, 0.01) == 0.0
    off = CostModel({"costs": {"impact": {"model": "none"}}})
    assert off.impact_bps(q, adv, 0.01) == 0.0
    with pytest.raises(ValueError):
        m.impact_bps(q, 0.0, 0.01)
    with pytest.raises(ValueError):
        m.estimate(10, BUY, reference_price=100.0, adv=0.0, cap=False)


def test_slippage_bps_is_base_plus_range_term():
    m = CostModel()  # base 0.2 bps, coef 0.05, range 0.01 (1%) -> +0.05*1 = 0.25 bps
    assert m.slippage_bps(0.0) == pytest.approx(0.2)
    assert m.slippage_bps(0.01) == pytest.approx(0.25)
    assert m.slippage_bps(-1.0) == pytest.approx(0.2)  # negative range clamped to 0


# -------------------------------------------------------------- participation cap
def test_participation_cap_lot_rounding_and_zero_cap():
    cfg = {"costs": {"limits": {"max_participation_pct_adv": 0.01, "lot_size": 10},
                     "impact": {"model": "none"}, "slippage": {"base_bps": 0.0, "volatility_coef": 0.0}}}
    m = CostModel(cfg)
    # 1% of 10,000 = 100 shares -> cap above request leaves 55 -> lot-rounded down to 50
    est = m.estimate(55, BUY, reference_price=100.0, adv=10_000, cap=True)
    assert est.qty == 50.0 and est.was_capped  # lot rounding reduced the requested size
    # an exact lot multiple below the cap is passed through unchanged
    exact = m.estimate(40, BUY, reference_price=100.0, adv=10_000, cap=True)
    assert exact.qty == 40.0 and not exact.was_capped
    # request 500 capped to 100
    capped = m.estimate(500, BUY, reference_price=100.0, adv=10_000, cap=True)
    assert capped.qty == 100.0 and capped.was_capped
    assert capped.requested_qty == 500.0
    # cap of 105 with lot 10 -> 100
    assert m.cap_qty(500, 10_500) == 100.0
    # cap disabled: no participation limit, lot-rounded only
    uncapped = m.estimate(500, BUY, reference_price=100.0, adv=10_000, cap=False)
    assert uncapped.qty == 500.0
    # ADV 0 with cap -> zero fill, zero cost (never negative)
    zero = m.estimate(500, BUY, reference_price=100.0, adv=0.0, cap=True)
    assert zero.qty == 0.0 and zero.capped_to_zero and zero.total_cost == 0.0
    # ADV None with cap -> lot-rounded request
    assert m.estimate(57, BUY, reference_price=100.0, adv=None, cap=True).qty == 50.0
    assert m.cap_qty(100, None) == 0.0


def test_borrow_cost_accrual():
    m = CostModel()  # 3% annual default
    # 100 sh * $100 over 390 one-minute bars = one session = 3%/252 of $10,000
    assert m.borrow_cost(100, 100.0, bars=390) == pytest.approx(10_000 * 0.03 / 252)
    assert m.borrow_cost(100, 100.0, bars=0) == 0.0
    assert m.borrow_cost(-100, 100.0, bars=390) == pytest.approx(10_000 * 0.03 / 252)


# ---------------------------------------------------------- maker vs taker / round trip
def test_maker_is_cheaper_than_taker_and_round_trip_is_positive():
    m = CostModel()
    kwargs = dict(reference_price=100.0, bid=99.99, ask=100.01, adv=1_000_000, sigma_daily=0.01)
    taker = m.estimate(100, BUY, liquidity="taker", **kwargs)
    maker = m.estimate(100, BUY, liquidity="maker", **kwargs)
    assert maker.execution_price == pytest.approx(100.01 * (1 + 0.3e-4))
    assert maker.spread_cost == 0.0 and maker.impact_cost == 0.0
    assert maker.total_cost < taker.total_cost
    assert m.passive_fill_probability() == pytest.approx(0.45)

    rt = m.round_trip_bps(100, reference_price=100.0, bid=99.99, ask=100.01, adv=1_000_000, sigma_daily=0.01)
    one_way = taker.total_bps
    assert rt > one_way  # exit adds its own spread/slippage/fees
    sell_bps = m.sell_cost_bps(100, reference_price=100.0, bid=99.99, ask=100.01, adv=1_000_000,
                               sigma_daily=0.01)
    assert sell_bps > 0.0
    assert rt == pytest.approx(one_way + sell_bps, rel=1e-9)


def test_estimate_validation_and_slippage_multiplier_effect():
    m = CostModel()
    with pytest.raises(ValueError):
        m.estimate(10, 7, reference_price=100.0)
    with pytest.raises(ValueError):
        m.estimate(10, BUY, reference_price=0.0)
    with pytest.raises(ValueError):
        m.estimate(float("nan"), BUY, reference_price=100.0)

    base = m.estimate(100, BUY, reference_price=100.0, bid=99.99, ask=100.01, adv=1_000_000, sigma_daily=0.01)
    # Higher slippage/impact coefficients raise the execution price and total cost.
    m_slip = CostModel({"costs": {"slippage": {"base_bps": 2.0, "volatility_coef": 0.5},
                                  "impact": {"coefficient": 7.0, "sigma_floor": 0.002, "permanent_share": 0.3}}})
    worse = m_slip.estimate(100, BUY, reference_price=100.0, bid=99.99, ask=100.01, adv=1_000_000, sigma_daily=0.01)
    assert worse.execution_price > base.execution_price
    assert worse.total_cost > base.total_cost
    assert worse.slippage_cost > base.slippage_cost
    assert worse.impact_cost > base.impact_cost
