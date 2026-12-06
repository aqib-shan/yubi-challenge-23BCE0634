import datetime as dt

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubival.bond import Bond
from yubival.conventions import DayCount
from yubival.curve import NSSCurve
from yubival.pricing import CashflowMatrix, clean_from_spread, dirty_from_spread, spread_duration, spread_from_dirty

VD = dt.date(2026, 12, 4)
CURVE = NSSCurve(0.068, -0.01, -0.012, 0.006, 1.4, 8.0)


def flat(r):
    return NSSCurve(r, 0.0, 0.0, 0.0, 1.0, 1.0)


bond_st = st.builds(
    lambda c, y, m, f, dc: Bond(isin="H", coupon=0.0 if f == 0 else c, issue_date=dt.date(2020, 1, 10),
                                maturity=dt.date(2027 + y, m, 15), frequency=f, day_count=dc),
    st.floats(0.0, 0.15), st.integers(0, 25), st.integers(1, 12), st.sampled_from([0, 1, 2, 4, 12]),
    st.sampled_from(list(DayCount)),
)


def test_zero_coupon_closed_form():
    z = Bond(isin="Z", coupon=0.0, issue_date=dt.date(2024, 1, 1), maturity=dt.date(2031, 12, 4), frequency=0,
             day_count=DayCount.ACT_365F)
    cf = CashflowMatrix.build([z], VD)
    t = (z.maturity - VD).days / 365.0
    assert dirty_from_spread(cf, flat(0.07), np.array([0.015]))[0] == pytest.approx(100 * np.exp(-0.085 * t), rel=1e-12)


def test_vectorised_matches_scalar_reference(small_market):
    bonds = [b for b in small_market.bonds if b.maturity > VD][:200]
    cf = CashflowMatrix.build(bonds, VD)
    s = np.linspace(0.002, 0.05, len(bonds))
    vec = clean_from_spread(cf, CURVE, s)
    ref = []
    for b, si in zip(bonds, s):
        tot = sum(a * np.exp(-(CURVE.zero((d - VD).days / 365) + si) * (d - VD).days / 365) for d, a in b.cashflows(VD))
        ref.append(tot - b.accrued(VD))
    np.testing.assert_allclose(vec, ref, rtol=0, atol=1e-10)  # exact numerical parity


@settings(max_examples=150, deadline=None)
@given(bond_st, st.floats(-0.02, 0.30))
def test_spread_price_roundtrip(b, s):
    cf = CashflowMatrix.build([b], VD)
    dirty = dirty_from_spread(cf, CURVE, np.array([s]))
    back = spread_from_dirty(cf, CURVE, dirty)
    assert abs(back[0] - s) < 1e-9


@settings(max_examples=150, deadline=None)
@given(bond_st, st.floats(-0.02, 0.30), st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_in_spread(b, s, ds):
    cf = CashflowMatrix.build([b], VD)
    p = clean_from_spread(cf, CURVE, np.array([s, s + ds]))
    assert p[1] < p[0]


def test_spread_duration_matches_numeric_derivative(small_market):
    bonds = [b for b in small_market.bonds if b.maturity > VD][:50]
    cf = CashflowMatrix.build(bonds, VD)
    s = np.full(len(bonds), 0.02)
    h = 1e-6
    P = dirty_from_spread(cf, CURVE, s)
    num = -(dirty_from_spread(cf, CURVE, s + h) - dirty_from_spread(cf, CURVE, s - h)) / (2 * h) / P
    np.testing.assert_allclose(spread_duration(cf, CURVE, s), num, rtol=1e-6)


def test_unattainable_prices_return_nan_not_garbage():
    b = Bond(isin="B", coupon=0.08, issue_date=dt.date(2024, 1, 1), maturity=dt.date(2030, 1, 1), frequency=2,
             day_count=DayCount.THIRTY_360)
    m = Bond(isin="M", coupon=0.08, issue_date=dt.date(2020, 1, 1), maturity=dt.date(2025, 1, 1), frequency=2,
             day_count=DayCount.THIRTY_360)  # matured
    cf = CashflowMatrix.build([b, b, b, b, m], VD)
    out = spread_from_dirty(cf, CURVE, np.array([1e6, -5.0, np.nan, 0.0, 100.0]))
    assert np.isnan(out).all()
