import datetime as dt

import pytest

from yubival.bond import Bond, TermSheetError
from yubival.conventions import DayCount

D = dt.date


def semi(**kw):
    base = dict(isin="X1", coupon=0.08, issue_date=D(2020, 6, 15), maturity=D(2025, 6, 15), frequency=2,
                day_count=DayCount.THIRTY_360)
    base.update(kw)
    return Bond(**base)


def test_regular_schedule_and_coupons():
    b = semi()
    assert len(b.schedule) == 11 and b.schedule[0] == D(2020, 6, 15) and b.schedule[-1] == D(2025, 6, 15)
    assert all(b.coupon_amount(k) == pytest.approx(4.0) for k in range(1, 11))


def test_front_stub_icma():
    b = Bond(isin="S", coupon=0.09, issue_date=D(2024, 3, 1), maturity=D(2027, 6, 15), frequency=1,
             day_count=DayCount.ACT_ACT_ICMA)
    assert b.schedule[:2] == (D(2024, 3, 1), D(2024, 6, 15))
    # stub accrues over the notional regular period 2023-06-15 .. 2024-06-15 (366 days)
    assert b.coupon_amount(1) == pytest.approx(100 * 0.09 * 106 / 366)
    assert b.coupon_amount(2) == pytest.approx(9.0)


def test_end_of_month_rule():
    b = Bond(isin="E", coupon=0.07, issue_date=D(2023, 8, 31), maturity=D(2026, 2, 28), frequency=2,
             day_count=DayCount.THIRTY_360)
    assert D(2025, 8, 31) in b.schedule and D(2025, 2, 28) in b.schedule


def test_accrued_boundaries_and_paid_coupon_excluded():
    b = semi()
    assert b.accrued(D(2023, 6, 15)) == 0.0  # on a coupon date
    assert b.accrued(D(2023, 12, 14)) == pytest.approx(4.0 * 179 / 180)
    flows = b.cashflows(D(2023, 6, 15))
    assert flows[0][0] == D(2023, 12, 15)  # coupon paid on settle is not a future flow
    assert flows[-1] == (D(2025, 6, 15), pytest.approx(104.0))
    assert b.cashflows(D(2025, 6, 15)) == [] and b.accrued(D(2025, 6, 15)) == 0.0


def test_zero_coupon():
    z = Bond(isin="Z", coupon=0.0, issue_date=D(2024, 1, 1), maturity=D(2029, 1, 1), frequency=0,
             day_count=DayCount.ACT_365F)
    assert z.cashflows(D(2026, 1, 1)) == [(D(2029, 1, 1), 100.0)] and z.accrued(D(2026, 1, 1)) == 0.0


@pytest.mark.parametrize("kw", [
    dict(frequency=3), dict(coupon=-0.01), dict(coupon=0.9), dict(maturity=D(2019, 1, 1)),
    dict(frequency=0), dict(rating="ZZZ"), dict(isin=""),
])
def test_invalid_term_sheets_rejected(kw):
    with pytest.raises(TermSheetError):
        semi(**kw)
