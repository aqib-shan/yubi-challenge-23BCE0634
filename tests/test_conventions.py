import datetime as dt

import pytest

from yubival.conventions import DayCount, add_months, days_30_360, is_month_end, year_fraction

D = dt.date


@pytest.mark.parametrize("d1,d2,days", [
    (D(2007, 1, 31), D(2007, 2, 28), 28),   # D1=31 -> 30
    (D(2007, 1, 30), D(2007, 3, 31), 60),   # D2=31 and D1>=30 -> 30
    (D(2007, 2, 28), D(2007, 3, 31), 33),   # D2=31 kept because D1<30 (bond basis)
    (D(2006, 8, 31), D(2007, 2, 28), 178),
    (D(2024, 2, 29), D(2024, 8, 29), 180),
])
def test_30_360_bond_basis(d1, d2, days):
    assert days_30_360(d1, d2) == days


def test_act_conventions():
    assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == pytest.approx(366 / 365)
    assert year_fraction(DayCount.ACT_360, D(2024, 1, 1), D(2024, 7, 1)) == pytest.approx(182 / 360)


def test_act_act_icma_regular_and_reversed():
    yf = year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 15), D(2024, 4, 15),
                       ref_start=D(2024, 1, 15), ref_end=D(2024, 7, 15), freq=2)
    assert yf == pytest.approx(91 / (2 * 182))
    # a full regular period is exactly 1/freq regardless of its length in days
    full = year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 15), D(2024, 7, 15),
                         ref_start=D(2024, 1, 15), ref_end=D(2024, 7, 15), freq=2)
    assert full == pytest.approx(0.5)
    assert year_fraction(DayCount.ACT_365F, D(2025, 1, 1), D(2024, 1, 1)) == pytest.approx(-366 / 365)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 1), D(2024, 2, 1))


def test_add_months_clamps_and_eom():
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2023, 1, 31), 1) == D(2023, 2, 28)
    assert add_months(D(2024, 2, 29), -12) == D(2023, 2, 28)
    assert add_months(D(2024, 2, 29), 1, eom=True) == D(2024, 3, 31)
    assert is_month_end(D(2024, 2, 29)) and not is_month_end(D(2023, 2, 27))
