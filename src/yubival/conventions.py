"""Market conventions: day-count fractions, coupon frequencies, rating scale.

All functions are pure and deterministic. Dates are ``datetime.date``.
"""

from __future__ import annotations

import calendar
import datetime as dt
from enum import Enum


class DayCount(str, Enum):
    """Supported day-count conventions.

    ACT_365F      Actual / 365 Fixed (Indian corporate bonds, money market).
    ACT_360       Actual / 360.
    THIRTY_360    30/360 Bond Basis (ISDA 2006 4.16(f)); Indian G-secs.
    ACT_ACT_ICMA  Actual / Actual (ICMA Rule 251), period-based.
    """

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"


ALLOWED_FREQUENCIES = (0, 1, 2, 4, 12)  # 0 = zero-coupon

# Domestic long-term rating scale (CRISIL/ICRA/CARE style), best -> worst.
RATING_SCALE = (
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-",
    "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B+", "B", "B-", "C", "D",
)
RATING_NOTCH = {r: i for i, r in enumerate(RATING_SCALE)}


def is_month_end(d: dt.date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: dt.date, months: int, eom: bool = False) -> dt.date:
    """Shift by calendar months, clamping the day to the target month length.

    With ``eom`` the result is forced to month end (end-of-month rule).
    """
    m0 = d.year * 12 + (d.month - 1) + months
    y, m = divmod(m0, 12)
    m += 1
    last = calendar.monthrange(y, m)[1]
    return dt.date(y, m, last if eom else min(d.day, last))


def days_30_360(d1: dt.date, d2: dt.date) -> int:
    """30/360 Bond Basis day count (ISDA 2006 section 4.16(f))."""
    day1, day2 = d1.day, d2.day
    if day1 == 31:
        day1 = 30
    if day2 == 31 and day1 >= 30:
        day2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)


def year_fraction(
    dc: DayCount,
    start: dt.date,
    end: dt.date,
    *,
    ref_start: dt.date | None = None,
    ref_end: dt.date | None = None,
    freq: int | None = None,
) -> float:
    """Year fraction between ``start`` and ``end`` under ``dc``.

    ACT/ACT-ICMA needs the (notional) regular coupon period ``[ref_start, ref_end]``
    containing the accrual interval and the coupon frequency.
    """
    if end < start:
        return -year_fraction(dc, end, start, ref_start=ref_start, ref_end=ref_end, freq=freq)
    if dc is DayCount.ACT_365F:
        return (end - start).days / 365.0
    if dc is DayCount.ACT_360:
        return (end - start).days / 360.0
    if dc is DayCount.THIRTY_360:
        return days_30_360(start, end) / 360.0
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and a non-zero freq")
        period_days = (ref_end - ref_start).days
        if period_days <= 0:
            raise ValueError("ICMA reference period must have positive length")
        return (end - start).days / (freq * period_days)
    raise ValueError(f"unsupported day count {dc!r}")
