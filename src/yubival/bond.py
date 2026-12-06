"""Bond term sheet, coupon schedule and cash-flow generation."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from .conventions import (
    ALLOWED_FREQUENCIES,
    RATING_NOTCH,
    DayCount,
    add_months,
    is_month_end,
    year_fraction,
)

FACE = 100.0


class TermSheetError(ValueError):
    """Raised when a term sheet is internally inconsistent."""


@dataclass(frozen=True)
class Bond:
    isin: str
    coupon: float  # annual rate as a decimal, e.g. 0.0825
    issue_date: dt.date
    maturity: dt.date
    frequency: int  # coupons per year; 0 = zero-coupon
    day_count: DayCount
    issuer_id: str = ""
    sector: str = ""
    rating: str = ""
    issue_size_cr: float = 0.0  # issue size in INR crore
    _schedule: tuple[dt.date, ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.isin:
            raise TermSheetError("isin is required")
        if self.frequency not in ALLOWED_FREQUENCIES:
            raise TermSheetError(f"{self.isin}: frequency {self.frequency} not in {ALLOWED_FREQUENCIES}")
        if not (0.0 <= self.coupon <= 0.5):
            raise TermSheetError(f"{self.isin}: coupon {self.coupon} outside [0, 50%]")
        if self.frequency == 0 and self.coupon != 0.0:
            raise TermSheetError(f"{self.isin}: zero-coupon bond must have coupon 0")
        if self.maturity <= self.issue_date:
            raise TermSheetError(f"{self.isin}: maturity must be after issue date")
        if self.rating and self.rating not in RATING_NOTCH:
            raise TermSheetError(f"{self.isin}: unknown rating {self.rating!r}")
        if self.issue_size_cr < 0:
            raise TermSheetError(f"{self.isin}: negative issue size")
        if not isinstance(self.day_count, DayCount):
            object.__setattr__(self, "day_count", DayCount(self.day_count))
        object.__setattr__(self, "_schedule", _build_schedule(self))

    @property
    def schedule(self) -> tuple[dt.date, ...]:
        """Accrual boundaries: issue date, coupon dates ..., maturity."""
        return self._schedule

    def _period(self, k: int) -> tuple[dt.date, dt.date, dt.date, dt.date]:
        """Accrual period k (1-based) and its notional regular reference period."""
        s, e = self._schedule[k - 1], self._schedule[k]
        step = 12 // self.frequency
        ref_start = add_months(e, -step, eom=is_month_end(self.maturity))
        if k == 1 and s != ref_start:  # front stub: reference = notional regular period
            return s, e, ref_start, e
        return s, e, s, e

    def coupon_amount(self, k: int) -> float:
        """Coupon paid at the end of accrual period k, per 100 face."""
        s, e, rs, re_ = self._period(k)
        yf = year_fraction(self.day_count, s, e, ref_start=rs, ref_end=re_, freq=self.frequency)
        return FACE * self.coupon * yf

    def cashflows(self, settle: dt.date) -> list[tuple[dt.date, float]]:
        """Future cash flows strictly after ``settle`` (coupon on settle is already paid)."""
        if settle >= self.maturity:
            return []
        if self.frequency == 0:
            return [(self.maturity, FACE)]
        flows = []
        for k in range(1, len(self._schedule)):
            pay = self._schedule[k]
            if pay > settle:
                amt = self.coupon_amount(k)
                if pay == self.maturity:
                    amt += FACE
                flows.append((pay, amt))
        return flows

    def accrued(self, settle: dt.date) -> float:
        """Accrued interest at ``settle`` per 100 face."""
        if self.frequency == 0 or settle <= self.issue_date or settle >= self.maturity:
            return 0.0
        for k in range(1, len(self._schedule)):
            s, e = self._schedule[k - 1], self._schedule[k]
            if s <= settle < e:
                _, _, rs, re_ = self._period(k)
                yf = year_fraction(self.day_count, s, settle, ref_start=rs, ref_end=re_, freq=self.frequency)
                return FACE * self.coupon * yf
        return 0.0


def _build_schedule(b: Bond) -> tuple[dt.date, ...]:
    """Generate the schedule backward from maturity (short front stub if irregular)."""
    if b.frequency == 0:
        return (b.issue_date, b.maturity)
    step = 12 // b.frequency
    eom = is_month_end(b.maturity)
    dates = [b.maturity]
    n = 1
    while True:
        d = add_months(b.maturity, -step * n, eom=eom)
        if d <= b.issue_date:
            break
        dates.append(d)
        n += 1
    dates.append(b.issue_date)
    return tuple(reversed(dates))
