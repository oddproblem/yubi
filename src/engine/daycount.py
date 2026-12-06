"""
Day-count conventions, cash-flow schedule generation, and clean/dirty
price conversion for fixed-income instruments.

Deterministic by construction: every function here is a pure function
of its inputs (no randomness, no hidden state), so results are bit-for-bit
reproducible given the same term sheet.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import List


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"          # ACT/365 Fixed
    THIRTY_360 = "30/360"        # ISDA 30/360 Bond Basis
    THIRTY_360_US = "30/360 US"  # 30/360 US (SIA), with end-of-February rule


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def year_fraction(start: date, end: date, convention: DayCount) -> float:
    """Return the day-count fraction between two dates under `convention`."""
    if end < start:
        raise ValueError("end date must not precede start date")

    if convention == DayCount.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCount.ACT_365:
        return (end - start).days / 365.0

    if convention in (DayCount.THIRTY_360, DayCount.THIRTY_360_US):
        d1, d2 = start.day, end.day
        m1, m2 = start.month, end.month
        y1, y2 = start.year, end.year
        if convention == DayCount.THIRTY_360_US:
            # SIA end-of-February rule, applied before the day-31 rules.
            if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
                d2 = 30
            if _is_last_day_of_feb(start):
                d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        d1 = min(d1, 30)
        return ((y2 - y1) * 360 + (m2 - m1) * 30 + (d2 - d1)) / 360.0

    raise ValueError(f"unsupported convention: {convention}")


@dataclass(frozen=True)
class CashFlow:
    date: date
    amount: float
    is_principal: bool = False


@dataclass(frozen=True)
class BondTermSheet:
    face_value: float
    coupon_rate: float          # annual coupon rate, e.g. 0.065
    coupons_per_year: int       # payment frequency
    issue_date: date
    maturity_date: date
    day_count: DayCount = DayCount.THIRTY_360


def _add_months(d: date, months: int) -> date:
    month = d.month - 1 + months
    year = d.year + month // 12
    month = month % 12 + 1
    # clamp to the last valid day of the target month (29 Feb in leap years)
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


@dataclass(frozen=True)
class CouponPeriod:
    accrual_start: date   # issue date for the first period, else previous coupon date
    regular_start: date   # where a full-length period would have started
    end: date             # coupon payment date


def coupon_periods(sheet: BondTermSheet) -> List[CouponPeriod]:
    """Coupon periods, generated backwards from maturity.

    Every date is offset from maturity itself (not from the previous date),
    so a month-end maturity keeps its day: 31 Aug -> 28/29 Feb -> 31 Aug.
    When issuance does not fall on a regular coupon date, the first period
    is a short stub: it accrues from the issue date, while `regular_start`
    records where a full period would have begun (needed to prorate it).
    """
    if sheet.maturity_date <= sheet.issue_date:
        raise ValueError("maturity_date must be after issue_date")
    if isinstance(sheet.coupons_per_year, bool) or not isinstance(sheet.coupons_per_year, int):
        raise ValueError("coupons_per_year must be an integer")
    if sheet.coupons_per_year <= 0:
        raise ValueError("coupons_per_year must be positive")
    step_months = 12 // sheet.coupons_per_year
    if step_months * sheet.coupons_per_year != 12:
        raise ValueError("coupons_per_year must evenly divide 12")

    ends: List[date] = [sheet.maturity_date]
    k = 1
    while True:
        prev = _add_months(sheet.maturity_date, -k * step_months)
        if prev <= sheet.issue_date:
            first_regular_start = prev
            break
        ends.append(prev)
        k += 1
    ends.reverse()

    periods = []
    for i, end in enumerate(ends):
        regular_start = first_regular_start if i == 0 else ends[i - 1]
        accrual_start = sheet.issue_date if i == 0 else ends[i - 1]
        periods.append(CouponPeriod(accrual_start, regular_start, end))
    return periods


def _period_fraction(period: CouponPeriod, upto: date, convention: DayCount) -> float:
    """Share of a full regular coupon earned from accrual_start to `upto`."""
    full = year_fraction(period.regular_start, period.end, convention)
    if full <= 0:
        return 0.0
    return min(year_fraction(period.accrual_start, upto, convention) / full, 1.0)


def generate_cashflow_schedule(sheet: BondTermSheet) -> List[CashFlow]:
    """Build the full coupon + principal cash-flow schedule for a bond.

    The final coupon date is always exactly maturity. A short first period
    (issuance between regular coupon dates) pays a prorated coupon: the full
    coupon times the accrued share of a regular period, under the bond's
    day-count convention. Regular periods pay exactly the full coupon.
    """
    coupon_amount = sheet.face_value * sheet.coupon_rate / sheet.coupons_per_year
    periods = coupon_periods(sheet)
    flows: List[CashFlow] = []
    for i, period in enumerate(periods):
        is_last = i == len(periods) - 1
        share = 1.0 if period.accrual_start == period.regular_start else             _period_fraction(period, period.end, sheet.day_count)
        amt = coupon_amount * share + (sheet.face_value if is_last else 0.0)
        flows.append(CashFlow(date=period.end, amount=amt, is_principal=is_last))
    return flows


def accrued_interest(sheet: BondTermSheet, settlement: date) -> float:
    """Accrued interest since the last coupon date, as of `settlement`.

    Zero on a coupon date (that coupon has just been paid). In a short first
    period it accrues at the regular rate, so at the first coupon date it
    equals the prorated stub coupon. Settlement must fall in
    [issue_date, maturity_date).
    """
    if not (sheet.issue_date <= settlement < sheet.maturity_date):
        raise ValueError("settlement must be on or after issue_date and before maturity_date")
    coupon_amount = sheet.face_value * sheet.coupon_rate / sheet.coupons_per_year
    for period in coupon_periods(sheet):
        if period.accrual_start <= settlement < period.end:
            return coupon_amount * _period_fraction(period, settlement, sheet.day_count)
    raise AssertionError("unreachable: settlement lies inside the bond's life")


def discount_cashflows(flows: List[CashFlow], settlement: date, yield_rate: float,
                        day_count: DayCount, compounding_per_year: int = 2) -> float:
    """Present value (dirty price) of a cash-flow stream at a flat yield."""
    pv = 0.0
    for cf in flows:
        if cf.date <= settlement:
            continue
        t = year_fraction(settlement, cf.date, day_count)
        discount = (1 + yield_rate / compounding_per_year) ** (-compounding_per_year * t)
        pv += cf.amount * discount
    return pv


def clean_price(dirty_price: float, sheet: BondTermSheet, settlement: date) -> float:
    return dirty_price - accrued_interest(sheet, settlement)
