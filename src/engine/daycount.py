"""
Day-count conventions, cash-flow schedule generation, and clean/dirty
price conversion for fixed-income instruments.

Deterministic by construction: every function here is a pure function
of its inputs (no randomness, no hidden state), so results are bit-for-bit
reproducible given the same term sheet.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import List


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"
    THIRTY_360 = "30/360"


def year_fraction(start: date, end: date, convention: DayCount) -> float:
    """Return the day-count fraction between two dates under `convention`."""
    if end < start:
        raise ValueError("end date must not precede start date")

    if convention == DayCount.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCount.ACT_365:
        return (end - start).days / 365.0

    if convention == DayCount.THIRTY_360:
        d1, d2 = start.day, end.day
        m1, m2 = start.month, end.month
        y1, y2 = start.year, end.year
        d1 = min(d1, 30)
        if d1 == 30:
            d2 = min(d2, 30)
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
    # clamp day to the valid range for the resulting month
    for day in (d.day, 28, 29, 30, 31):
        try:
            return date(year, month, day)
        except ValueError:
            continue
    raise ValueError("unreachable")


def generate_cashflow_schedule(sheet: BondTermSheet) -> List[CashFlow]:
    """Build the full coupon + principal cash-flow schedule for a bond.

    Schedule is generated backwards from maturity in fixed period steps so
    that the final coupon date always lands exactly on maturity, regardless
    of the (possibly irregular) first period from issuance.
    """
    if sheet.coupons_per_year <= 0:
        raise ValueError("coupons_per_year must be positive")

    step_months = 12 // sheet.coupons_per_year
    if step_months * sheet.coupons_per_year != 12:
        raise ValueError("coupons_per_year must evenly divide 12")

    dates: List[date] = [sheet.maturity_date]
    cursor = sheet.maturity_date
    while True:
        prev = _add_months(cursor, -step_months)
        if prev <= sheet.issue_date:
            break
        dates.append(prev)
        cursor = prev
    dates.reverse()

    coupon_amount = sheet.face_value * sheet.coupon_rate / sheet.coupons_per_year
    flows: List[CashFlow] = []
    for i, d in enumerate(dates):
        is_last = i == len(dates) - 1
        amt = coupon_amount + (sheet.face_value if is_last else 0.0)
        flows.append(CashFlow(date=d, amount=amt, is_principal=is_last))
    return flows


def accrued_interest(sheet: BondTermSheet, settlement: date) -> float:
    """Accrued interest since the last coupon date, as of `settlement`."""
    schedule = generate_cashflow_schedule(sheet)
    coupon_dates = [sheet.issue_date] + [cf.date for cf in schedule]
    prev_date = coupon_dates[0]
    next_date = coupon_dates[-1]
    for i in range(len(coupon_dates) - 1):
        if coupon_dates[i] <= settlement <= coupon_dates[i + 1]:
            prev_date, next_date = coupon_dates[i], coupon_dates[i + 1]
            break
    period_frac = year_fraction(prev_date, settlement, sheet.day_count)
    full_period_frac = year_fraction(prev_date, next_date, sheet.day_count)
    coupon_amount = sheet.face_value * sheet.coupon_rate / sheet.coupons_per_year
    if full_period_frac <= 0:
        return 0.0
    return coupon_amount * min(period_frac / full_period_frac, 1.0)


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
