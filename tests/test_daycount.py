"""Unit tests for day-count conventions and cash-flow schedule generation."""
from datetime import date

import pytest

from src.engine.daycount import (
    BondTermSheet, DayCount, accrued_interest, clean_price,
    discount_cashflows, generate_cashflow_schedule, year_fraction,
)


def test_act_360_exact():
    assert year_fraction(date(2026, 1, 1), date(2026, 1, 31), DayCount.ACT_360) == pytest.approx(30 / 360)


def test_act_365_exact():
    assert year_fraction(date(2026, 1, 1), date(2027, 1, 1), DayCount.ACT_365) == pytest.approx(365 / 365)


def test_30_360_full_year():
    assert year_fraction(date(2026, 1, 1), date(2027, 1, 1), DayCount.THIRTY_360) == pytest.approx(1.0)


def test_30_360_month_end_adjustment():
    # 30/360 pins day-31 starts to day 30 before differencing.
    frac = year_fraction(date(2026, 1, 31), date(2026, 2, 28), DayCount.THIRTY_360)
    assert frac == pytest.approx((30 * 1 + (28 - 30)) / 360)


def test_year_fraction_rejects_inverted_dates():
    with pytest.raises(ValueError):
        year_fraction(date(2026, 6, 1), date(2026, 1, 1), DayCount.ACT_365)


def test_schedule_last_coupon_is_exactly_maturity_and_includes_principal():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.06, coupons_per_year=2,
        issue_date=date(2024, 3, 15), maturity_date=date(2029, 3, 15),
        day_count=DayCount.THIRTY_360,
    )
    schedule = generate_cashflow_schedule(sheet)
    assert schedule[-1].date == sheet.maturity_date
    assert schedule[-1].is_principal
    assert schedule[-1].amount == pytest.approx(100.0 + 100.0 * 0.06 / 2)
    assert all(not cf.is_principal for cf in schedule[:-1])


def test_schedule_coupon_count_matches_tenor_and_frequency():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.05, coupons_per_year=4,
        issue_date=date(2024, 1, 1), maturity_date=date(2027, 1, 1),
        day_count=DayCount.ACT_365,
    )
    schedule = generate_cashflow_schedule(sheet)
    assert len(schedule) == 3 * 4  # 3-year tenor, quarterly


def test_schedule_rejects_frequency_not_dividing_twelve():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.05, coupons_per_year=5,
        issue_date=date(2024, 1, 1), maturity_date=date(2027, 1, 1),
    )
    with pytest.raises(ValueError):
        generate_cashflow_schedule(sheet)


def test_accrued_interest_zero_at_coupon_date_and_grows_within_period():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.06, coupons_per_year=2,
        issue_date=date(2024, 3, 15), maturity_date=date(2029, 3, 15),
        day_count=DayCount.THIRTY_360,
    )
    ai_at_start = accrued_interest(sheet, date(2024, 3, 15))
    ai_mid_period = accrued_interest(sheet, date(2024, 6, 15))
    assert ai_at_start == pytest.approx(0.0, abs=1e-6)
    assert ai_mid_period > ai_at_start


def test_discounting_at_zero_yield_equals_sum_of_cashflows():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.0, coupons_per_year=1,
        issue_date=date(2024, 1, 1), maturity_date=date(2027, 1, 1),
        day_count=DayCount.ACT_365,
    )
    schedule = generate_cashflow_schedule(sheet)
    pv = discount_cashflows(schedule, date(2024, 1, 1), yield_rate=0.0,
                             day_count=DayCount.ACT_365)
    assert pv == pytest.approx(sum(cf.amount for cf in schedule), rel=1e-6)


def test_clean_price_strips_accrued_interest():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.06, coupons_per_year=2,
        issue_date=date(2024, 3, 15), maturity_date=date(2029, 3, 15),
        day_count=DayCount.THIRTY_360,
    )
    settlement = date(2024, 6, 15)
    dirty = 101.5
    ai = accrued_interest(sheet, settlement)
    assert clean_price(dirty, sheet, settlement) == pytest.approx(dirty - ai)


def test_30_360_bond_basis_has_no_february_rule():
    # ISDA Bond Basis: 28 Feb -> 31 Mar keeps d2 = 31 because d1 < 30.
    frac = year_fraction(date(2026, 2, 28), date(2026, 3, 31), DayCount.THIRTY_360)
    assert frac * 360 == pytest.approx(33)


def test_30_360_us_applies_end_of_february_rule():
    # 30/360 US: last day of Feb counts as day 30, so 28 Feb -> 31 Mar is one month.
    assert year_fraction(date(2026, 2, 28), date(2026, 3, 31), DayCount.THIRTY_360_US) * 360 == pytest.approx(30)
    # Feb end to Feb end (leap year start) is exactly one year.
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCount.THIRTY_360_US) == pytest.approx(1.0)
    # Not the last day of Feb: no adjustment.
    assert year_fraction(date(2026, 2, 27), date(2026, 3, 31), DayCount.THIRTY_360_US) * 360 == pytest.approx(34)


def test_month_end_maturity_keeps_its_day_in_every_period():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.06, coupons_per_year=2,
        issue_date=date(2024, 1, 15), maturity_date=date(2027, 8, 31),
        day_count=DayCount.ACT_365,
    )
    dates = [cf.date for cf in generate_cashflow_schedule(sheet)]
    assert dates == [
        date(2024, 2, 29), date(2024, 8, 31), date(2025, 2, 28), date(2025, 8, 31),
        date(2026, 2, 28), date(2026, 8, 31), date(2027, 2, 28), date(2027, 8, 31),
    ]


def test_schedule_rejects_maturity_not_after_issue():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.05, coupons_per_year=2,
        issue_date=date(2027, 1, 1), maturity_date=date(2027, 1, 1),
    )
    with pytest.raises(ValueError):
        generate_cashflow_schedule(sheet)


def test_accrued_interest_resets_to_zero_on_each_coupon_date():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.06, coupons_per_year=2,
        issue_date=date(2024, 3, 15), maturity_date=date(2029, 3, 15),
        day_count=DayCount.THIRTY_360,
    )
    assert accrued_interest(sheet, date(2024, 9, 15)) == pytest.approx(0.0, abs=1e-12)
    assert accrued_interest(sheet, date(2024, 9, 14)) == pytest.approx(3.0 * 179 / 180)


@pytest.mark.parametrize("settlement", [date(2024, 1, 1), date(2029, 3, 15), date(2030, 1, 1)])
def test_accrued_interest_rejects_settlement_outside_bond_life(settlement):
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.06, coupons_per_year=2,
        issue_date=date(2024, 3, 15), maturity_date=date(2029, 3, 15),
    )
    with pytest.raises(ValueError):
        accrued_interest(sheet, settlement)


def test_par_bond_prices_at_par_at_its_coupon_yield():
    sheet = BondTermSheet(
        face_value=100.0, coupon_rate=0.05, coupons_per_year=2,
        issue_date=date(2025, 1, 1), maturity_date=date(2030, 1, 1),
        day_count=DayCount.THIRTY_360,
    )
    pv = discount_cashflows(generate_cashflow_schedule(sheet), date(2025, 1, 1),
                            yield_rate=0.05, day_count=DayCount.THIRTY_360)
    assert pv == pytest.approx(100.0, abs=1e-9)
