"""Day count conventions against the ISDA 2006 Definitions worked examples.

Every expected value here comes from the published ISDA 30/360 comparison table or is
derived by hand from the rule text in Section 4.16 — never from this library's own
output.
"""

from datetime import date

import pytest

from bondlab import (
    Act360,
    Act365Fixed,
    Act365Leap,
    ActActICMA,
    ActActISDA,
    CouponPeriod,
    DayCount,
    Frequency,
    NoLeap365,
    Thirty360,
    ThirtyE360,
    ThirtyE360ISDA,
)

ALL_DAY_COUNTS: tuple[DayCount, ...] = (
    Thirty360(),
    ThirtyE360(),
    ThirtyE360ISDA(),
    Act360(),
    Act365Fixed(),
    Act365Leap(),
    ActActISDA(),
    ActActICMA(),
    NoLeap365(),
)

# (start, end, 30/360, 30E/360, 30E/360 ISDA)
# ISDA 2006 Definitions, Section 4.16 (f), (g), (h) -- the published comparison table.
ISDA_THIRTY_TABLE = [
    (date(2007, 1, 15), date(2007, 1, 30), 15, 15, 15),
    (date(2007, 1, 15), date(2007, 2, 15), 30, 30, 30),
    (date(2007, 1, 15), date(2007, 7, 15), 180, 180, 180),
    (date(2007, 9, 30), date(2008, 3, 31), 180, 180, 180),
    (date(2007, 9, 30), date(2007, 10, 31), 30, 30, 30),
    (date(2007, 9, 30), date(2008, 9, 30), 360, 360, 360),
    (date(2007, 1, 15), date(2007, 1, 31), 16, 15, 15),
    (date(2007, 1, 31), date(2007, 2, 28), 28, 28, 30),
    (date(2007, 2, 28), date(2007, 3, 31), 33, 32, 30),
    (date(2006, 8, 31), date(2007, 2, 28), 178, 178, 180),
    (date(2007, 2, 28), date(2007, 8, 31), 183, 182, 180),
    (date(2007, 2, 14), date(2007, 2, 28), 14, 14, 16),
    (date(2007, 2, 26), date(2008, 2, 29), 363, 363, 364),
    (date(2008, 2, 29), date(2009, 2, 28), 359, 359, 360),
    (date(2008, 2, 29), date(2008, 3, 30), 31, 31, 30),
    (date(2008, 2, 29), date(2008, 3, 31), 32, 31, 30),
    (date(2007, 2, 28), date(2007, 3, 5), 7, 7, 5),
]


@pytest.mark.parametrize(("start", "end", "bond", "euro", "isda"), ISDA_THIRTY_TABLE)
def test_thirty_family_matches_isda_table(
    start: date, end: date, bond: int, euro: int, isda: int
) -> None:
    assert Thirty360().day_count(start, end) == bond
    assert ThirtyE360().day_count(start, end) == euro
    assert ThirtyE360ISDA().day_count(start, end) == isda


def test_thirty_e_360_isda_february_termination_exception() -> None:
    """ISDA 4.16(h): the end-of-month adjustment is suppressed on a February maturity."""
    start, end = date(2008, 8, 29), date(2009, 2, 28)
    period = CouponPeriod.regular(
        start, end, payment_date=end, frequency=Frequency.SEMIANNUAL, is_final=True
    )
    non_final = CouponPeriod.regular(
        start, end, payment_date=end, frequency=Frequency.SEMIANNUAL, is_final=False
    )
    # Non-final: D2 = 28 Feb is a month end, so it becomes 30 -> 180 + (30 - 29) = 181.
    assert ThirtyE360ISDA().year_fraction(start, end, non_final) * 360 == pytest.approx(181.0)
    # Final and February: the adjustment is suppressed -> 180 + (28 - 29) = 179.
    assert ThirtyE360ISDA().year_fraction(start, end, period) * 360 == pytest.approx(179.0)


def test_act_act_isda_splits_by_calendar_year() -> None:
    """ISDA 2006 4.16(b) worked example: 1 Nov 2003 to 1 May 2004."""
    # 61 days in 2003 (365-day year) + 121 days in 2004 (366-day year).
    expected = 61 / 365 + 121 / 366
    assert ActActISDA().year_fraction(date(2003, 11, 1), date(2004, 5, 1), None) == pytest.approx(
        expected, abs=1e-15
    )
    assert expected == pytest.approx(0.497724380567, abs=1e-12)


def test_act_act_icma_regular_period_is_exactly_half() -> None:
    """ICMA Rule 251: a full coupon period is exactly 1/F, whatever its day count."""
    start, end = date(2003, 11, 1), date(2004, 5, 1)
    period = CouponPeriod.regular(
        start, end, payment_date=end, frequency=Frequency.SEMIANNUAL, is_final=False
    )
    assert ActActICMA().year_fraction(start, end, period) == 0.5


def test_act_act_icma_long_first_coupon_decomposes_into_notional_periods() -> None:
    """ICMA Rule 251 long first coupon: 15 Aug 2002 to 15 Jul 2003, semiannual.

    The stub spans two notional periods, 15 Jul 2002 - 15 Jan 2003 (184 days) and
    15 Jan 2003 - 15 Jul 2003 (181 days). Accrual runs 153 days into the first and the
    whole of the second, so the fraction exceeds 1/F -- which is the point of a long
    coupon.
    """
    period = CouponPeriod(
        accrual_start=date(2002, 8, 15),
        accrual_end=date(2003, 7, 15),
        payment_date=date(2003, 7, 15),
        frequency=Frequency.SEMIANNUAL,
        reference_start=date(2002, 8, 15),
        reference_end=date(2003, 7, 15),
        is_final=False,
    )
    expected = 153 / (2 * 184) + 181 / (2 * 181)
    result = ActActICMA().year_fraction(date(2002, 8, 15), date(2003, 7, 15), period)
    assert result == pytest.approx(expected, abs=1e-15)
    assert result > 0.5


def test_act_act_icma_rejects_missing_period() -> None:
    with pytest.raises(ValueError, match="requires the enclosing coupon period"):
        ActActICMA().year_fraction(date(2025, 1, 15), date(2025, 7, 15), None)


def test_act_365_leap_rejects_missing_period() -> None:
    with pytest.raises(ValueError, match="requires the enclosing coupon period"):
        Act365Leap().year_fraction(date(2025, 1, 15), date(2025, 7, 15), None)


def test_act_365_leap_annual_uses_leap_day_presence() -> None:
    """ISDA 4.16(i): annual payers take 366 when 29 February falls in the period."""
    with_leap = CouponPeriod.regular(
        date(2023, 6, 1),
        date(2024, 6, 1),
        payment_date=date(2024, 6, 3),
        frequency=Frequency.ANNUAL,
        is_final=False,
    )
    without_leap = CouponPeriod.regular(
        date(2024, 6, 1),
        date(2025, 6, 1),
        payment_date=date(2025, 6, 2),
        frequency=Frequency.ANNUAL,
        is_final=False,
    )
    assert Act365Leap().year_fraction(date(2023, 6, 1), date(2024, 6, 1), with_leap) == (366 / 366)
    assert Act365Leap().year_fraction(date(2024, 6, 1), date(2025, 6, 1), without_leap) == (
        365 / 365
    )


def test_act_365_leap_non_annual_uses_payment_year() -> None:
    """ISDA 4.16(i): other frequencies take 366 when the payment date is in a leap year."""
    in_leap_year = CouponPeriod.regular(
        date(2023, 11, 1),
        date(2024, 5, 1),
        payment_date=date(2024, 5, 1),
        frequency=Frequency.SEMIANNUAL,
        is_final=False,
    )
    assert Act365Leap().year_fraction(
        date(2023, 11, 1), date(2024, 5, 1), in_leap_year
    ) == pytest.approx(182 / 366)


def test_no_leap_365_excludes_29_february() -> None:
    """NL/365 drops the leap day so every year has the same length."""
    actual_days = (date(2024, 3, 1) - date(2024, 1, 1)).days
    assert actual_days == 60
    assert NoLeap365().day_count(date(2024, 1, 1), date(2024, 3, 1)) == 59
    assert NoLeap365().year_fraction(date(2024, 1, 1), date(2024, 3, 1), None) == 59 / 365


def test_act_360_and_365_are_actual_days_over_a_fixed_year() -> None:
    start, end = date(2024, 1, 1), date(2024, 7, 1)
    days = (end - start).days
    assert Act360().year_fraction(start, end, None) == days / 360
    assert Act365Fixed().year_fraction(start, end, None) == days / 365


# --- conformance suite over every implementation ---------------------------


def _period_for(start: date, end: date) -> CouponPeriod:
    return CouponPeriod.regular(
        start, end, payment_date=end, frequency=Frequency.SEMIANNUAL, is_final=False
    )


@pytest.mark.parametrize("day_count", ALL_DAY_COUNTS, ids=lambda dc: dc.name)
def test_conformance_zero_length_period_is_zero(day_count: DayCount) -> None:
    d = date(2025, 3, 17)
    assert day_count.year_fraction(d, d, _period_for(d, date(2025, 9, 17))) == 0.0


@pytest.mark.parametrize("day_count", ALL_DAY_COUNTS, ids=lambda dc: dc.name)
def test_conformance_is_monotone_in_the_end_date(day_count: DayCount) -> None:
    start = date(2025, 1, 15)
    period = _period_for(start, date(2026, 1, 15))
    previous = 0.0
    for month in range(2, 13):
        current = day_count.year_fraction(start, date(2025, month, 15), period)
        assert current >= previous
        previous = current


@pytest.mark.parametrize("day_count", ALL_DAY_COUNTS, ids=lambda dc: dc.name)
def test_conformance_rejects_reversed_dates(day_count: DayCount) -> None:
    start, end = date(2025, 7, 1), date(2025, 1, 1)
    with pytest.raises(ValueError, match="precedes"):
        day_count.year_fraction(start, end, _period_for(date(2025, 1, 1), date(2025, 7, 1)))


@pytest.mark.parametrize("day_count", ALL_DAY_COUNTS, ids=lambda dc: dc.name)
def test_conformance_names_are_unique_and_non_empty(day_count: DayCount) -> None:
    assert day_count.name
    names = [dc.name for dc in ALL_DAY_COUNTS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("day_count", ALL_DAY_COUNTS, ids=lambda dc: dc.name)
def test_conformance_is_a_frozen_value_object(day_count: DayCount) -> None:
    assert type(day_count)() == day_count
    assert hash(day_count) == hash(type(day_count)())
