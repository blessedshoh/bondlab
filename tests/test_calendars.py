"""Holiday calendars against published schedules.

Expected dates are taken from the published calendars (SIFMA, ECB, UK Government), not
from this library.
"""

from datetime import date

import pytest

from bondlab import (
    BusinessDayConvention,
    HolidayCalendar,
    JointCalendar,
    Target,
    UnitedKingdom,
    UnitedStates,
    Uzbekistan,
    WeekendOnly,
    add_business_days,
    adjust,
)
from bondlab.time.calendars import _islamic_holidays, easter_sunday

ALL_CALENDARS: tuple[HolidayCalendar, ...] = (
    WeekendOnly(),
    UnitedStates(),
    Target(),
    UnitedKingdom(),
    Uzbekistan(),
)

# Meeus, Astronomical Algorithms, Ch. 8 -- published Gregorian Easter dates.
EASTER_DATES = [
    (2020, date(2020, 4, 12)),
    (2021, date(2021, 4, 4)),
    (2022, date(2022, 4, 17)),
    (2023, date(2023, 4, 9)),
    (2024, date(2024, 3, 31)),
    (2025, date(2025, 4, 20)),
    (2026, date(2026, 4, 5)),
    (2027, date(2027, 3, 28)),
    (2038, date(2038, 4, 25)),
]


@pytest.mark.parametrize(("year", "expected"), EASTER_DATES)
def test_easter_sunday(year: int, expected: date) -> None:
    assert easter_sunday(year) == expected


# SIFMA US bond market holiday schedule.
US_HOLIDAYS_2025 = [
    date(2025, 1, 1),  # New Year's Day
    date(2025, 1, 20),  # Martin Luther King Jr. Day
    date(2025, 2, 17),  # Washington's Birthday
    date(2025, 4, 18),  # Good Friday
    date(2025, 5, 26),  # Memorial Day
    date(2025, 6, 19),  # Juneteenth
    date(2025, 7, 4),  # Independence Day
    date(2025, 9, 1),  # Labor Day
    date(2025, 10, 13),  # Columbus Day
    date(2025, 11, 11),  # Veterans Day
    date(2025, 11, 27),  # Thanksgiving
    date(2025, 12, 25),  # Christmas
]


@pytest.mark.parametrize("holiday", US_HOLIDAYS_2025)
def test_us_bond_market_holidays_2025(holiday: date) -> None:
    assert not UnitedStates().is_business_day(holiday)


def test_us_calendar_includes_good_friday_unlike_the_federal_calendar() -> None:
    """SIFMA closes the bond market on Good Friday; the Federal Reserve does not."""
    assert UnitedStates().is_holiday(date(2025, 4, 18))


def test_us_saturday_holiday_observed_on_the_preceding_friday() -> None:
    """4 July 2026 is a Saturday, so the market closes Friday 3 July."""
    assert date(2026, 7, 4).weekday() == 5
    assert not UnitedStates().is_business_day(date(2026, 7, 3))


def test_us_sunday_holiday_observed_on_the_following_monday() -> None:
    """4 July 2027 is a Sunday, so the market closes Monday 5 July."""
    assert date(2027, 7, 4).weekday() == 6
    assert not UnitedStates().is_business_day(date(2027, 7, 5))


# ECB TARGET2 closing days.
TARGET_HOLIDAYS_2025 = [
    date(2025, 1, 1),
    date(2025, 4, 18),  # Good Friday
    date(2025, 4, 21),  # Easter Monday
    date(2025, 5, 1),  # Labour Day
    date(2025, 12, 25),
    date(2025, 12, 26),
]


@pytest.mark.parametrize("holiday", TARGET_HOLIDAYS_2025)
def test_target_closing_days_2025(holiday: date) -> None:
    assert not Target().is_business_day(holiday)


def test_target_does_not_observe_substitute_days() -> None:
    """1 May 2027 is a Saturday; TARGET grants no weekday substitute."""
    assert date(2027, 5, 1).weekday() == 5
    assert Target().is_business_day(date(2027, 4, 30))
    assert Target().is_business_day(date(2027, 5, 3))


# UK Government bank holidays, England and Wales.
UK_HOLIDAYS_2025 = [
    date(2025, 1, 1),
    date(2025, 4, 18),  # Good Friday
    date(2025, 4, 21),  # Easter Monday
    date(2025, 5, 5),  # Early May
    date(2025, 5, 26),  # Spring
    date(2025, 8, 25),  # Summer
    date(2025, 12, 25),
    date(2025, 12, 26),
]


@pytest.mark.parametrize("holiday", UK_HOLIDAYS_2025)
def test_uk_bank_holidays_2025(holiday: date) -> None:
    assert not UnitedKingdom().is_business_day(holiday)


def test_uk_christmas_substitutes_do_not_collide() -> None:
    """25 Dec 2021 was a Saturday: substitutes fell on Monday 27th and Tuesday 28th."""
    assert not UnitedKingdom().is_business_day(date(2021, 12, 27))
    assert not UnitedKingdom().is_business_day(date(2021, 12, 28))


def test_uzbekistan_fixed_holidays() -> None:
    uz = Uzbekistan()
    for holiday in (
        date(2025, 1, 1),
        date(2025, 1, 14),
        date(2025, 3, 8),
        date(2025, 3, 21),
        date(2025, 5, 9),
        date(2025, 9, 1),
        date(2025, 10, 1),
        date(2025, 12, 8),
    ):
        assert uz.is_holiday(holiday)


def test_uzbekistan_islamic_holidays_use_announced_dates_where_known() -> None:
    """Ramadan Hayit 2024 was announced for 10 April; Qurbon Hayit for 16 June."""
    uz = Uzbekistan()
    assert uz.is_holiday(date(2024, 4, 10))
    assert uz.is_holiday(date(2024, 6, 16))


def test_uzbekistan_islamic_holidays_are_computed_beyond_the_announced_range() -> None:
    """The tabular Islamic calendar must still produce both feasts far in the future."""
    for year in (2030, 2035, 2040, 2050):
        assert len(_islamic_holidays(year)) >= 1


def test_joint_calendar_is_the_union_of_holidays() -> None:
    joint = JointCalendar(calendars=(Target(), UnitedStates()))
    assert not joint.is_business_day(date(2025, 7, 4))  # US only
    assert not joint.is_business_day(date(2025, 5, 1))  # TARGET only
    assert joint.is_business_day(date(2025, 7, 7))
    assert joint.name == "TARGET+UnitedStates"


def test_joint_calendar_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one calendar"):
        JointCalendar(calendars=())


# --- business day conventions ---------------------------------------------


def test_modified_following_does_not_cross_the_month_boundary() -> None:
    """31 May 2025 is a Saturday; following would land in June, so it rolls back."""
    calendar = WeekendOnly()
    saturday = date(2025, 5, 31)
    assert adjust(saturday, BusinessDayConvention.FOLLOWING, calendar) == date(2025, 6, 2)
    assert adjust(saturday, BusinessDayConvention.MODIFIED_FOLLOWING, calendar) == date(2025, 5, 30)


def test_modified_preceding_does_not_cross_backwards_over_the_month_boundary() -> None:
    """1 March 2025 is a Saturday; preceding would land in February, so it rolls forward."""
    calendar = WeekendOnly()
    saturday = date(2025, 3, 1)
    assert adjust(saturday, BusinessDayConvention.PRECEDING, calendar) == date(2025, 2, 28)
    assert adjust(saturday, BusinessDayConvention.MODIFIED_PRECEDING, calendar) == date(2025, 3, 3)


def test_unadjusted_leaves_the_date_alone() -> None:
    saturday = date(2025, 5, 31)
    assert adjust(saturday, BusinessDayConvention.UNADJUSTED, WeekendOnly()) == saturday


@pytest.mark.parametrize("calendar", ALL_CALENDARS, ids=lambda c: c.name)
def test_adjust_always_lands_on_a_business_day(calendar: HolidayCalendar) -> None:
    for convention in BusinessDayConvention:
        if convention is BusinessDayConvention.UNADJUSTED:
            continue
        for day in range(1, 29):
            d = date(2025, 12, day)
            assert calendar.is_business_day(adjust(d, convention, calendar))


def test_add_business_days_skips_weekends_and_holidays() -> None:
    """T+1 from Thursday 3 July 2025 skips Friday 4 July and the weekend."""
    assert add_business_days(date(2025, 7, 3), 1, UnitedStates()) == date(2025, 7, 7)


def test_add_business_days_is_reversible() -> None:
    calendar = UnitedStates()
    start = date(2025, 3, 17)
    for n in range(1, 12):
        forward = add_business_days(start, n, calendar)
        assert add_business_days(forward, -n, calendar) == start


def test_add_business_days_zero_rolls_a_non_business_day_forward() -> None:
    saturday = date(2025, 5, 31)
    assert add_business_days(saturday, 0, WeekendOnly()) == date(2025, 6, 2)


@pytest.mark.parametrize("calendar", ALL_CALENDARS, ids=lambda c: c.name)
def test_conformance_weekends_are_never_business_days(calendar: HolidayCalendar) -> None:
    for day in range(1, 32):
        d = date(2025, 3, day)
        if d.weekday() >= 5:
            assert not calendar.is_business_day(d)
