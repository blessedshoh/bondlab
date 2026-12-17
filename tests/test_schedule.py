"""Schedule generation against known coupon date sets.

Coupon dates are derived from each market's published rules, not from this library.
"""

from datetime import date

import pytest

from bondlab import (
    ActActICMA,
    BusinessDayConvention,
    DateGeneration,
    FixedRateBond,
    Frequency,
    HolidayCalendar,
    Schedule,
    Target,
    UnitedStates,
    WeekendOnly,
)

_CALENDAR = UnitedStates()


def _generate(
    *,
    effective_date: date = date(2024, 2, 15),
    maturity_date: date = date(2029, 2, 15),
    frequency: Frequency = Frequency.SEMIANNUAL,
    calendar: HolidayCalendar = _CALENDAR,
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING,
    termination_business_day_convention: BusinessDayConvention = (BusinessDayConvention.UNADJUSTED),
    date_generation: DateGeneration = DateGeneration.BACKWARD,
    end_of_month: bool = True,
    first_coupon_date: date | None = None,
    penultimate_coupon_date: date | None = None,
) -> Schedule:
    """Generate a schedule with UST-like defaults. Test-local sugar, not a library default."""
    return Schedule.generate(
        effective_date=effective_date,
        maturity_date=maturity_date,
        frequency=frequency,
        calendar=calendar,
        business_day_convention=business_day_convention,
        termination_business_day_convention=termination_business_day_convention,
        date_generation=date_generation,
        end_of_month=end_of_month,
        first_coupon_date=first_coupon_date,
        penultimate_coupon_date=penultimate_coupon_date,
    )


def test_semiannual_treasury_coupon_dates() -> None:
    """A 15 Feb 2024 to 15 Feb 2029 UST pays every 15 February and 15 August."""
    schedule = _generate()
    assert schedule.accrual_dates == (
        date(2024, 2, 15),
        date(2024, 8, 15),
        date(2025, 2, 15),
        date(2025, 8, 15),
        date(2026, 2, 15),
        date(2026, 8, 15),
        date(2027, 2, 15),
        date(2027, 8, 15),
        date(2028, 2, 15),
        date(2028, 8, 15),
        date(2029, 2, 15),
    )
    assert all(not p.is_stub for p in schedule.periods)


def test_accrual_dates_stay_unadjusted_while_payments_roll() -> None:
    """15 Feb 2025 is a Saturday: the coupon is paid Tuesday 18th (17th is a holiday)."""
    schedule = _generate()
    period = schedule.periods[1]
    assert period.accrual_end == date(2025, 2, 15)
    assert period.payment_date == date(2025, 2, 18)


def test_annual_bund_coupon_dates() -> None:
    """A Bund pays annually on the anniversary of its issue date."""
    schedule = _generate(
        effective_date=date(2024, 5, 15),
        maturity_date=date(2029, 5, 15),
        frequency=Frequency.ANNUAL,
        calendar=Target(),
        end_of_month=False,
    )
    assert schedule.accrual_dates == (
        date(2024, 5, 15),
        date(2025, 5, 15),
        date(2026, 5, 15),
        date(2027, 5, 15),
        date(2028, 5, 15),
        date(2029, 5, 15),
    )


def test_short_front_stub_from_backward_generation() -> None:
    """Backward rolling from maturity leaves the residual period at the front."""
    schedule = _generate(
        effective_date=date(2024, 4, 10), maturity_date=date(2027, 2, 15), end_of_month=False
    )
    assert schedule.accrual_dates[:3] == (
        date(2024, 4, 10),
        date(2024, 8, 15),
        date(2025, 2, 15),
    )
    assert schedule.periods[0].is_stub
    assert not schedule.periods[1].is_stub


def test_long_front_stub_via_first_coupon_override() -> None:
    """A first coupon more than one period out gives a long front stub worth > 1/F."""
    schedule = _generate(
        effective_date=date(2024, 1, 10),
        maturity_date=date(2027, 6, 30),
        first_coupon_date=date(2024, 12, 30),
        end_of_month=False,
    )
    stub = schedule.periods[0]
    assert stub.accrual_start == date(2024, 1, 10)
    assert stub.accrual_end == date(2024, 12, 30)
    assert stub.is_stub
    fraction = ActActICMA().year_fraction(
        stub.accrual_start, stub.accrual_end, stub.coupon_period(Frequency.SEMIANNUAL)
    )
    assert fraction > 0.5


def test_back_stub_from_forward_generation() -> None:
    """Forward rolling from the effective date leaves the residual at the back."""
    schedule = _generate(
        effective_date=date(2024, 2, 15),
        maturity_date=date(2027, 4, 10),
        date_generation=DateGeneration.FORWARD,
        end_of_month=False,
    )
    assert schedule.accrual_dates[-2:] == (date(2027, 2, 15), date(2027, 4, 10))
    assert schedule.periods[-1].is_stub


def test_back_stub_notional_period_extends_past_maturity() -> None:
    """ICMA anchors a back stub's notional period on its start, not on maturity."""
    schedule = _generate(
        effective_date=date(2024, 2, 15),
        maturity_date=date(2027, 4, 10),
        date_generation=DateGeneration.FORWARD,
        end_of_month=False,
    )
    stub = schedule.periods[-1]
    assert stub.reference_start == date(2027, 2, 15)
    assert stub.reference_end == date(2027, 8, 15)
    fraction = ActActICMA().year_fraction(
        stub.accrual_start, stub.accrual_end, stub.coupon_period(Frequency.SEMIANNUAL)
    )
    # 54 days into a 181-day notional period, halved by the frequency.
    assert fraction == pytest.approx(54 / (2 * 181), abs=1e-15)


def test_end_of_month_roll_keeps_month_ends() -> None:
    """A bond dated on a month end pays on month ends, not on the 28th thereafter."""
    schedule = _generate(
        effective_date=date(2024, 2, 29),
        maturity_date=date(2026, 2, 28),
        end_of_month=True,
    )
    assert schedule.accrual_dates == (
        date(2024, 2, 29),
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2026, 2, 28),
    )


def test_end_of_month_off_clips_instead_of_rolling() -> None:
    schedule = _generate(
        effective_date=date(2024, 8, 31),
        maturity_date=date(2026, 8, 31),
        end_of_month=False,
    )
    assert date(2025, 2, 28) in schedule.accrual_dates
    assert date(2025, 8, 31) in schedule.accrual_dates


def test_period_containing_is_half_open() -> None:
    """A date on a coupon boundary belongs to the period that is starting."""
    schedule = _generate()
    period = schedule.period_containing(date(2024, 8, 15))
    assert period is not None
    assert period.accrual_start == date(2024, 8, 15)


def test_period_containing_maturity_returns_the_final_period() -> None:
    schedule = _generate()
    period = schedule.period_containing(date(2029, 2, 15))
    assert period is schedule.periods[-1]


def test_period_containing_outside_the_schedule_is_none() -> None:
    schedule = _generate()
    assert schedule.period_containing(date(2020, 1, 1)) is None
    assert schedule.period_containing(date(2035, 1, 1)) is None


def test_single_payment_schedule_for_frequency_once() -> None:
    schedule = _generate(frequency=Frequency.ONCE, calendar=WeekendOnly())
    assert len(schedule.periods) == 1
    assert schedule.accrual_dates == (date(2024, 2, 15), date(2029, 2, 15))


def test_schedule_is_contiguous_by_construction() -> None:
    schedule = _generate(
        effective_date=date(2024, 4, 10), maturity_date=date(2027, 2, 15), end_of_month=False
    )
    for earlier, later in zip(schedule.periods[:-1], schedule.periods[1:], strict=True):
        assert earlier.accrual_end == later.accrual_start


def test_maturity_before_effective_date_is_rejected_with_both_dates_named() -> None:
    with pytest.raises(ValueError, match=r"2020-01-01.*2024-02-15"):
        _generate(maturity_date=date(2020, 1, 1))


def test_first_coupon_outside_the_bond_life_is_rejected() -> None:
    with pytest.raises(ValueError, match="first_coupon_date 2030-01-01 must lie in"):
        _generate(first_coupon_date=date(2030, 1, 1))


def test_penultimate_after_first_coupon_is_enforced() -> None:
    with pytest.raises(ValueError, match="precedes first_coupon_date"):
        _generate(first_coupon_date=date(2027, 2, 15), penultimate_coupon_date=date(2025, 2, 15))


def test_bond_preset_reproduces_the_schedule() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2029, 2, 15), coupon_rate=0.04
    )
    assert bond.schedule.accrual_dates == _generate().accrual_dates


def test_periods_rolled_off_a_30th_are_regular_even_when_clipped_to_february() -> None:
    """Rolling back from Aug 30 clips Feb to its last day; those periods are still regular.

    The roll anchor (Aug 30) is not a month end, so the EOM rule does not apply to the
    cycle (ISDA 2006 Definitions, Section 4.13): Feb 28 is the clipped Aug-30 cycle date,
    not a month-end cycle date, and every period between two cycle dates is regular.
    """
    schedule = _generate(effective_date=date(2020, 8, 30), maturity_date=date(2022, 8, 30))
    assert schedule.accrual_dates == (
        date(2020, 8, 30),
        date(2021, 2, 28),
        date(2021, 8, 30),
        date(2022, 2, 28),
        date(2022, 8, 30),
    )
    assert not any(p.is_stub for p in schedule.periods)
    assert all(
        (p.reference_start, p.reference_end) == (p.accrual_start, p.accrual_end)
        for p in schedule.periods
    )


def test_note_dated_on_the_30th_pays_exactly_half_the_coupon_every_period() -> None:
    """Uniform Offering Circular, 31 CFR 356 Appendix B: a regular half-year pays c/2."""
    bond = FixedRateBond.us_treasury(
        issue_date=date(2020, 8, 30), maturity_date=date(2030, 8, 30), coupon_rate=0.05
    )
    coupons = [f.amount for f in bond.cashflows().flows if f.rate is not None]
    assert len(coupons) == 20
    assert coupons == pytest.approx([2.5] * 20, abs=1e-12)


def test_short_back_stub_off_a_month_end_cycle_is_a_stub() -> None:
    """A last period one day short of the month-end cycle is a stub.

    After a Feb 29 cycle date the month-end cycle's next date is Aug 31, so Feb 29 to
    Aug 30 is one day short: a stub accrued over the notional Feb 29 - Aug 31 (ICMA Rule 251).
    """
    schedule = _generate(
        effective_date=date(2023, 8, 31),
        maturity_date=date(2024, 8, 30),
        penultimate_coupon_date=date(2024, 2, 29),
    )
    assert schedule.accrual_dates == (date(2023, 8, 31), date(2024, 2, 29), date(2024, 8, 30))
    regular, stub = schedule.periods
    assert not regular.is_stub
    assert stub.is_stub
    assert (stub.reference_start, stub.reference_end) == (date(2024, 2, 29), date(2024, 8, 31))
    fraction = ActActICMA().year_fraction(
        stub.accrual_start, stub.accrual_end, stub.coupon_period(Frequency.SEMIANNUAL)
    )
    # 183 days of a 184-day notional half-year (Feb 29 - Aug 31, 2024), halved.
    assert fraction == pytest.approx(183 / (2 * 184), abs=1e-15)
