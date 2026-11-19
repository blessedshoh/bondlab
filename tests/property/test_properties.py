"""Hypothesis property tests over randomized valid instruments.

These assert identities that must hold for *every* admissible input, which is where
hand-picked examples stop being informative: a round trip that works on a 10-year 4%
Treasury but not on a 6-month step-up is still broken.
"""

from datetime import date, timedelta
from itertools import pairwise

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from bondlab import (
    Act360,
    Act365Fixed,
    Act365Leap,
    ActActICMA,
    ActActISDA,
    BusinessDayConvention,
    Compounding,
    CouponPeriod,
    DateGeneration,
    DayCount,
    DiscountCurve,
    FixedRateBond,
    Frequency,
    LinearOnLogDiscount,
    MonotoneConvex,
    NoLeap365,
    Schedule,
    Thirty360,
    ThirtyE360,
    ThirtyE360ISDA,
    UnitedStates,
    WeekendOnly,
    YieldConvention,
    analytic_risk,
    clean_price_from_curve,
    clean_price_from_yield,
    dirty_price_from_yield,
    yield_from_clean_price,
    z_spread,
)
from bondlab.curves.interpolation import InterpolationScheme

SLOW = settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

DAY_COUNTS: list[DayCount] = [
    Thirty360(),
    ThirtyE360(),
    ThirtyE360ISDA(),
    Act360(),
    Act365Fixed(),
    Act365Leap(),
    ActActISDA(),
    ActActICMA(),
    NoLeap365(),
]

dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31))
frequencies = st.sampled_from(
    [Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
)
day_counts = st.sampled_from(DAY_COUNTS)
coupons = st.floats(min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False)
yields = st.floats(min_value=-0.02, max_value=0.30, allow_nan=False, allow_infinity=False)


@st.composite
def bonds_and_settlements(draw: st.DrawFn) -> tuple[FixedRateBond, date]:
    """Draw a valid bond together with a settlement date strictly inside its life."""
    issue = draw(dates)
    years = draw(st.integers(min_value=1, max_value=30))
    maturity = date(issue.year + years, issue.month, min(issue.day, 28))
    assume(maturity > issue)
    frequency = draw(frequencies)
    bond = FixedRateBond.create(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(coupons),
        frequency=frequency,
        day_count=draw(day_counts),
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.FOLLOWING,
        termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=draw(st.booleans()),
        settlement_days=draw(st.integers(min_value=0, max_value=3)),
        ex_dividend_days=0,
        face=100.0,
        redemption=100.0,
    )
    span = (maturity - issue).days
    offset = draw(st.integers(min_value=0, max_value=max(span - 2, 0)))
    settlement = issue + timedelta(days=offset)
    assume(settlement < maturity)
    return bond, settlement


@given(bonds_and_settlements(), yields)
@SLOW
def test_price_to_yield_round_trips(
    bond_and_settlement: tuple[FixedRateBond, date], ytm: float
) -> None:
    """The headline identity: price(yield(price)) must be the identity map."""
    bond, settlement = bond_and_settlement
    convention = YieldConvention.street(bond.frequency)
    price = clean_price_from_yield(bond, settlement, ytm, convention)
    assume(price > 1e-6)
    recovered = yield_from_clean_price(bond, settlement, price, convention)
    assert recovered == pytest.approx(ytm, abs=1e-12)


@given(bonds_and_settlements(), yields)
@SLOW
def test_dirty_price_is_clean_plus_accrued(
    bond_and_settlement: tuple[FixedRateBond, date], ytm: float
) -> None:
    bond, settlement = bond_and_settlement
    convention = YieldConvention.street(bond.frequency)
    clean = clean_price_from_yield(bond, settlement, ytm, convention)
    dirty = dirty_price_from_yield(bond, settlement, ytm, convention)
    assert dirty - clean == pytest.approx(bond.accrued_interest(settlement), abs=1e-12)


@given(bonds_and_settlements(), yields)
@SLOW
def test_price_is_strictly_decreasing_in_yield(
    bond_and_settlement: tuple[FixedRateBond, date], ytm: float
) -> None:
    """No admissible bond has a price that rises with its yield."""
    bond, settlement = bond_and_settlement
    convention = YieldConvention.street(bond.frequency)
    lower = dirty_price_from_yield(bond, settlement, ytm, convention)
    higher = dirty_price_from_yield(bond, settlement, ytm + 1e-4, convention)
    assert higher < lower


@given(bonds_and_settlements(), st.floats(min_value=0.005, max_value=0.15))
@SLOW
def test_modified_duration_matches_a_central_difference(
    bond_and_settlement: tuple[FixedRateBond, date], ytm: float
) -> None:
    """The closed-form derivative must equal the numerical one for every bond."""
    bond, settlement = bond_and_settlement
    convention = YieldConvention.street(bond.frequency)
    base = dirty_price_from_yield(bond, settlement, ytm, convention)
    assume(base > 1.0)
    h = 1e-6
    up = dirty_price_from_yield(bond, settlement, ytm + h, convention)
    down = dirty_price_from_yield(bond, settlement, ytm - h, convention)
    numerical = -(up - down) / (2 * h) / base
    assert analytic_risk(bond, settlement, ytm, convention).modified_duration == pytest.approx(
        numerical, rel=1e-6
    )


@given(bonds_and_settlements(), st.floats(min_value=0.005, max_value=0.15))
@SLOW
def test_convexity_matches_a_central_second_difference(
    bond_and_settlement: tuple[FixedRateBond, date], ytm: float
) -> None:
    bond, settlement = bond_and_settlement
    convention = YieldConvention.street(bond.frequency)
    base = dirty_price_from_yield(bond, settlement, ytm, convention)
    assume(base > 1.0)
    h = 1e-4
    up = dirty_price_from_yield(bond, settlement, ytm + h, convention)
    down = dirty_price_from_yield(bond, settlement, ytm - h, convention)
    numerical = (up + down - 2 * base) / (h * h) / base
    assert analytic_risk(bond, settlement, ytm, convention).convexity == pytest.approx(
        numerical, rel=1e-3
    )


@given(bonds_and_settlements())
@SLOW
def test_accrued_interest_is_bounded_by_one_coupon(
    bond_and_settlement: tuple[FixedRateBond, date],
) -> None:
    """Accrued interest can never exceed the coupon it is accruing towards."""
    bond, settlement = bond_and_settlement
    period = bond.schedule.period_containing(settlement)
    assume(period is not None)
    assert period is not None
    index = bond.schedule.periods.index(period)
    coupon = bond.period_coupon(index)
    accrued = bond.accrued_interest(settlement)
    assert -1e-12 <= accrued <= coupon + 1e-12


@given(bonds_and_settlements())
@SLOW
def test_cashflow_principal_sums_to_the_notional(
    bond_and_settlement: tuple[FixedRateBond, date],
) -> None:
    bond, _ = bond_and_settlement
    principal = sum(f.amount for f in bond.cashflows().flows if f.is_principal)
    assert principal == pytest.approx(100.0, abs=1e-10)


# --- schedules -------------------------------------------------------------


@given(dates, st.integers(min_value=1, max_value=40), frequencies, st.booleans())
@SLOW
def test_schedule_is_contiguous_and_spans_the_bond(
    issue: date,
    years: int,
    frequency: Frequency,
    end_of_month: bool,  # noqa: FBT001 - Hypothesis supplies arguments positionally
) -> None:
    maturity = date(issue.year + years, issue.month, min(issue.day, 28))
    assume(maturity > issue)
    schedule = Schedule.generate(
        effective_date=issue,
        maturity_date=maturity,
        frequency=frequency,
        calendar=WeekendOnly(),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=end_of_month,
        first_coupon_date=None,
        penultimate_coupon_date=None,
    )
    calendar = WeekendOnly()
    assert schedule.effective_date == issue
    assert schedule.maturity_date == maturity
    for earlier, later in zip(schedule.periods[:-1], schedule.periods[1:], strict=True):
        assert earlier.accrual_end == later.accrual_start
    for period in schedule.periods[:-1]:
        # Modified following rolls *backward* when following would cross into the next
        # month, so a payment date can precede its accrual end. What must hold is that
        # it is a business day and that it has not moved far.
        assert calendar.is_business_day(period.payment_date)
        assert abs((period.payment_date - period.accrual_end).days) <= 4
    # The termination convention here is UNADJUSTED, so redemption is contractual.
    assert schedule.periods[-1].payment_date == maturity


# Every convention except plain 30/360 is additive across a split point. 30/360 is not,
# and that is a property of the convention rather than a defect -- see the worked
# counterexample below.
ADDITIVE_DAY_COUNTS: list[DayCount] = [
    ThirtyE360(),
    ThirtyE360ISDA(),
    Act360(),
    Act365Fixed(),
    Act365Leap(),
    ActActISDA(),
    ActActICMA(),
    NoLeap365(),
]


@given(
    st.sampled_from(ADDITIVE_DAY_COUNTS),
    dates,
    st.integers(min_value=1, max_value=4000),
    frequencies,
)
@SLOW
def test_year_fraction_is_non_negative_and_additive(
    day_count: DayCount, start: date, span: int, frequency: Frequency
) -> None:
    """Splitting an interval must not change its length."""
    end = start + timedelta(days=span)
    middle = start + timedelta(days=span // 2)
    period = CouponPeriod.regular(start, end, payment_date=end, frequency=frequency, is_final=False)
    whole = day_count.year_fraction(start, end, period)
    first = day_count.year_fraction(start, middle, period)
    second = day_count.year_fraction(middle, end, period)
    assert whole >= 0.0
    assert first + second == pytest.approx(whole, abs=1e-12)


@given(day_counts, dates, st.integers(min_value=1, max_value=4000), frequencies)
@SLOW
def test_year_fraction_is_non_negative_for_every_convention(
    day_count: DayCount, start: date, span: int, frequency: Frequency
) -> None:
    end = start + timedelta(days=span)
    period = CouponPeriod.regular(start, end, payment_date=end, frequency=frequency, is_final=False)
    assert day_count.year_fraction(start, end, period) >= 0.0


def test_thirty_360_bond_basis_is_deliberately_not_additive() -> None:
    """30/360 (Bond Basis) is not additive, and the reason is in ISDA 4.16(f) itself.

    ``D2`` is capped at 30 only when ``D1`` has been capped. Split an interval at a 31st
    and that date is a ``D2`` in the first segment (uncapped, because ``D1`` was 6) but a
    ``D1`` in the second (capped). One day is counted twice.

    Hypothesis found this against an additivity property asserted over every convention.
    The property was wrong, not the implementation: 30E/360 caps both ends
    unconditionally and *is* additive, which is precisely what the Eurobond variant was
    introduced to fix.
    """
    start, middle, end = date(2000, 4, 6), date(2000, 7, 31), date(2000, 11, 24)
    bond_basis = Thirty360()
    # Expected values derived by hand from ISDA 4.16(f). Whole span: thirty times the
    # seven month steps plus the day difference, 210 + 18. First segment: 90 plus 25,
    # because D2 = 31 survives when D1 = 6. Second segment: 120 minus 6, because there
    # D1 = 31 is capped to 30.
    assert bond_basis.day_count(start, end) == 228
    assert bond_basis.day_count(start, middle) == 115
    assert bond_basis.day_count(middle, end) == 114
    assert 115 + 114 != 228

    # The Eurobond variant caps both ends, so the same split is additive.
    euro = ThirtyE360()
    assert euro.day_count(start, middle) + euro.day_count(middle, end) == euro.day_count(start, end)


# --- curves ----------------------------------------------------------------


@st.composite
def curves(draw: st.DrawFn) -> DiscountCurve:
    """Draw an arbitrage-free curve: positive forwards, hence decreasing discount factors.

    The curve is built from **forward** rates rather than from independently drawn zero
    rates. Independent zeros can imply a negative forward between two pillars, which is
    admissible input the library does not reject -- negative rates are real -- but which
    would make ``0 < df <= 1`` false. Drawing forwards keeps the generated curves inside
    the regime those properties describe.
    """
    reference = draw(dates)
    count = draw(st.integers(min_value=3, max_value=8))
    years = sorted(
        draw(
            st.lists(
                st.floats(min_value=0.1, max_value=30.0),
                min_size=count,
                max_size=count,
                unique_by=lambda x: round(x, 2),
            )
        )
    )
    assume(all(b - a > 0.05 for a, b in pairwise(years)))
    forwards = draw(
        st.lists(st.floats(min_value=0.001, max_value=0.15), min_size=count, max_size=count)
    )
    log_discounts: list[float] = []
    running = 0.0
    previous = 0.0
    for year, forward in zip(years, forwards, strict=True):
        running -= forward * (year - previous)
        previous = year
        log_discounts.append(running)
    import numpy as np  # noqa: PLC0415

    schemes: list[InterpolationScheme] = [LinearOnLogDiscount(), MonotoneConvex()]
    scheme = draw(st.sampled_from(schemes))
    return DiscountCurve.from_discount_factors(
        reference_date=reference,
        pillar_dates=[reference + timedelta(days=int(365 * y)) for y in years],
        discount_factors=[float(np.exp(v)) for v in log_discounts],
        day_count=Act365Fixed(),
        scheme=scheme,
    )


@given(curves())
@SLOW
def test_curve_reproduces_its_pillars(curve: DiscountCurve) -> None:
    import numpy as np  # noqa: PLC0415

    for pillar, log_discount in zip(curve.pillar_dates, curve.pillar_log_discounts, strict=True):
        assert curve.df(pillar) == pytest.approx(float(np.exp(log_discount)), rel=1e-12)


@given(curves())
@SLOW
def test_curve_discount_factors_are_positive_and_at_most_one(curve: DiscountCurve) -> None:
    for offset in range(1, 365 * 30, 401):
        factor = curve.df(curve.reference_date + timedelta(days=offset))
        assert 0.0 < factor <= 1.0


@given(curves())
@SLOW
def test_z_spread_off_the_curves_own_price_is_zero(curve: DiscountCurve) -> None:
    """Holds for any curve, not just the well-behaved ones."""
    reference = curve.reference_date
    maturity = curve.pillar_dates[-1]
    assume((maturity - reference).days > 400)
    bond = FixedRateBond.us_treasury(issue_date=reference, maturity_date=maturity, coupon_rate=0.05)
    price = clean_price_from_curve(bond, curve, reference)
    assume(price > 1.0)
    spread = z_spread(
        bond,
        curve,
        reference,
        price,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    )
    assert spread == pytest.approx(0.0, abs=1e-11)
