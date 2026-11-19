"""Spread analytics and floating rate notes."""

from datetime import date, timedelta

import pytest

from bondlab import (
    Act360,
    Act365Fixed,
    BusinessDayConvention,
    Compounding,
    DateGeneration,
    DiscountCurve,
    FixedRateBond,
    FloatingRateNote,
    Frequency,
    MonotoneConvex,
    Schedule,
    UnitedStates,
    asset_swap_spread,
    clean_price_from_curve,
    discount_margin,
    g_spread,
    i_spread,
    yield_from_clean_price,
    z_spread,
)
from bondlab.conventions.quoting import YieldConvention
from bondlab.instruments.frn import dirty_price_from_discount_margin, projected_cashflows

REFERENCE = date(2026, 8, 3)
STREET = YieldConvention.street(Frequency.SEMIANNUAL)


def _curve(shift: float = 0.0) -> DiscountCurve:
    pillars = [REFERENCE + timedelta(days=int(365 * y)) for y in (0.25, 0.5, 1, 2, 3, 5, 7, 10)]
    zeros = [r + shift for r in (0.0425, 0.0430, 0.0440, 0.0445, 0.0450, 0.0455, 0.0460, 0.0465)]
    return DiscountCurve.from_zero_rates(
        reference_date=REFERENCE,
        pillar_dates=pillars,
        zero_rates=zeros,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=MonotoneConvex(),
    )


def _bond() -> FixedRateBond:
    return FixedRateBond.us_treasury(
        issue_date=REFERENCE, maturity_date=date(2034, 8, 3), coupon_rate=0.0455
    )


# --- Z-spread --------------------------------------------------------------


@pytest.mark.parametrize(
    ("compounding", "frequency"),
    [
        (Compounding.CONTINUOUS, Frequency.ANNUAL),
        (Compounding.COMPOUNDED, Frequency.SEMIANNUAL),
        (Compounding.COMPOUNDED, Frequency.ANNUAL),
    ],
)
def test_z_spread_of_a_bond_priced_off_its_own_curve_is_zero(
    compounding: Compounding, frequency: Frequency
) -> None:
    """The defining identity: no spread is needed to reprice what the curve already prices."""
    curve = _curve()
    bond = _bond()
    price = clean_price_from_curve(bond, curve, REFERENCE)
    spread = z_spread(bond, curve, REFERENCE, price, compounding=compounding, frequency=frequency)
    assert spread == pytest.approx(0.0, abs=1e-12)


def test_z_spread_is_positive_when_the_bond_is_cheap() -> None:
    curve = _curve()
    bond = _bond()
    price = clean_price_from_curve(bond, curve, REFERENCE)
    spread = z_spread(
        bond,
        curve,
        REFERENCE,
        price - 1.0,
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
    )
    assert spread > 0.0


def test_z_spread_round_trips_through_the_price() -> None:
    from bondlab.pricing.curve_pricing import (  # noqa: PLC0415
        leg_present_value_with_spread,
        remaining_leg,
    )

    curve = _curve()
    bond = _bond()
    target = clean_price_from_curve(bond, curve, REFERENCE) - 2.5
    spread = z_spread(
        bond,
        curve,
        REFERENCE,
        target,
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
    )
    reprice = leg_present_value_with_spread(
        remaining_leg(bond, REFERENCE),
        curve,
        REFERENCE,
        spread,
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
    ) - bond.accrued_interest(REFERENCE)
    assert reprice == pytest.approx(target, abs=1e-10)


def test_z_spread_tracks_a_parallel_curve_shift() -> None:
    """A price struck off a curve 50bp higher needs a +50bp Z-spread against the base.

    Sign matters and is easy to invert: the shifted curve discounts harder, so the price
    is lower, so the base curve needs a positive spread to reach it.
    """
    base = _curve()
    shifted = _curve(0.005)
    bond = _bond()
    price = clean_price_from_curve(bond, shifted, REFERENCE)
    spread = z_spread(
        bond,
        base,
        REFERENCE,
        price,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    )
    assert spread == pytest.approx(0.005, abs=1e-9)


# --- benchmark spreads -----------------------------------------------------


def test_g_spread_is_the_yield_less_the_interpolated_government_yield() -> None:
    dates = [REFERENCE + timedelta(days=365 * y) for y in (5, 10)]
    yields = [0.0450, 0.0470]
    maturity = REFERENCE + timedelta(days=2737)
    # Linear in ACT/365 time between the 5y and 10y points, derived here rather than
    # assumed to be the midpoint -- 2737 days is 7.4986 years, not 7.5.
    t_target, t_5, t_10 = 2737 / 365.0, 5.0, 10.0
    benchmark = yields[0] + (yields[1] - yields[0]) * (t_target - t_5) / (t_10 - t_5)
    result = g_spread(0.0530, maturity, dates, yields, REFERENCE, Act365Fixed())
    assert result == pytest.approx(0.0530 - benchmark, abs=1e-14)


def test_i_spread_uses_the_same_construction_against_the_swap_curve() -> None:
    dates = [REFERENCE + timedelta(days=365 * y) for y in (5, 10)]
    maturity = REFERENCE + timedelta(days=int(365 * 7.5))
    assert i_spread(0.0530, maturity, dates, [0.0440, 0.0460], REFERENCE, Act365Fixed()) > (
        g_spread(0.0530, maturity, dates, [0.0450, 0.0470], REFERENCE, Act365Fixed())
    )


def test_benchmark_spread_needs_at_least_two_points() -> None:
    with pytest.raises(ValueError, match="at least two benchmark points"):
        g_spread(
            0.05,
            REFERENCE + timedelta(days=3650),
            [REFERENCE + timedelta(days=365)],
            [0.04],
            REFERENCE,
            Act365Fixed(),
        )


def test_benchmark_spread_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="benchmark_dates has 2 entries"):
        g_spread(
            0.05,
            REFERENCE + timedelta(days=3650),
            [REFERENCE + timedelta(days=365), REFERENCE + timedelta(days=730)],
            [0.04],
            REFERENCE,
            Act365Fixed(),
        )


# --- asset swap ------------------------------------------------------------


def test_asset_swap_spread_is_zero_at_the_curve_price() -> None:
    curve = _curve()
    bond = _bond()
    price = clean_price_from_curve(bond, curve, REFERENCE)
    spread = asset_swap_spread(
        bond,
        curve,
        REFERENCE,
        price,
        floating_frequency=Frequency.QUARTERLY,
        floating_day_count=Act360(),
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    assert spread == pytest.approx(0.0, abs=1e-12)


def test_asset_swap_spread_is_positive_when_the_bond_is_cheap() -> None:
    curve = _curve()
    bond = _bond()
    price = clean_price_from_curve(bond, curve, REFERENCE)
    spread = asset_swap_spread(
        bond,
        curve,
        REFERENCE,
        price - 1.5,
        floating_frequency=Frequency.QUARTERLY,
        floating_day_count=Act360(),
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    assert spread > 0.0


def test_asset_swap_and_z_spread_diverge_away_from_par() -> None:
    """ASW is quoted on a par notional; Z-spread on the dirty price. They differ."""
    curve = _curve()
    premium = FixedRateBond.us_treasury(
        issue_date=REFERENCE, maturity_date=date(2036, 8, 3), coupon_rate=0.09
    )
    price = clean_price_from_curve(premium, curve, REFERENCE) - 1.0
    asw = asset_swap_spread(
        premium,
        curve,
        REFERENCE,
        price,
        floating_frequency=Frequency.QUARTERLY,
        floating_day_count=Act360(),
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    zsp = z_spread(
        premium,
        curve,
        REFERENCE,
        price,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    )
    assert asw != pytest.approx(zsp, rel=1e-3)
    assert asw > 0.0
    assert zsp > 0.0


# --- floating rate notes ---------------------------------------------------


def _frn(quoted_margin: float = 0.0050, current_fixing: float = 0.0430) -> FloatingRateNote:
    schedule = Schedule.generate(
        effective_date=date(2026, 5, 3),
        maturity_date=date(2031, 5, 3),
        frequency=Frequency.QUARTERLY,
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        termination_business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=False,
        first_coupon_date=None,
        penultimate_coupon_date=None,
    )
    return FloatingRateNote(
        schedule=schedule,
        day_count=Act360(),
        quoted_margin=quoted_margin,
        current_fixing=current_fixing,
        notionals=tuple([100.0] * len(schedule.periods)),
        redemption=100.0,
        face=100.0,
        settlement_days=2,
        ex_dividend_days=0,
        calendar=UnitedStates(),
        cap=None,
        floor=None,
    )


def test_frn_accrued_interest_uses_the_known_current_fixing() -> None:
    note = _frn()
    settlement = date(2026, 7, 3)
    period = note.schedule.period_containing(settlement)
    assert period is not None
    earned = Act360().year_fraction(
        period.accrual_start, settlement, period.coupon_period(Frequency.QUARTERLY)
    )
    assert note.accrued_interest(settlement) == pytest.approx(
        100.0 * (0.0430 + 0.0050) * earned, abs=1e-12
    )


def test_frn_discount_margin_round_trips() -> None:
    curve = _curve()
    note = _frn()
    settlement = date(2026, 8, 3)
    for target_margin in (0.0010, 0.0050, 0.0125):
        dirty = dirty_price_from_discount_margin(note, curve, settlement, target_margin)
        clean = dirty - note.accrued_interest(settlement)
        solved = discount_margin(note, curve, settlement, clean)
        assert solved == pytest.approx(target_margin, abs=1e-10)


def test_frn_priced_at_its_quoted_margin_trades_close_to_par() -> None:
    """An FRN discounted at its own quoted margin prices at par by construction."""
    curve = _curve()
    note = _frn(quoted_margin=0.0050, current_fixing=0.0430)
    settlement = date(2026, 5, 3)
    dirty = dirty_price_from_discount_margin(note, curve, settlement, 0.0050)
    assert dirty == pytest.approx(100.0, abs=1e-9)


def test_frn_discount_margin_equals_quoted_margin_at_par() -> None:
    curve = _curve()
    note = _frn(quoted_margin=0.0050, current_fixing=0.0430)
    settlement = date(2026, 5, 3)
    assert discount_margin(note, curve, settlement, 100.0) == pytest.approx(0.0050, abs=1e-10)


def test_frn_projects_forwards_off_the_curve_for_future_periods() -> None:
    curve = _curve()
    note = _frn()
    settlement = date(2026, 8, 3)
    flows = projected_cashflows(note, curve, settlement)
    rates = [f.rate for f in flows.flows if f.rate is not None]
    assert len(rates) == len([p for p in note.schedule.periods if p.payment_date > settlement])
    assert all(0.0 < r < 0.20 for r in rates)


def test_frn_cap_binds_on_projected_coupons() -> None:
    curve = _curve()
    capped = FloatingRateNote(
        schedule=_frn().schedule,
        day_count=Act360(),
        quoted_margin=0.0050,
        current_fixing=0.0430,
        notionals=tuple([100.0] * len(_frn().schedule.periods)),
        redemption=100.0,
        face=100.0,
        settlement_days=2,
        ex_dividend_days=0,
        calendar=UnitedStates(),
        cap=0.02,
        floor=None,
    )
    flows = projected_cashflows(capped, curve, date(2026, 8, 3))
    assert all(f.rate is None or f.rate <= 0.02 + 1e-15 for f in flows.flows)


def test_frn_rejects_a_cap_below_its_floor() -> None:
    schedule = _frn().schedule
    with pytest.raises(ValueError, match="below the floor"):
        FloatingRateNote(
            schedule=schedule,
            day_count=Act360(),
            quoted_margin=0.005,
            current_fixing=0.043,
            notionals=tuple([100.0] * len(schedule.periods)),
            redemption=100.0,
            face=100.0,
            settlement_days=2,
            ex_dividend_days=0,
            calendar=UnitedStates(),
            cap=0.01,
            floor=0.03,
        )


def test_z_spread_and_yield_agree_on_a_flat_curve() -> None:
    """On a flat curve, curve pricing and yield pricing must coincide, so Z-spread = 0."""
    pillars = [REFERENCE + timedelta(days=int(365 * y)) for y in (1, 5, 10, 20)]
    flat = DiscountCurve.from_zero_rates(
        reference_date=REFERENCE,
        pillar_dates=pillars,
        zero_rates=[0.05] * 4,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=MonotoneConvex(),
    )
    bond = _bond()
    price = clean_price_from_curve(bond, flat, REFERENCE)
    ytm = yield_from_clean_price(bond, REFERENCE, price, STREET)
    # A flat 5% continuous curve is a 5.06% semiannual yield, up to day-count differences.
    assert ytm == pytest.approx(2 * (pow(2.718281828459045, 0.05 / 2) - 1), rel=2e-3)
    assert z_spread(
        bond,
        flat,
        REFERENCE,
        price,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    ) == pytest.approx(0.0, abs=1e-12)
