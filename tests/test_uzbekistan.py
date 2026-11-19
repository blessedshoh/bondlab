"""Uzbek government securities, against the Central Bank's published auction terms.

Every expected value in the golden fixture is copied from a CBU auction announcement,
not produced by this library. The coupon schedule test is the load-bearing one: it is
the reason :mod:`bondlab.markets.uzbekistan` exists at all.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from bondlab import (
    Act365Fixed,
    BusinessDayConvention,
    Compounding,
    DateGeneration,
    Frequency,
    Schedule,
    Uzbekistan,
    analytic_risk,
    clean_price_from_curve,
    clean_price_from_yield,
    yield_from_clean_price,
    z_spread,
)
from bondlab.curves.nelson_siegel import NelsonSiegel
from bondlab.markets.uzbekistan import (
    UZ_COUPON_PERIOD_DAYS,
    UZ_NOMINAL_SUM,
    UZ_SETTLEMENT_DAYS,
    uz_bill_price_from_yield,
    uz_bill_yield_from_price,
    uz_coupon_schedule,
    uz_treasury_bill,
    uz_treasury_bond,
    uz_yield_convention,
)

GOLDEN = Path(__file__).parent / "golden"


def _auctions() -> dict[str, dict[str, str]]:
    with (GOLDEN / "uz_umfs_auctions.csv").open(encoding="utf-8") as fh:
        return {row["security"]: row for row in csv.DictReader(fh)}


AUCTIONS = _auctions()
BOND_28044 = AUCTIONS["28044UMFS"]
BILL_2411 = AUCTIONS["2411UMFS"]


# --- the schedule ----------------------------------------------------------


@pytest.mark.golden
def test_coupon_schedule_reproduces_the_published_dates_exactly() -> None:
    """The whole reason this module exists.

    All six coupon dates of 28044UMFS come from the Central Bank's auction
    announcement. Nothing here is derived from bondlab.
    """
    expected = [date.fromisoformat(d) for d in BOND_28044["coupon_dates"].split(";")]
    schedule = uz_coupon_schedule(
        value_date=date.fromisoformat(BOND_28044["value_date"]),
        redemption_date=date.fromisoformat(BOND_28044["redemption_date"]),
    )
    assert list(schedule.accrual_dates[1:]) == expected


@pytest.mark.golden
def test_tenor_in_days_matches_the_announcement() -> None:
    value = date.fromisoformat(BOND_28044["value_date"])
    redemption = date.fromisoformat(BOND_28044["redemption_date"])
    assert (redemption - value).days == int(BOND_28044["tenor_days"])


@pytest.mark.golden
def test_settlement_lag_carries_the_auction_date_to_the_published_value_date() -> None:
    """An independent check on T+2: it must land exactly on the published value date."""
    bond = uz_treasury_bond(
        value_date=date.fromisoformat(BOND_28044["value_date"]),
        redemption_date=date.fromisoformat(BOND_28044["redemption_date"]),
        coupon_rate=float(BOND_28044["coupon_rate"]),
    )
    auction = date.fromisoformat(BOND_28044["auction_date"])
    assert bond.settlement_date(auction) == date.fromisoformat(BOND_28044["value_date"])
    assert bond.settlement_days == UZ_SETTLEMENT_DAYS == 2


def test_regular_periods_are_exactly_182_days_and_the_last_absorbs_the_residual() -> None:
    schedule = uz_coupon_schedule(value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3))
    lengths = [(p.accrual_end - p.accrual_start).days for p in schedule.periods]
    assert lengths == [182, 182, 182, 182, 182, 185]
    assert sum(lengths) == 1095
    assert [p.is_stub for p in schedule.periods] == [False] * 5 + [True]


def test_the_182_day_roll_preserves_the_weekday_of_the_value_date() -> None:
    """182 days is 26 weeks exactly, which is why the market chose it.

    Every regular coupon inherits the value date's weekday, so a value date on a
    business day means no regular coupon can fall at a weekend. Only the residual final
    period breaks the alignment -- and for 28044UMFS it lands on a Sunday.
    """
    assert UZ_COUPON_PERIOD_DAYS % 7 == 0
    value = date(2026, 6, 4)
    schedule = uz_coupon_schedule(value_date=value, redemption_date=date(2029, 6, 3))
    regular = schedule.accrual_dates[1:-1]
    assert all(d.weekday() == value.weekday() for d in regular)
    assert all(d.weekday() < 5 for d in regular)
    # The final period is the exception, and its payment is rolled forward.
    final = schedule.periods[-1]
    assert final.accrual_end.weekday() == 6  # Sunday
    assert final.payment_date > final.accrual_end
    assert Uzbekistan().is_business_day(final.payment_date)


def test_a_calendar_month_roll_disagrees_from_the_third_coupon() -> None:
    """Records the bug this module fixes, so it cannot silently come back.

    The generic month-based schedule is right for a US Treasury and wrong here. It
    agrees on the first two coupons and drifts thereafter, by up to four days.
    """
    value, redemption = date(2026, 6, 4), date(2029, 6, 3)
    published = [date.fromisoformat(d) for d in BOND_28044["coupon_dates"].split(";")]
    monthly = Schedule.generate(
        effective_date=value,
        maturity_date=redemption,
        frequency=Frequency.SEMIANNUAL,
        calendar=Uzbekistan(),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        termination_business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=True,
        first_coupon_date=None,
        penultimate_coupon_date=None,
    )
    rolled = list(monthly.accrual_dates[1:])
    assert rolled[:2] == published[:2]
    assert rolled[2:] != published[2:]
    worst = max(abs((a - b).days) for a, b in zip(rolled, published, strict=True))
    assert worst == 3


def test_an_exact_multiple_of_the_period_gives_no_stub() -> None:
    schedule = uz_coupon_schedule(
        value_date=date(2026, 6, 4), redemption_date=date(2026, 6, 4) + timedelta(days=364)
    )
    assert [(p.accrual_end - p.accrual_start).days for p in schedule.periods] == [182, 182]
    assert not any(p.is_stub for p in schedule.periods)


def test_a_reversed_or_degenerate_term_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not follow the value date"):
        uz_coupon_schedule(value_date=date(2026, 6, 4), redemption_date=date(2026, 6, 4))
    with pytest.raises(ValueError, match="coupon_period_days must be positive"):
        uz_coupon_schedule(
            value_date=date(2026, 6, 4),
            redemption_date=date(2029, 6, 3),
            coupon_period_days=0,
        )


# --- the bond --------------------------------------------------------------


def test_coupon_amounts_follow_the_period_length_not_a_flat_half_year() -> None:
    """Coupon size follows the period length, not a flat half-year.

    ACT/365F on a 182-day period is not half the annual coupon, and the 185-day final
    period pays more than the regular ones. Both follow from the fixed-day roll.
    """
    bond = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    coupons = [bond.period_coupon(i) for i in range(len(bond.schedule.periods))]
    assert coupons[0] == pytest.approx(100.0 * 0.13 * 182 / 365, abs=1e-12)
    assert coupons[-1] == pytest.approx(100.0 * 0.13 * 185 / 365, abs=1e-12)
    assert coupons[-1] > coupons[0]
    assert coupons[0] != pytest.approx(0.13 * 100.0 / 2, abs=1e-6)


def test_price_and_yield_round_trip() -> None:
    bond = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    convention = uz_yield_convention()
    settlement = date(2026, 9, 15)
    for ytm in (0.09, 0.115, 0.13, 0.18):
        price = clean_price_from_yield(bond, settlement, ytm, convention)
        assert price > 0.0
        assert yield_from_clean_price(bond, settlement, price, convention) == pytest.approx(
            ytm, abs=1e-12
        )


def test_accrued_interest_is_zero_on_the_value_date_and_on_a_coupon_date() -> None:
    bond = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    assert bond.accrued_interest(date(2026, 6, 4)) == 0.0
    assert bond.accrued_interest(date(2026, 12, 3)) == 0.0


def test_accrued_interest_matches_the_hand_calculation() -> None:
    """ACT/365F: AI = N * c * days/365, on the 182-day period starting at the value date."""
    bond = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    settlement = date(2026, 9, 15)
    days = (settlement - date(2026, 6, 4)).days
    assert days == 103
    assert bond.accrued_interest(settlement) == pytest.approx(100.0 * 0.13 * 103 / 365, abs=1e-12)


def test_risk_measures_are_positive_and_shorter_than_the_tenor() -> None:
    bond = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    risk = analytic_risk(bond, date(2026, 9, 15), 0.13, uz_yield_convention())
    assert 0.0 < risk.modified_duration < 3.0
    assert risk.convexity > 0.0
    assert risk.dv01 > 0.0


def test_working_in_sum_per_security_scales_linearly() -> None:
    """The quotation basis is a presentation choice; it must not change the yield."""
    per_hundred = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    per_security = uz_treasury_bond(
        value_date=date(2026, 6, 4),
        redemption_date=date(2029, 6, 3),
        coupon_rate=0.13,
        face=float(UZ_NOMINAL_SUM),
    )
    settlement = date(2026, 9, 15)
    convention = uz_yield_convention()
    small = clean_price_from_yield(per_hundred, settlement, 0.12, convention)
    large = clean_price_from_yield(per_security, settlement, 0.12, convention)
    assert large == pytest.approx(small * UZ_NOMINAL_SUM / 100.0, rel=1e-12)
    assert yield_from_clean_price(per_security, settlement, large, convention) == pytest.approx(
        0.12, abs=1e-12
    )


# --- the bill --------------------------------------------------------------


@pytest.mark.golden
def test_bill_tenor_matches_the_announcement() -> None:
    value = date.fromisoformat(BILL_2411["value_date"])
    redemption = date.fromisoformat(BILL_2411["redemption_date"])
    assert (redemption - value).days == int(BILL_2411["tenor_days"]) == 364


def test_bill_price_and_yield_are_exact_inverses() -> None:
    value, redemption = date(2025, 1, 16), date(2026, 1, 15)
    for annual_yield in (0.1150, 0.1280, 0.16, 0.22):
        price = uz_bill_price_from_yield(
            value_date=value, redemption_date=redemption, annual_yield=annual_yield
        )
        assert uz_bill_yield_from_price(
            value_date=value, redemption_date=redemption, price=price
        ) == pytest.approx(annual_yield, abs=1e-14)


def test_bill_price_matches_its_closed_form() -> None:
    """P = N / (1 + y*d/365), derived here rather than taken from the implementation."""
    value, redemption = date(2025, 1, 16), date(2026, 1, 15)
    expected = 100.0 / (1.0 + 0.1280 * 364 / 365)
    assert uz_bill_price_from_yield(
        value_date=value, redemption_date=redemption, annual_yield=0.1280
    ) == pytest.approx(expected, abs=1e-13)


def test_bill_trades_at_a_discount_and_carries_no_accrued_interest() -> None:
    bill = uz_treasury_bill(value_date=date(2025, 1, 16), redemption_date=date(2026, 1, 15))
    assert bill.accrued_interest(date(2025, 6, 1)) == 0.0
    price = uz_bill_price_from_yield(
        value_date=date(2025, 1, 16), redemption_date=date(2026, 1, 15), annual_yield=0.128
    )
    assert price < 100.0


def test_bill_rejects_a_non_positive_price_or_reversed_dates() -> None:
    with pytest.raises(ValueError, match="price must be positive"):
        uz_bill_yield_from_price(
            value_date=date(2025, 1, 16), redemption_date=date(2026, 1, 15), price=0.0
        )
    with pytest.raises(ValueError, match="does not follow the value date"):
        uz_bill_price_from_yield(
            value_date=date(2026, 1, 15), redemption_date=date(2025, 1, 16), annual_yield=0.1
        )


# --- the CBU Nelson-Siegel curve ------------------------------------------


CURVE = NelsonSiegel(beta0=0.145, beta1=-0.025, beta2=0.030, decay=0.60)


def test_zero_curve_is_the_average_of_the_instantaneous_forward() -> None:
    r"""The methodology's own identity: :math:`y(\tau) = \frac1\tau\int_0^\tau f(u)du`.

    Checked by high-order quadrature against the analytic forward, so it verifies the
    two closed forms are consistent rather than that one was used to build the other.
    """
    nodes, weights = np.polynomial.legendre.leggauss(2000)
    for t in (0.05, 0.5, 1.0, 3.0, 10.0, 30.0):
        midpoint = 0.5 * t
        integral = midpoint * float(
            np.dot(weights, CURVE.instantaneous_forwards(midpoint * (nodes + 1.0)))
        )
        assert CURVE.zero_rate(t) == pytest.approx(integral / t, abs=1e-14)


def test_forward_satisfies_the_correct_derivative_identity() -> None:
    r"""The relation the CBU document mis-prints in paragraph 4(a).

    :math:`f(\tau) = -\partial \ln D/\partial\tau = y(\tau) + \tau y'(\tau)` follows from
    :math:`D = e^{-\tau y}`; the printed :math:`-y'/y` does not and is a typo. The
    implementation follows the correct relation.
    """
    h = 1e-6
    for t in (0.5, 3.0, 12.0):
        derivative = (CURVE.zero_rate(t + h) - CURVE.zero_rate(t - h)) / (2 * h)
        assert CURVE.instantaneous_forward(t) == pytest.approx(
            CURVE.zero_rate(t) + t * derivative, abs=1e-9
        )


def test_curve_limits_are_the_beta_parameters() -> None:
    assert CURVE.zero_rate(0.0) == pytest.approx(CURVE.beta0 + CURVE.beta1, abs=1e-15)
    assert CURVE.instantaneous_forward(0.0) == pytest.approx(CURVE.short_rate, abs=1e-15)
    assert CURVE.zero_rate(1e7) == pytest.approx(CURVE.beta0, abs=1e-6)


def test_discount_factors_are_positive_and_decreasing() -> None:
    times = np.linspace(0.01, 30.0, 500)
    factors = CURVE.discount_factors(times)
    assert bool(np.all(factors > 0.0))
    assert bool(np.all(np.diff(factors) < 0.0))


def test_par_yield_of_a_flat_curve_equals_its_level() -> None:
    r"""A closed-form check: with no slope or curvature the par yield is the flat rate.

    For a flat continuous curve :math:`D(u)=e^{-ru}`, the annuity is
    :math:`(1-e^{-r\\tau})/r`, so :math:`\\mathrm{Par}(\\tau) = r` for every maturity.
    """
    flat = NelsonSiegel(beta0=0.12, beta1=0.0, beta2=0.0, decay=0.5)
    for t in (0.5, 2.0, 10.0, 30.0):
        assert flat.par_yield(t) == pytest.approx(0.12, abs=1e-12)


def test_par_yield_is_between_the_short_and_long_zero_on_a_rising_curve() -> None:
    assert CURVE.beta1 < 0.0  # upward sloping
    for t in (1.0, 5.0, 20.0):
        assert CURVE.short_rate < CURVE.par_yield(t) < CURVE.zero_rate(t) + 1e-9


def test_curve_rejects_a_non_positive_decay_and_offers_the_conversion() -> None:
    with pytest.raises(ValueError, match="with_time_scale"):
        NelsonSiegel(beta0=0.1, beta1=0.0, beta2=0.0, decay=0.0)


def test_time_scale_parameterisation_is_the_reciprocal() -> None:
    """Paragraph 5(a) writes lambda as a time scale; 5(c) as a rate. They are inverses."""
    from_scale = NelsonSiegel.with_time_scale(
        beta0=0.145, beta1=-0.025, beta2=0.030, time_scale=1.0 / 0.6
    )
    assert from_scale == CURVE
    assert from_scale.time_scale == pytest.approx(1.0 / 0.6, rel=1e-15)


def test_fit_recovers_parameters_it_generated_with_the_decay_fixed() -> None:
    """With lambda fixed the fit is linear, so recovery must be to machine precision."""
    times = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10], dtype=np.float64)
    fitted = NelsonSiegel.fit(times.tolist(), CURVE.zero_rates(times).tolist(), decay=CURVE.decay)
    assert fitted.beta0 == pytest.approx(CURVE.beta0, abs=1e-12)
    assert fitted.beta1 == pytest.approx(CURVE.beta1, abs=1e-12)
    assert fitted.beta2 == pytest.approx(CURVE.beta2, abs=1e-12)


def test_fit_recovers_parameters_with_the_decay_free() -> None:
    times = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30], dtype=np.float64)
    fitted = NelsonSiegel.fit(times.tolist(), CURVE.zero_rates(times).tolist())
    for t in times:
        assert fitted.zero_rate(float(t)) == pytest.approx(CURVE.zero_rate(float(t)), abs=1e-8)


def test_fit_rejects_misaligned_or_empty_input() -> None:
    with pytest.raises(ValueError, match="times has shape"):
        NelsonSiegel.fit([1.0, 2.0], [0.1])
    with pytest.raises(ValueError, match="at least one observation"):
        NelsonSiegel.fit([], [])
    with pytest.raises(ValueError, match="every maturity must be positive"):
        NelsonSiegel.fit([0.0, 1.0], [0.1, 0.1])


# --- the curve and the bonds together --------------------------------------


def test_sampled_curve_reproduces_the_parametric_one_at_its_pillars() -> None:
    reference = date(2026, 8, 3)
    pillars = [reference + timedelta(days=round(365 * y)) for y in (0.25, 0.5, 1, 2, 3, 5, 7, 10)]
    curve = CURVE.to_discount_curve(reference_date=reference, pillar_dates=pillars)
    for pillar in pillars:
        t = curve.time_to(pillar)
        assert curve.df(pillar) == pytest.approx(CURVE.discount_factor(t), rel=1e-13)
        assert curve.zero_rate(
            pillar, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
        ) == pytest.approx(CURVE.zero_rate(t), abs=1e-13)


def test_a_uz_bond_priced_off_the_cbu_curve_has_zero_z_spread() -> None:
    """The two halves of this module have to meet: instrument, curve, and no residual."""
    reference = date(2026, 8, 3)
    pillars = [reference + timedelta(days=round(365 * y)) for y in (0.25, 0.5, 1, 2, 3, 5, 7, 10)]
    curve = CURVE.to_discount_curve(reference_date=reference, pillar_dates=pillars)
    bond = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    price = clean_price_from_curve(bond, curve, reference)
    assert price > 0.0
    assert z_spread(
        bond,
        curve,
        reference,
        price,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    ) == pytest.approx(0.0, abs=1e-11)


def test_the_curve_is_quoted_continuously_and_the_bond_semiannually() -> None:
    """Two different bases for the same market; the library never conflates them."""
    reference = date(2026, 8, 3)
    pillars = [reference + timedelta(days=round(365 * y)) for y in (1, 2, 3, 5)]
    curve = CURVE.to_discount_curve(reference_date=reference, pillar_dates=pillars)
    pillar = pillars[2]
    continuous = curve.zero_rate(
        pillar, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
    )
    semiannual = curve.zero_rate(
        pillar, compounding=Compounding.COMPOUNDED, frequency=Frequency.SEMIANNUAL
    )
    assert semiannual > continuous
    assert uz_yield_convention().compounding is Compounding.COMPOUNDED
    assert uz_yield_convention().frequency is Frequency.SEMIANNUAL


def test_the_uz_calendar_is_used_throughout() -> None:
    bond = uz_treasury_bond(
        value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
    )
    assert bond.calendar.name == "Uzbekistan"
    assert bond.schedule.calendar.name == "Uzbekistan"
    assert isinstance(bond.day_count, Act365Fixed)
