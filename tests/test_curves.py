"""Curves: interpolation properties, discounting identities, and the bootstrap."""

from datetime import date, timedelta

import numpy as np
import pytest

from bondlab import (
    Act360,
    Act365Fixed,
    BondQuote,
    Compounding,
    DepositQuote,
    DiscountCurve,
    FixedRateBond,
    Frequency,
    LinearOnLogDiscount,
    LinearOnZeroRate,
    MonotoneConvex,
    MonotoneCubicSpline,
    NaturalCubicSpline,
    ParSwapQuote,
    UnitedStates,
    bootstrap,
)
from bondlab.curves.bootstrap import BootstrapInstrument
from bondlab.curves.discount_curve import discount_from_rate, rate_from_discount
from bondlab.curves.interpolation import ForwardCurve, InterpolationScheme
from bondlab.time.conventions import BusinessDayConvention

SCHEMES: tuple[InterpolationScheme, ...] = (
    LinearOnLogDiscount(),
    LinearOnZeroRate(),
    MonotoneConvex(),
    NaturalCubicSpline(),
    MonotoneCubicSpline(),
)
REFERENCE = date(2026, 8, 3)
PILLAR_YEARS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
ZERO_RATES = (0.0425, 0.0430, 0.0440, 0.0445, 0.0450, 0.0455, 0.0460, 0.0465, 0.0472, 0.0470)


def _pillars() -> list[date]:
    return [REFERENCE + timedelta(days=int(365 * y)) for y in PILLAR_YEARS]


def _curve(scheme: InterpolationScheme) -> DiscountCurve:
    return DiscountCurve.from_zero_rates(
        reference_date=REFERENCE,
        pillar_dates=_pillars(),
        zero_rates=list(ZERO_RATES),
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=scheme,
    )


# --- rate/discount conversions ---------------------------------------------


@pytest.mark.parametrize(
    "compounding", [Compounding.SIMPLE, Compounding.COMPOUNDED, Compounding.CONTINUOUS]
)
@pytest.mark.parametrize("frequency", [Frequency.ANNUAL, Frequency.SEMIANNUAL])
def test_rate_and_discount_are_exact_inverses(
    compounding: Compounding, frequency: Frequency
) -> None:
    for rate in (-0.005, 0.0, 0.02, 0.075):
        for t in (0.25, 1.0, 7.5, 30.0):
            factor = discount_from_rate(rate, t, compounding, frequency)
            assert rate_from_discount(factor, t, compounding, frequency) == pytest.approx(
                rate, abs=1e-13
            )


def test_zero_rate_at_the_reference_date_is_rejected_as_zero_over_zero() -> None:
    curve = _curve(LinearOnLogDiscount())
    with pytest.raises(ValueError, match=r"0/0"):
        curve.zero_rate(REFERENCE, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL)


def test_discount_factor_at_the_reference_date_is_exactly_one() -> None:
    assert _curve(LinearOnLogDiscount()).df(REFERENCE) == 1.0


def test_df_takes_no_convention_but_zero_rate_requires_one() -> None:
    """A discount factor has no compounding; a zero rate does not exist without one."""
    curve = _curve(LinearOnLogDiscount())
    pillar = curve.pillar_dates[6]
    factor = curve.df(pillar)
    continuous = curve.zero_rate(
        pillar, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
    )
    semiannual = curve.zero_rate(
        pillar, compounding=Compounding.COMPOUNDED, frequency=Frequency.SEMIANNUAL
    )
    assert continuous != semiannual
    t = curve.time_to(pillar)
    assert discount_from_rate(
        continuous, t, Compounding.CONTINUOUS, Frequency.ANNUAL
    ) == pytest.approx(factor, rel=1e-14)
    assert discount_from_rate(
        semiannual, t, Compounding.COMPOUNDED, Frequency.SEMIANNUAL
    ) == pytest.approx(factor, rel=1e-14)


# --- interpolation properties ----------------------------------------------


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.name)
def test_every_scheme_reproduces_its_pillars_exactly(scheme: InterpolationScheme) -> None:
    curve = _curve(scheme)
    for pillar, expected_log in zip(curve.pillar_dates, curve.pillar_log_discounts, strict=True):
        assert curve.df(pillar) == pytest.approx(float(np.exp(expected_log)), rel=1e-14)


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.name)
def test_discount_factors_decrease_with_maturity(scheme: InterpolationScheme) -> None:
    curve = _curve(scheme)
    dates = [REFERENCE + timedelta(days=d) for d in range(1, 365 * 32, 37)]
    factors = curve.discount_factors(dates)
    assert bool(np.all(np.diff(factors) < 0.0))
    assert bool(np.all(factors > 0.0))
    assert bool(np.all(factors <= 1.0))


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.name)
def test_array_and_scalar_discount_factors_agree(scheme: InterpolationScheme) -> None:
    curve = _curve(scheme)
    dates = [REFERENCE + timedelta(days=d) for d in (1, 100, 900, 4000, 11000)]
    array = curve.discount_factors(dates)
    for d, value in zip(dates, array, strict=True):
        assert curve.df(d) == pytest.approx(float(value), rel=1e-15)


def test_monotone_convex_keeps_forwards_positive() -> None:
    """The positivity guarantee Hagan-West claim, checked on the instantaneous forward."""
    from bondlab.curves.interpolation import MonotoneConvex as Scheme  # noqa: PLC0415

    times = np.asarray(PILLAR_YEARS, dtype=np.float64)
    log_discounts = -np.asarray(ZERO_RATES, dtype=np.float64) * times
    fitted = Scheme().fit(times, log_discounts)
    assert isinstance(fitted, ForwardCurve)
    forwards = [fitted.instantaneous_forward(float(t)) for t in np.linspace(1e-4, 30.0, 5000)]
    assert min(forwards) >= 0.0


def test_monotone_convex_keeps_forwards_positive_on_a_hostile_curve() -> None:
    """A steeply inverted front end is where naive schemes manufacture negative forwards."""
    from bondlab.curves.interpolation import MonotoneConvex as Scheme  # noqa: PLC0415

    times = np.asarray([0.25, 0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    zeros = np.asarray([0.090, 0.070, 0.045, 0.035, 0.033, 0.034], dtype=np.float64)
    fitted = Scheme().fit(times, -zeros * times)
    assert isinstance(fitted, ForwardCurve)
    forwards = [fitted.instantaneous_forward(float(t)) for t in np.linspace(1e-4, 10.0, 5000)]
    assert min(forwards) >= 0.0


def test_monotone_convex_reproduces_every_discrete_forward() -> None:
    """G(1) = 0 in every Hagan-West region is exactly this property."""
    from bondlab.curves.interpolation import MonotoneConvex as Scheme  # noqa: PLC0415

    times = np.asarray(PILLAR_YEARS, dtype=np.float64)
    log_discounts = -np.asarray(ZERO_RATES, dtype=np.float64) * times
    fitted = Scheme().fit(times, log_discounts)
    for t, expected in zip(times, log_discounts, strict=True):
        assert fitted.log_discount(float(t)) == pytest.approx(float(expected), abs=1e-14)


def test_monotone_cubic_spline_does_not_overshoot_a_monotone_input() -> None:
    """Fritsch-Carlson: monotone in gives monotone out, with no overshoot."""
    from bondlab.curves.interpolation import MonotoneCubicSpline as Scheme  # noqa: PLC0415

    times = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    zeros = np.asarray([0.02, 0.02, 0.02, 0.05, 0.05], dtype=np.float64)
    fitted = Scheme().fit(times, -zeros * times)
    sampled = np.linspace(1.0, 5.0, 400)
    implied = np.asarray([-fitted.log_discount(float(t)) / t for t in sampled])
    assert implied.min() >= 0.02 - 1e-12
    assert implied.max() <= 0.05 + 1e-12


def test_interpolation_rejects_unordered_pillars() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        LinearOnLogDiscount().fit(np.asarray([1.0, 0.5, 2.0]), np.asarray([-0.04, -0.02, -0.08]))


def test_interpolation_rejects_a_non_positive_pillar_time() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        LinearOnLogDiscount().fit(np.asarray([0.0, 1.0]), np.asarray([0.0, -0.04]))


def test_curve_rejects_a_non_positive_discount_factor() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        DiscountCurve.from_discount_factors(
            reference_date=REFERENCE,
            pillar_dates=[REFERENCE + timedelta(days=365)],
            discount_factors=[-0.5],
            day_count=Act365Fixed(),
            scheme=LinearOnLogDiscount(),
        )


def test_forward_rate_is_consistent_with_the_discount_factor_ratio() -> None:
    curve = _curve(MonotoneConvex())
    start = REFERENCE + timedelta(days=1000)
    end = REFERENCE + timedelta(days=1400)
    forward = curve.forward_rate(
        start, end, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
    )
    span = curve.time_to(end) - curve.time_to(start)
    assert curve.df(end) / curve.df(start) == pytest.approx(
        float(np.exp(-forward * span)), rel=1e-14
    )


def test_forward_rate_rejects_a_reversed_interval() -> None:
    curve = _curve(LinearOnLogDiscount())
    with pytest.raises(ValueError, match="to follow start"):
        curve.forward_rate(
            REFERENCE + timedelta(days=400),
            REFERENCE + timedelta(days=100),
            compounding=Compounding.CONTINUOUS,
            frequency=Frequency.ANNUAL,
        )


# --- bootstrap -------------------------------------------------------------


def _instruments() -> list[BootstrapInstrument]:
    deposits = [
        DepositQuote(maturity_date=REFERENCE + timedelta(days=days), rate=rate, day_count=Act360())
        for days, rate in ((30, 0.0425), (91, 0.0430), (182, 0.0435))
    ]
    bonds = [
        BondQuote(
            bond=FixedRateBond.us_treasury(
                issue_date=REFERENCE,
                maturity_date=date(REFERENCE.year + years, REFERENCE.month, REFERENCE.day),
                coupon_rate=coupon,
            ),
            clean_price=100.0,
            settlement_date=REFERENCE,
        )
        for years, coupon in ((2, 0.0440), (3, 0.0445), (5, 0.0450), (10, 0.0460))
    ]
    return [*deposits, *bonds]


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.name)
def test_bootstrapped_curve_reprices_its_own_inputs(scheme: InterpolationScheme) -> None:
    """The defining property of a bootstrap, and the one non-local schemes break.

    A single sequential pass leaves monotone convex and the splines mispricing by ~1e-4
    because a later pillar moves the curve behind it. The iterative sweep is what brings
    every scheme to the floating-point floor, which on a quotation basis of 100 is a few
    times 1e-13 absolute.
    """
    instruments = _instruments()
    curve = bootstrap(
        reference_date=REFERENCE,
        day_count=Act365Fixed(),
        scheme=scheme,
        instruments=instruments,
    )
    worst = max(abs(i.pricing_error(curve)) for i in instruments)
    assert worst < 1e-11


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.name)
def test_bootstrapped_par_bonds_price_to_par(scheme: InterpolationScheme) -> None:
    from bondlab import clean_price_from_curve  # noqa: PLC0415

    curve = bootstrap(
        reference_date=REFERENCE,
        day_count=Act365Fixed(),
        scheme=scheme,
        instruments=_instruments(),
    )
    bond = FixedRateBond.us_treasury(
        issue_date=REFERENCE, maturity_date=date(2036, 8, 3), coupon_rate=0.0460
    )
    assert clean_price_from_curve(bond, curve, REFERENCE) == pytest.approx(100.0, abs=1e-9)


def test_bootstrap_handles_par_swaps() -> None:
    swaps = [
        ParSwapQuote(
            maturity_date=date(REFERENCE.year + years, REFERENCE.month, REFERENCE.day),
            fixed_rate=rate,
            fixed_frequency=Frequency.SEMIANNUAL,
            fixed_day_count=Act360(),
            calendar=UnitedStates(),
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        )
        for years, rate in ((2, 0.0430), (5, 0.0440), (10, 0.0450))
    ]
    curve = bootstrap(
        reference_date=REFERENCE,
        day_count=Act365Fixed(),
        scheme=LinearOnLogDiscount(),
        instruments=swaps,
    )
    assert max(abs(s.pricing_error(curve)) for s in swaps) < 1e-11


def test_bootstrap_rejects_duplicate_pillars() -> None:
    duplicate = DepositQuote(
        maturity_date=REFERENCE + timedelta(days=30), rate=0.05, day_count=Act360()
    )
    with pytest.raises(ValueError, match="both pin the curve at"):
        bootstrap(
            reference_date=REFERENCE,
            day_count=Act365Fixed(),
            scheme=LinearOnLogDiscount(),
            instruments=[duplicate, duplicate],
        )


def test_bootstrap_rejects_no_instruments() -> None:
    with pytest.raises(ValueError, match="at least one instrument"):
        bootstrap(
            reference_date=REFERENCE,
            day_count=Act365Fixed(),
            scheme=LinearOnLogDiscount(),
            instruments=[],
        )


def test_bootstrap_rejects_a_pillar_at_the_reference_date() -> None:
    with pytest.raises(ValueError, match="does not follow the reference date"):
        bootstrap(
            reference_date=REFERENCE,
            day_count=Act365Fixed(),
            scheme=LinearOnLogDiscount(),
            instruments=[DepositQuote(maturity_date=REFERENCE, rate=0.05, day_count=Act360())],
        )
