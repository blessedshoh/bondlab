"""Hull-White lattice calibration, callable bond valuation, and OAS."""

from datetime import date, timedelta

import numpy as np
import pytest

from bondlab import (
    Act365Fixed,
    CallableBond,
    Compounding,
    DiscountCurve,
    ExerciseRight,
    FixedRateBond,
    Frequency,
    HullWhite1F,
    MonotoneConvex,
    TrinomialLattice,
    build_lattice_for,
    clean_price_from_curve,
    effective_convexity,
    effective_duration,
    lattice_clean_price,
    lattice_dirty_price,
    oas_from_clean_price,
)
from bondlab.models.trinomial import build_time_grid

REFERENCE = date(2026, 8, 3)
PILLAR_YEARS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
ZERO_RATES = (0.0425, 0.0430, 0.0440, 0.0445, 0.0450, 0.0455, 0.0460, 0.0465, 0.0472, 0.0470)


def _curve(shift: float = 0.0) -> DiscountCurve:
    return DiscountCurve.from_zero_rates(
        reference_date=REFERENCE,
        pillar_dates=[REFERENCE + timedelta(days=int(365 * y)) for y in PILLAR_YEARS],
        zero_rates=[z + shift for z in ZERO_RATES],
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=MonotoneConvex(),
    )


def _model(mean_reversion: float = 0.05, volatility: float = 0.011) -> HullWhite1F:
    return HullWhite1F(curve=_curve(), mean_reversion=mean_reversion, volatility=volatility)


def _underlying(coupon: float = 0.055, maturity: date = date(2036, 8, 3)) -> FixedRateBond:
    return FixedRateBond.us_treasury(
        issue_date=REFERENCE, maturity_date=maturity, coupon_rate=coupon
    )


# --- lattice calibration ---------------------------------------------------


@pytest.mark.parametrize("mean_reversion", [0.01, 0.03, 0.10, 0.25])
@pytest.mark.parametrize("volatility", [0.004, 0.011, 0.020])
def test_lattice_reprices_zero_coupon_bonds_to_the_input_curve(
    mean_reversion: float, volatility: float
) -> None:
    """The critical calibration test: Arrow-Debreu prices must sum to the curve's own DF.

    This must hold at **every** slice, not just at the end, and for every parameter
    combination -- if it does not, every derivative priced on the tree inherits an
    arbitrage against the cash curve.
    """
    model = _model(mean_reversion, volatility)
    dates, times = build_time_grid(REFERENCE, [], REFERENCE + timedelta(days=3650), 12)
    lattice = TrinomialLattice.build(model, dates, times)
    for level in range(lattice.slice_count):
        assert lattice.discount_factor(level) == pytest.approx(
            model.curve.df(lattice.dates[level]), abs=1e-8
        )


def test_lattice_probabilities_are_a_valid_distribution() -> None:
    model = _model()
    dates, times = build_time_grid(REFERENCE, [], REFERENCE + timedelta(days=3650), 12)
    lattice = TrinomialLattice.build(model, dates, times)
    for probabilities in lattice.probabilities:
        assert bool(np.all(probabilities >= 0.0))
        assert probabilities.sum(axis=0) == pytest.approx(
            np.ones(probabilities.shape[1]), abs=1e-14
        )


def test_lattice_branching_switches_down_at_the_top_of_the_tree() -> None:
    """Hull's upper branching switch must emerge from the rounding rule, not be imposed."""
    model = _model(mean_reversion=0.25)
    dates, times = build_time_grid(REFERENCE, [], REFERENCE + timedelta(days=3650), 12)
    lattice = TrinomialLattice.build(model, dates, times)
    switched = any(
        bool(np.any(lattice.descendants[m] < np.arange(lattice.j_min[m], lattice.j_max[m] + 1)))
        for m in range(lattice.slice_count - 1)
    )
    assert switched


@pytest.mark.parametrize("mean_reversion", [0.05, 0.10, 0.25])
def test_lattice_node_count_is_bounded_by_mean_reversion(mean_reversion: float) -> None:
    """Mean reversion must bound the tree, or a 30-year lattice is unusable.

    A trinomial tree without a branching switch widens by two nodes at every step, so a
    360-step lattice would carry 721 nodes at the end. Here the width stops growing part
    way in -- sooner the stronger the reversion -- and then stays flat to within one
    node. The residual one-node oscillation is not drift: the time grid alternates 30-
    and 31-day steps, so the space step alternates with it and the rounding boundary
    flips back and forth.
    """
    model = _model(mean_reversion=mean_reversion)
    dates, times = build_time_grid(REFERENCE, [], REFERENCE + timedelta(days=365 * 30), 12)
    lattice = TrinomialLattice.build(model, dates, times)
    widths = [lattice.node_count(m) for m in range(lattice.slice_count)]

    # Growth stops part way in, and nothing later exceeds what was reached by then.
    settled = lattice.slice_count // 2
    assert max(widths[settled:]) == max(widths)
    # Flat thereafter to within the rounding wobble, which is a couple of percent.
    assert min(widths[settled:]) >= 0.95 * max(widths)
    # Far below the 2n + 1 a switch-free tree would produce.
    assert max(widths) < 2 * lattice.slice_count
    # Stronger reversion means a narrower tree.
    assert max(widths) < 4.0 / (mean_reversion / 12.0)


def test_time_grid_contains_every_event_date_exactly() -> None:
    """A Bermudan call valued a slice early is the wrong option."""
    bond = _underlying()
    events = [*bond.schedule.payment_dates, date(2031, 8, 3), date(2032, 2, 3)]
    dates, _ = build_time_grid(REFERENCE, events, bond.maturity_date, 12)
    for event in events:
        if REFERENCE < event <= bond.maturity_date:
            assert event in dates


def test_time_grid_rejects_a_non_positive_step_count() -> None:
    with pytest.raises(ValueError, match="steps_per_year must be positive"):
        build_time_grid(REFERENCE, [], REFERENCE + timedelta(days=365), 0)


def test_hull_white_rejects_zero_mean_reversion() -> None:
    with pytest.raises(ValueError, match="mean_reversion must exceed"):
        HullWhite1F(curve=_curve(), mean_reversion=0.0, volatility=0.01)


def test_hull_white_rejects_negative_volatility() -> None:
    with pytest.raises(ValueError, match="volatility must be non-negative"):
        HullWhite1F(curve=_curve(), mean_reversion=0.03, volatility=-0.01)


def test_hull_white_analytic_zero_bond_matches_the_curve_at_time_zero() -> None:
    """P(0,T) from the analytic formula must be the curve's own discount factor."""
    model = _model()
    for years in (1.0, 5.0, 10.0):
        short_rate = model.instantaneous_forward(1e-6)
        analytic = model.zero_bond_price(0.0, years, short_rate)
        expected = model.curve.df(REFERENCE + timedelta(days=round(years * 365)))
        assert analytic == pytest.approx(expected, rel=1e-6)


# --- callable bond valuation ----------------------------------------------


def test_unreachable_strike_prices_to_the_option_free_value() -> None:
    """A call struck far out of the money must not perturb the bond at all."""
    model = _model()
    underlying = _underlying()
    far = CallableBond.american_callable(underlying, date(2029, 8, 3), 1.0e6)
    lattice = build_lattice_for(far, model, steps_per_year=12)
    valuation = lattice_dirty_price(far, lattice, REFERENCE, 0.0)
    expected = clean_price_from_curve(underlying, model.curve, REFERENCE)
    assert valuation.clean_price == pytest.approx(expected, abs=1e-10)
    assert valuation.option_value == pytest.approx(0.0, abs=1e-12)
    assert valuation.exercise_probability == pytest.approx(0.0, abs=1e-14)


def test_a_binding_call_reduces_the_price_and_has_positive_option_value() -> None:
    model = _model()
    underlying = _underlying()
    callable_bond = CallableBond.bermudan_callable(
        underlying, tuple(underlying.schedule.accrual_dates[6:-1]), 100.0
    )
    lattice = build_lattice_for(callable_bond, model, steps_per_year=12)
    valuation = lattice_dirty_price(callable_bond, lattice, REFERENCE, 0.0)
    option_free = clean_price_from_curve(underlying, model.curve, REFERENCE)
    assert valuation.clean_price < option_free
    assert valuation.option_value > 0.0
    assert 0.0 < valuation.exercise_probability <= 1.0


def test_a_lower_strike_is_worth_more_to_the_issuer() -> None:
    """Monotonicity in the strike: a cheaper call caps the bond harder."""
    model = _model()
    underlying = _underlying()
    call_dates = tuple(underlying.schedule.accrual_dates[6:-1])
    prices = []
    for strike in (100.0, 103.0, 106.0):
        bond = CallableBond.bermudan_callable(underlying, call_dates, strike)
        lattice = build_lattice_for(bond, model, steps_per_year=12)
        prices.append(lattice_clean_price(bond, lattice, REFERENCE, 0.0))
    assert prices[0] < prices[1] < prices[2]


def test_a_put_raises_the_price_and_has_negative_option_value() -> None:
    """The holder is long the put, so a putable bond is worth more than option-free."""
    model = _model()
    underlying = _underlying(coupon=0.030)
    putable = CallableBond(
        underlying=underlying,
        calls=(),
        puts=(
            ExerciseRight(
                start_date=date(2031, 8, 3), end_date=date(2031, 8, 3), clean_price=100.0
            ),
        ),
    )
    lattice = build_lattice_for(putable, model, steps_per_year=12)
    valuation = lattice_dirty_price(putable, lattice, REFERENCE, 0.0)
    option_free = clean_price_from_curve(underlying, model.curve, REFERENCE)
    assert valuation.clean_price > option_free
    assert valuation.option_value < 0.0


def test_american_call_is_worth_at_least_the_bermudan_on_the_same_dates() -> None:
    """More exercise opportunity cannot be worth less to the issuer."""
    model = _model()
    underlying = _underlying()
    dates = tuple(underlying.schedule.accrual_dates[6:-1])
    bermudan = CallableBond.bermudan_callable(underlying, dates, 100.0)
    american = CallableBond.american_callable(underlying, dates[0], 100.0)
    b_price = lattice_clean_price(
        bermudan, build_lattice_for(bermudan, model, steps_per_year=12), REFERENCE, 0.0
    )
    a_price = lattice_clean_price(
        american, build_lattice_for(american, model, steps_per_year=12), REFERENCE, 0.0
    )
    assert a_price <= b_price + 1e-9


def test_higher_volatility_makes_the_call_more_valuable() -> None:
    model_low = _model(volatility=0.004)
    model_high = _model(volatility=0.020)
    underlying = _underlying()
    bond = CallableBond.bermudan_callable(
        underlying, tuple(underlying.schedule.accrual_dates[6:-1]), 100.0
    )
    low = lattice_clean_price(
        bond, build_lattice_for(bond, model_low, steps_per_year=12), REFERENCE, 0.0
    )
    high = lattice_clean_price(
        bond, build_lattice_for(bond, model_high, steps_per_year=12), REFERENCE, 0.0
    )
    assert high < low


def test_exercise_probability_is_a_probability() -> None:
    model = _model()
    underlying = _underlying()
    bond = CallableBond.bermudan_callable(
        underlying, tuple(underlying.schedule.accrual_dates[4:-1]), 100.0
    )
    lattice = build_lattice_for(bond, model, steps_per_year=12)
    probability = lattice_dirty_price(bond, lattice, REFERENCE, 0.0).exercise_probability
    assert 0.0 <= probability <= 1.0


def test_exercise_windows_outside_the_bond_life_are_rejected() -> None:
    underlying = _underlying()
    with pytest.raises(ValueError, match="extends beyond maturity"):
        CallableBond(
            underlying=underlying,
            calls=(
                ExerciseRight(
                    start_date=date(2030, 8, 3),
                    end_date=date(2040, 8, 3),
                    clean_price=100.0,
                ),
            ),
            puts=(),
        )


def test_overlapping_call_windows_take_the_lowest_strike() -> None:
    underlying = _underlying()
    bond = CallableBond(
        underlying=underlying,
        calls=(
            ExerciseRight(
                start_date=date(2030, 1, 1), end_date=date(2033, 1, 1), clean_price=103.0
            ),
            ExerciseRight(
                start_date=date(2031, 1, 1), end_date=date(2034, 1, 1), clean_price=101.0
            ),
        ),
        puts=(),
    )
    assert bond.call_strike(date(2030, 6, 1)) == 103.0
    assert bond.call_strike(date(2032, 6, 1)) == 101.0
    assert bond.call_strike(date(2029, 1, 1)) is None


# --- OAS -------------------------------------------------------------------


@pytest.mark.parametrize("offset", [-2.0, -0.5, 0.0, 0.75, 2.0])
def test_oas_round_trips_through_the_price(offset: float) -> None:
    model = _model()
    underlying = _underlying()
    bond = CallableBond.bermudan_callable(
        underlying, tuple(underlying.schedule.accrual_dates[6:-1]), 100.0
    )
    lattice = build_lattice_for(bond, model, steps_per_year=12)
    base = lattice_clean_price(bond, lattice, REFERENCE, 0.0)
    target = base + offset
    spread = oas_from_clean_price(bond, lattice, REFERENCE, target)
    assert lattice_clean_price(bond, lattice, REFERENCE, spread) == pytest.approx(target, abs=1e-10)


def test_oas_is_zero_when_the_price_comes_from_the_model_itself() -> None:
    model = _model()
    underlying = _underlying()
    bond = CallableBond.bermudan_callable(
        underlying, tuple(underlying.schedule.accrual_dates[6:-1]), 100.0
    )
    lattice = build_lattice_for(bond, model, steps_per_year=12)
    price = lattice_clean_price(bond, lattice, REFERENCE, 0.0)
    assert oas_from_clean_price(bond, lattice, REFERENCE, price) == pytest.approx(0.0, abs=1e-12)


def test_oas_of_an_option_free_bond_approximates_its_z_spread() -> None:
    """With no option to value, OAS and Z-spread measure the same thing."""
    from bondlab import z_spread  # noqa: PLC0415

    model = _model()
    underlying = _underlying()
    far = CallableBond.american_callable(underlying, date(2029, 8, 3), 1.0e6)
    lattice = build_lattice_for(far, model, steps_per_year=12)
    price = clean_price_from_curve(underlying, model.curve, REFERENCE) - 1.5
    oas = oas_from_clean_price(far, lattice, REFERENCE, price)
    zsp = z_spread(
        underlying,
        model.curve,
        REFERENCE,
        price,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    )
    assert oas == pytest.approx(zsp, abs=2e-5)


def test_effective_duration_is_shorter_for_a_callable_bond() -> None:
    """The call truncates the upside, so the callable bond moves less when rates fall."""
    model = _model()
    underlying = _underlying()
    call_dates = tuple(underlying.schedule.accrual_dates[6:-1])
    callable_bond = CallableBond.bermudan_callable(underlying, call_dates, 100.0)
    option_free = CallableBond.american_callable(underlying, date(2029, 8, 3), 1.0e6)

    callable_duration = effective_duration(callable_bond, model, REFERENCE, 0.0, steps_per_year=12)
    free_duration = effective_duration(option_free, model, REFERENCE, 0.0, steps_per_year=12)
    assert 0.0 < callable_duration < free_duration


def test_effective_convexity_is_lower_for_a_callable_bond() -> None:
    model = _model()
    underlying = _underlying()
    call_dates = tuple(underlying.schedule.accrual_dates[6:-1])
    callable_bond = CallableBond.bermudan_callable(underlying, call_dates, 100.0)
    option_free = CallableBond.american_callable(underlying, date(2029, 8, 3), 1.0e6)

    callable_convexity = effective_convexity(
        callable_bond, model, REFERENCE, 0.0, steps_per_year=12
    )
    free_convexity = effective_convexity(option_free, model, REFERENCE, 0.0, steps_per_year=12)
    assert free_convexity > 0.0
    assert callable_convexity < free_convexity


def test_effective_measures_of_an_option_free_bond_match_the_curve_measures() -> None:
    """With the option removed, lattice risk must agree with plain curve risk."""
    from bondlab import bond_curve_pricer, curve_convexity, curve_duration  # noqa: PLC0415

    model = _model()
    underlying = _underlying()
    option_free = CallableBond.american_callable(underlying, date(2029, 8, 3), 1.0e6)
    pricer = bond_curve_pricer(underlying, REFERENCE)

    assert effective_duration(
        option_free, model, REFERENCE, 0.0, steps_per_year=12
    ) == pytest.approx(curve_duration(pricer, model.curve), rel=1e-4)
    assert effective_convexity(
        option_free, model, REFERENCE, 0.0, steps_per_year=12
    ) == pytest.approx(curve_convexity(pricer, model.curve), rel=1e-2)


@pytest.mark.parametrize("bump", [1e-4, 5e-4, 25e-4, 50e-4, 100e-4])
def test_option_free_effective_convexity_is_bump_invariant(bump: float) -> None:
    """The bumped machinery itself is stable; only the exercise boundary is not.

    With the option removed, the second difference returns the same number at every
    bump size from 1bp to 100bp. That is what makes it possible to attribute the
    callable bond's bump sensitivity to its discrete exercise boundary rather than to a
    defect in the differencing, the lattice, or the curve re-fit.
    """
    model = _model()
    option_free = CallableBond.american_callable(_underlying(), date(2029, 8, 3), 1.0e6)
    result = effective_convexity(option_free, model, REFERENCE, 0.0, bump=bump, steps_per_year=12)
    assert result == pytest.approx(72.3, rel=2e-3)


def test_callable_effective_convexity_settles_as_the_bump_widens() -> None:
    """A 1bp bump is unusable for a callable bond, and the default is 50bp because of it.

    Each node that flips in or out of exercise as the curve moves puts a kink in
    ``P(y)``. A second difference divides by ``bump**2``, so at 1bp those kinks are
    amplified by 1e8. The direction of the resulting error is not even stable -- it
    depends on which nodes happen to sit near the boundary -- so the property asserted
    here is the magnitude of the disagreement, not its sign.
    """
    model = _model()
    bond = CallableBond.bermudan_callable(
        _underlying(), tuple(_underlying().schedule.accrual_dates[6:-1]), 100.0
    )
    tight = effective_convexity(bond, model, REFERENCE, 0.0, bump=1e-4, steps_per_year=12)
    wide = effective_convexity(bond, model, REFERENCE, 0.0, bump=50e-4, steps_per_year=12)
    wider = effective_convexity(bond, model, REFERENCE, 0.0, bump=100e-4, steps_per_year=12)

    # The 1bp estimate disagrees with the settled one by far more than the settled
    # value itself -- it is noise, not a measurement.
    assert abs(tight - wide) > abs(wide)
    # By 50bp the estimate has settled: doubling the bump barely moves it.
    assert wide == pytest.approx(wider, rel=0.15)
    # And it is negative, which is the economically meaningful statement.
    assert wide < 0.0


def test_effective_convexity_default_bump_is_the_settled_one() -> None:
    """The default must be the stable regime, not the naive 1bp."""
    model = _model()
    bond = CallableBond.bermudan_callable(
        _underlying(), tuple(_underlying().schedule.accrual_dates[6:-1]), 100.0
    )
    assert effective_convexity(bond, model, REFERENCE, 0.0, steps_per_year=12) == pytest.approx(
        effective_convexity(bond, model, REFERENCE, 0.0, bump=50e-4, steps_per_year=12),
        rel=1e-12,
    )
