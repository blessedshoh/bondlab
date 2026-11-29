"""Risk measures against numerical derivatives and closed-form identities."""

from datetime import date, timedelta

import pytest

from bondlab import (
    Act365Fixed,
    Compounding,
    DiscountCurve,
    FixedRateBond,
    Frequency,
    LinearOnLogDiscount,
    MonotoneConvex,
    YieldConvention,
    analytic_risk,
    bond_curve_pricer,
    convexity,
    curve_convexity,
    curve_duration,
    curve_dv01,
    dirty_price_from_yield,
    dv01,
    key_rate_durations,
    macaulay_duration,
    modified_duration,
    pv01,
)
from bondlab.curves.interpolation import InterpolationScheme
from bondlab.risk.bump import scenario_price_change

STREET = YieldConvention.street(Frequency.SEMIANNUAL)
CONTINUOUS = YieldConvention.continuous()
BONDS = [
    FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
    ),
    FixedRateBond.us_treasury(
        issue_date=date(2020, 6, 30), maturity_date=date(2050, 6, 30), coupon_rate=0.0225
    ),
    FixedRateBond.bund(
        issue_date=date(2024, 5, 15), maturity_date=date(2031, 5, 15), coupon_rate=0.026
    ),
]
SETTLEMENT = date(2026, 8, 3)


@pytest.mark.parametrize("bond", BONDS, ids=lambda b: str(b.maturity_date))
@pytest.mark.parametrize("ytm", [0.01, 0.03, 0.045, 0.08])
def test_modified_duration_matches_a_central_difference(bond: FixedRateBond, ytm: float) -> None:
    """The analytic first derivative is exact, so it must match a central difference."""
    convention = YieldConvention.street(bond.frequency)
    h = 1e-6
    up = dirty_price_from_yield(bond, SETTLEMENT, ytm + h, convention)
    down = dirty_price_from_yield(bond, SETTLEMENT, ytm - h, convention)
    base = dirty_price_from_yield(bond, SETTLEMENT, ytm, convention)
    numerical = -(up - down) / (2 * h) / base
    assert modified_duration(bond, SETTLEMENT, ytm, convention) == pytest.approx(
        numerical, rel=1e-6
    )


@pytest.mark.parametrize("bond", BONDS, ids=lambda b: str(b.maturity_date))
@pytest.mark.parametrize("ytm", [0.01, 0.03, 0.045, 0.08])
def test_convexity_matches_a_central_second_difference(bond: FixedRateBond, ytm: float) -> None:
    convention = YieldConvention.street(bond.frequency)
    h = 1e-4
    up = dirty_price_from_yield(bond, SETTLEMENT, ytm + h, convention)
    down = dirty_price_from_yield(bond, SETTLEMENT, ytm - h, convention)
    base = dirty_price_from_yield(bond, SETTLEMENT, ytm, convention)
    numerical = (up + down - 2 * base) / (h * h) / base
    assert convexity(bond, SETTLEMENT, ytm, convention) == pytest.approx(numerical, rel=1e-4)


@pytest.mark.parametrize("bond", BONDS, ids=lambda b: str(b.maturity_date))
def test_macaulay_over_one_plus_y_over_f_is_modified_duration(bond: FixedRateBond) -> None:
    """The textbook identity, which holds exactly for the compounded convention."""
    convention = YieldConvention.street(bond.frequency)
    ytm = 0.043
    risk = analytic_risk(bond, SETTLEMENT, ytm, convention)
    f = bond.frequency.periods_per_year
    assert risk.macaulay_duration / (1 + ytm / f) == pytest.approx(
        risk.modified_duration, rel=1e-14
    )


def test_macaulay_equals_modified_under_continuous_compounding() -> None:
    """With continuous compounding the (1 + y/f) divisor disappears."""
    bond = BONDS[0]
    risk = analytic_risk(bond, SETTLEMENT, 0.04, CONTINUOUS)
    assert risk.macaulay_duration == pytest.approx(risk.modified_duration, rel=1e-14)


def test_dv01_is_modified_duration_times_dirty_price_per_basis_point() -> None:
    bond = BONDS[0]
    risk = analytic_risk(bond, SETTLEMENT, 0.045, STREET)
    assert risk.dv01 == pytest.approx(risk.modified_duration * risk.dirty_price * 1e-4, rel=1e-14)
    assert dv01(bond, SETTLEMENT, 0.045, STREET) > 0.0


def test_zero_coupon_macaulay_duration_is_its_time_to_maturity() -> None:
    """A closed-form identity: a single cashflow has Macaulay duration equal to its term."""
    from bondlab import treasury_bill  # noqa: PLC0415

    bill = treasury_bill(issue_date=date(2026, 2, 2), maturity_date=date(2027, 2, 2))
    convention = YieldConvention(
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        simple_final_period=False,
    )
    settlement = date(2026, 2, 2)
    years = (date(2027, 2, 2) - settlement).days / 360.0
    assert macaulay_duration(bill, settlement, 0.04, convention) == pytest.approx(years, rel=1e-14)


def test_pv01_equals_dv01_for_a_par_bond() -> None:
    """PV01 and DV01 coincide only at par; conflating them misprices a hedge elsewhere."""
    bond = FixedRateBond.us_treasury(
        issue_date=date(2026, 2, 15), maturity_date=date(2036, 2, 15), coupon_rate=0.045
    )
    settlement = date(2026, 2, 15)
    assert pv01(bond, settlement, 0.045, STREET) == pytest.approx(
        dv01(bond, settlement, 0.045, STREET), rel=1e-6
    )


def test_pv01_and_dv01_differ_away_from_par() -> None:
    bond = BONDS[0]
    assert pv01(bond, SETTLEMENT, 0.08, STREET) != pytest.approx(
        dv01(bond, SETTLEMENT, 0.08, STREET), rel=1e-4
    )


def test_longer_maturity_has_greater_duration() -> None:
    short = analytic_risk(BONDS[0], SETTLEMENT, 0.04, STREET)
    long = analytic_risk(BONDS[1], SETTLEMENT, 0.04, STREET)
    assert long.modified_duration > short.modified_duration
    assert long.convexity > short.convexity


def test_duration_and_convexity_are_positive_for_an_ordinary_bond() -> None:
    for bond in BONDS:
        risk = analytic_risk(bond, SETTLEMENT, 0.045, YieldConvention.street(bond.frequency))
        assert risk.macaulay_duration > 0
        assert risk.modified_duration > 0
        assert risk.convexity > 0
        assert risk.dv01 > 0


# --- curve-based (bumped) risk ---------------------------------------------


def _curve(scheme: InterpolationScheme | None = None) -> DiscountCurve:
    reference = date(2026, 8, 3)
    pillars = [reference + timedelta(days=int(365 * y)) for y in (0.5, 1, 2, 3, 5, 7, 10, 30)]
    zeros = [0.0430, 0.0440, 0.0445, 0.0450, 0.0455, 0.0460, 0.0465, 0.0470]
    return DiscountCurve.from_zero_rates(
        reference_date=reference,
        pillar_dates=pillars,
        zero_rates=zeros,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=scheme if scheme is not None else LinearOnLogDiscount(),
    )


def test_curve_duration_is_the_macaulay_not_the_modified_duration() -> None:
    r"""The two shocks are not the same shock, and the difference is a chain rule.

    ``curve_duration`` shifts the **continuous** zero rate; ``modified_duration`` shifts
    a **semiannually compounded** yield. Since :math:`y_f = f(e^{z/f} - 1)`, a unit move
    in :math:`z` is a slightly larger move in :math:`y_f`, and the continuous-shift
    duration is therefore :math:`D_{\text{mod}}(1 + y/f) = D_{\text{mac}}`. Asserting
    the two are simply "close" would hide a real sign or scaling error; asserting the
    identity does not.
    """
    bond = BONDS[0]
    curve = _curve()
    pricer = bond_curve_pricer(bond, SETTLEMENT)
    from bondlab import clean_price_from_curve, yield_from_clean_price  # noqa: PLC0415

    clean = clean_price_from_curve(bond, curve, SETTLEMENT)
    ytm = yield_from_clean_price(bond, SETTLEMENT, clean, STREET)
    risk = analytic_risk(bond, SETTLEMENT, ytm, STREET)
    # The residual is the curve's departure from flat, which is small here by design.
    assert curve_duration(pricer, curve) == pytest.approx(risk.macaulay_duration, rel=0.005)
    assert curve_duration(pricer, curve) > risk.modified_duration


def test_curve_convexity_is_positive_for_an_option_free_bond() -> None:
    curve = _curve()
    pricer = bond_curve_pricer(BONDS[1], SETTLEMENT)
    assert curve_convexity(pricer, curve) > 0.0


def test_curve_convexity_survives_a_non_local_interpolation_scheme() -> None:
    """The bumped curve must be re-fitted under the base curve's own scheme."""
    curve = _curve(MonotoneConvex())
    pricer = bond_curve_pricer(BONDS[0], SETTLEMENT)
    result = curve_convexity(pricer, curve)
    assert 0.0 < result < 500.0


def test_curve_dv01_is_positive_and_scales_with_maturity() -> None:
    curve = _curve()
    short = curve_dv01(bond_curve_pricer(BONDS[0], SETTLEMENT), curve)
    long = curve_dv01(bond_curve_pricer(BONDS[1], SETTLEMENT), curve)
    assert 0.0 < short < long


def test_key_rate_durations_sum_to_approximately_the_parallel_duration() -> None:
    curve = _curve()
    pricer = bond_curve_pricer(BONDS[0], SETTLEMENT)
    krds = key_rate_durations(pricer, curve)
    assert len(krds) == len(curve.pillar_dates)
    assert sum(k.duration for k in krds) == pytest.approx(curve_duration(pricer, curve), rel=1e-3)


def _inverted_curve(scheme: InterpolationScheme) -> DiscountCurve:
    """Return a 2023-style inverted, humped curve: the shape that trips the limiter."""
    reference = date(2026, 8, 3)
    tenors = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)
    pillars = [reference + timedelta(days=int(365 * y)) for y in tenors]
    zeros = [0.0545, 0.0552, 0.0540, 0.0495, 0.0462, 0.0431, 0.0425, 0.0418, 0.0446, 0.0430]
    return DiscountCurve.from_zero_rates(
        reference_date=reference,
        pillar_dates=pillars,
        zero_rates=zeros,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=scheme,
    )


@pytest.mark.parametrize("scheme", [LinearOnLogDiscount(), MonotoneConvex()], ids=type)
@pytest.mark.parametrize("bond", BONDS[:2], ids=lambda b: str(b.maturity_date))
def test_key_rate_dv01s_add_up_to_the_all_pillar_dv01(
    bond: FixedRateBond, scheme: InterpolationScheme
) -> None:
    r"""The key-rate DV01s are a gradient, so they must add up to the all-pillar DV01.

    Shifting every pillar by :math:`h` moves the price by
    :math:`\sum_i \partial P/\partial z_i \cdot h` to first order: the directional
    derivative along :math:`(1, \dots, 1)` is the sum of the partials. The oracle is that
    all-pillar shift, priced directly with a tiny step. With a non-local scheme a 1 bp
    single-pillar shift is not small enough for this (monotone convex's limiter bends
    the curve differently for one large shift than for the sum of its parts), which is
    the bug this test pins down.
    """
    curve = _inverted_curve(scheme)
    pricer = bond_curve_pricer(bond, SETTLEMENT)
    n = len(curve.pillar_dates)
    h = 1e-7
    up = pricer(curve.with_pillar_shifts([h] * n))
    down = pricer(curve.with_pillar_shifts([-h] * n))
    all_pillar_dv01 = (down - up) / (2 * h) * 1e-4
    krds = key_rate_durations(pricer, curve)
    assert sum(k.dv01 for k in krds) == pytest.approx(all_pillar_dv01, rel=1e-6)


def test_key_rate_duration_concentrates_on_the_pillars_bracketing_maturity() -> None:
    """Exposure sits on the two pillars that straddle the redemption, and nowhere beyond.

    The bond matures 2034-02-15, which is 7.5 years from settlement — between the 7y and
    10y pillars and nearer the 7y. Under a local scheme the redemption's sensitivity is
    split between exactly those two pillars, so the 7y carries the most and the 30y
    carries essentially nothing.
    """
    curve = _curve()
    krds = key_rate_durations(bond_curve_pricer(BONDS[0], SETTLEMENT), curve)
    by_pillar = {k.pillar_date: k.duration for k in krds}
    seven_year, ten_year, thirty_year = (
        curve.pillar_dates[-3],
        curve.pillar_dates[-2],
        curve.pillar_dates[-1],
    )
    assert max(krds, key=lambda k: k.duration).pillar_date == seven_year
    bracketing = by_pillar[seven_year] + by_pillar[ten_year]
    assert bracketing > 0.9 * sum(k.duration for k in krds)
    assert by_pillar[thirty_year] == pytest.approx(0.0, abs=1e-9)


def test_scenario_price_change_reprices_rather_than_approximates() -> None:
    """A steepener: front pillars down, long pillars up."""
    curve = _curve()
    pricer = bond_curve_pricer(BONDS[1], SETTLEMENT)
    n = len(curve.pillar_dates)
    steepener = [-0.0010] * (n // 2) + [0.0020] * (n - n // 2)
    change = scenario_price_change(pricer, curve, steepener)
    assert change < 0.0  # a long bond loses in a steepener


def test_scenario_rejects_a_wrong_length_shock() -> None:
    curve = _curve()
    with pytest.raises(ValueError, match="shifts has 2 entries but the curve has"):
        scenario_price_change(bond_curve_pricer(BONDS[0], SETTLEMENT), curve, [0.001, 0.002])


def test_zero_shift_reproduces_the_base_curve_exactly() -> None:
    """shifted(0.0) must be a no-op, or every finite difference is biased."""
    curve = _curve(MonotoneConvex())
    unchanged = curve.shifted(0.0)
    for pillar in curve.pillar_dates:
        assert unchanged.df(pillar) == pytest.approx(curve.df(pillar), rel=1e-15)
