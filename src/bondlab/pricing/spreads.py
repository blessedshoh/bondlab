"""Spread analytics.

Four spreads that are routinely confused, distinguished here by what they measure
against:

============  ===========================================================
G-spread      Yield minus the interpolated **government** par yield at the
              same maturity. A single-point comparison; ignores curve shape.
I-spread      Yield minus the interpolated **swap** rate at the same
              maturity. Same construction, different benchmark.
Z-spread      The parallel shift of the whole **zero curve** that reprices
              the bond. Uses every cashflow's own discount rate, so it does
              not inherit the yield's flat-curve assumption.
ASW           The spread on the floating leg of a par-par asset swap that
              makes the package worth par. Differs from Z-spread because it
              is quoted on a par notional, not on the bond's dirty price.
============  ===========================================================

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 6
   ("Measuring yield spreads": nominal, zero-volatility, and option-adjusted).
.. [2] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 2.
.. [3] Choudhry, M., *The Bond and Money Markets*, Ch. on asset swaps.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from bondlab.conventions.quoting import Compounding
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.instruments.base import Bond
from bondlab.pricing.curve_pricing import (
    leg_present_value,
    leg_present_value_with_spread,
    remaining_leg,
)
from bondlab.pricing.solvers import bracket_root, brent
from bondlab.time.calendars import HolidayCalendar
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.daycount import DayCount
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration, Schedule

__all__ = [
    "asset_swap_spread",
    "benchmark_spread",
    "g_spread",
    "i_spread",
    "z_spread",
]

_SPREAD_LOWER = -0.50
_SPREAD_UPPER = 1.00


def z_spread(
    bond: Bond,
    curve: DiscountCurve,
    settlement: date,
    clean_price: float,
    *,
    compounding: Compounding,
    frequency: Frequency,
) -> float:
    r"""Solve for the zero-volatility spread that reprices ``bond`` to ``clean_price``.

    The Z-spread is the constant :math:`s` added to every zero rate on ``curve`` such
    that

    .. math::
        P_{\text{dirty}} = \sum_k A_k \, D(t_k;\, z(t_k) + s)

    Unlike a yield spread it uses each cashflow's own discount rate, so it is
    unaffected by the shape of the curve. A bond priced *off* the curve it is measured
    against has a Z-spread of zero — the identity the test suite asserts.

    Parameters
    ----------
    bond
        The instrument.
    curve
        The benchmark discount curve.
    settlement
        Settlement date.
    clean_price
        Observed clean price per 100 face.
    compounding, frequency
        The convention the spread is quoted in. Required (Invariant 3): a 50bp Z-spread
        on a semiannually compounded curve is not the same number as 50bp continuous.

    Raises
    ------
    ~bondlab.pricing.solvers.SolverFailure
        If no spread in ``[-50%, 100%]`` reprices the bond.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 6.
    """
    target = clean_price + bond.accrued_interest(settlement)
    leg = remaining_leg(bond, settlement)

    def objective(spread: float) -> float:
        return (
            leg_present_value_with_spread(
                leg, curve, settlement, spread, compounding=compounding, frequency=frequency
            )
            - target
        )

    lower, upper = bracket_root(
        objective,
        0.0,
        lower_bound=_SPREAD_LOWER,
        upper_bound=_SPREAD_UPPER,
        initial_width=0.005,
        max_expansions=80,
    )
    if lower == upper:
        return lower
    return brent(objective, lower, upper, xtol=1e-16, max_iter=300)


def benchmark_spread(
    bond_yield: float,
    maturity_date: date,
    benchmark_dates: Sequence[date],
    benchmark_yields: Sequence[float],
    reference_date: date,
    day_count: DayCount,
) -> float:
    """Return a bond's yield less a linearly interpolated benchmark yield at its maturity.

    The shared machinery behind :func:`g_spread` and :func:`i_spread`, which differ only
    in which benchmark curve is supplied. Interpolation is linear in time on the quoted
    yields, which is what a broker's runs imply and what the market means by
    "interpolated"; it is not a bootstrapped construction.

    Beyond the last benchmark point the last yield is held flat, and this is stated
    rather than silently extrapolated.

    Raises
    ------
    ValueError
        If fewer than two benchmark points are supplied, or if the two sequences differ
        in length.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 6
       ("Nominal spread").
    """
    if len(benchmark_dates) != len(benchmark_yields):
        msg = (
            f"benchmark_dates has {len(benchmark_dates)} entries but benchmark_yields "
            f"has {len(benchmark_yields)}"
        )
        raise ValueError(msg)
    if len(benchmark_dates) < 2:  # noqa: PLR2004
        msg = (
            f"at least two benchmark points are needed to interpolate; received "
            f"{len(benchmark_dates)}"
        )
        raise ValueError(msg)
    times = np.asarray(
        [day_count.year_fraction(reference_date, d, None) for d in benchmark_dates],
        dtype=np.float64,
    )
    values = np.asarray(benchmark_yields, dtype=np.float64)
    order = np.argsort(times)
    target_time = day_count.year_fraction(reference_date, maturity_date, None)
    interpolated = float(np.interp(target_time, times[order], values[order]))
    return bond_yield - interpolated


def g_spread(
    bond_yield: float,
    maturity_date: date,
    government_dates: Sequence[date],
    government_yields: Sequence[float],
    reference_date: date,
    day_count: DayCount,
) -> float:
    """Return the G-spread: yield over the interpolated government curve.

    The oldest and crudest of the spread measures. It compares two single numbers and so
    inherits the flat-curve assumption of both yields; it is quoted because it is
    instantly computable from a broker run, not because it is precise.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 6.
    """
    return benchmark_spread(
        bond_yield,
        maturity_date,
        government_dates,
        government_yields,
        reference_date,
        day_count,
    )


def i_spread(
    bond_yield: float,
    maturity_date: date,
    swap_dates: Sequence[date],
    swap_rates: Sequence[float],
    reference_date: date,
    day_count: DayCount,
) -> float:
    """Return the I-spread: yield over the interpolated par swap curve.

    Identical construction to :func:`g_spread` with the swap curve as benchmark. The
    difference between the two is the swap spread at that maturity.

    References
    ----------
    .. [1] Choudhry, M., *The Bond and Money Markets*, Ch. on relative value.
    """
    return benchmark_spread(
        bond_yield, maturity_date, swap_dates, swap_rates, reference_date, day_count
    )


def asset_swap_spread(
    bond: Bond,
    curve: DiscountCurve,
    settlement: date,
    clean_price: float,
    *,
    floating_frequency: Frequency,
    floating_day_count: DayCount,
    calendar: HolidayCalendar,
    business_day_convention: BusinessDayConvention,
) -> float:
    r"""Return the par-par asset swap spread.

    In a par-par asset swap the investor pays **par** for a package of the bond plus a
    swap in which they pay the bond's coupons and receive the index plus a spread
    :math:`s` on a par notional. Setting the package value to par gives

    .. math::
        s = \frac{P_{\text{curve}} - P_{\text{dirty}}}{100 \, A},
        \qquad A = \sum_i \tau_i P(0, t_i)

    where :math:`P_{\text{curve}}` is the bond's present value on the swap curve and
    :math:`A` is the floating leg annuity to the bond's maturity.

    This differs from the Z-spread precisely because the annuity is computed on a par
    notional while the investor's actual outlay is the dirty price — which is why ASW
    and Z-spread diverge for bonds trading far from par.

    Parameters
    ----------
    bond
        The asset.
    curve
        The swap discount curve.
    settlement
        Settlement date.
    clean_price
        Observed clean price per 100 face.
    floating_frequency, floating_day_count, calendar, business_day_convention
        Conventions of the swap's floating leg. All required (Invariant 3).

    References
    ----------
    .. [1] Choudhry, M., *The Bond and Money Markets*, Ch. on asset swaps.
    """
    dirty = clean_price + bond.accrued_interest(settlement)
    leg = remaining_leg(bond, settlement)
    curve_value = leg_present_value(leg, curve, settlement)

    floating_schedule = Schedule.generate(
        effective_date=settlement,
        maturity_date=bond.maturity_date,
        frequency=floating_frequency,
        calendar=calendar,
        business_day_convention=business_day_convention,
        termination_business_day_convention=business_day_convention,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=False,
        first_coupon_date=None,
        penultimate_coupon_date=None,
    )
    settlement_factor = curve.df(settlement)
    annuity = 0.0
    for period in floating_schedule.periods:
        tau = floating_day_count.year_fraction(
            period.accrual_start,
            period.accrual_end,
            period.coupon_period(floating_frequency),
        )
        annuity += tau * curve.df(period.payment_date) / settlement_factor

    if annuity <= 0.0:  # pragma: no cover - defensive
        msg = f"floating leg annuity to {bond.maturity_date} is {annuity}, which is not positive"
        raise ValueError(msg)
    return (curve_value - dirty) / (100.0 * annuity) * bond.face
