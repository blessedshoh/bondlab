"""Curve bootstrapping from deposits, par bonds, and par swaps.

The bootstrap is sequential: instruments are sorted by maturity, and each one
contributes exactly one new pillar, solved so that the curve reprices that instrument
given everything already fitted. One unknown per equation is what makes the finished
curve reprice **every** input exactly, and is why a bootstrap is preferred to a global
fit when the quotes are liquid.

The sequential pass alone is not enough, and pretending otherwise is a common bug. With
a **local** scheme (linear on log discount) a new pillar cannot disturb earlier
segments, so one pass suffices. With a **non-local** scheme — monotone convex, any
spline — adding a later pillar changes the curve behind it, and the earlier instruments
stop repricing. The implementation therefore sweeps all pillars repeatedly until every
instrument reprices to 1e-12, turning the bootstrap into the fixed point it is meant to
be. Local schemes detect convergence on the first check and pay nothing for it.

The 1e-12 figure is an **absolute** price tolerance on a quotation basis of 100, so it is
about 1e-14 in relative terms -- within a few units of the last representable bit of a
sum of twenty terms of order 100. It is the floating-point floor, not a chosen accuracy,
and tightening it further would only make the solver spin.

The solve variable is the continuously compounded zero rate at the new pillar rather
than the log discount factor directly. Both parameterise the same unknown, but the zero
rate has a natural, instrument-independent bracket (roughly -20% to +100%), which makes
the bracketing step reliable without tuning.

References
----------
.. [1] Hagan, P. S. and West, G. (2006), *Applied Mathematical Finance* 13(2), 89-129.
.. [2] Andersen, L. and Piterbarg, V., *Interest Rate Modeling*, Vol. 1, Ch. 6.
.. [3] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import Protocol, runtime_checkable

import numpy as np

from bondlab.curves.discount_curve import DiscountCurve
from bondlab.curves.interpolation import InterpolationScheme
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import leg_present_value, remaining_leg
from bondlab.pricing.solvers import SolverFailure, brent
from bondlab.time.calendars import HolidayCalendar
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.daycount import DayCount
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration, Schedule

__all__ = [
    "BondQuote",
    "BootstrapInstrument",
    "DepositQuote",
    "ParSwapQuote",
    "bootstrap",
]

_ZERO_RATE_LOWER = -0.20
_ZERO_RATE_UPPER = 1.00
_SOLVER_XTOL = 1e-16
_MAX_SWEEPS = 50
_REPRICE_TOLERANCE = 1e-12


@runtime_checkable
class BootstrapInstrument(Protocol):
    """A quoted instrument that pins one point on the curve."""

    @property
    def pillar_date(self) -> date:
        """Return the date of the pillar this instrument determines."""
        ...

    def pricing_error(self, curve: DiscountCurve) -> float:
        """Return model value minus quoted value; zero when the curve reprices the quote."""
        ...


@dataclass(frozen=True, slots=True)
class DepositQuote:
    """A cash deposit accruing simple interest from the curve reference date.

    Attributes
    ----------
    maturity_date
        When principal and interest are repaid.
    rate
        Quoted simple rate, as a decimal.
    day_count
        Accrual basis for the deposit, typically ACT/360 for USD and EUR.

    Notes
    -----
    The deposit is assumed to start on the curve reference date. A spot-lagged deposit
    should be modelled by building the curve on the spot date.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 7.1 (money market rates).
    """

    maturity_date: date
    rate: float
    day_count: DayCount

    @property
    def pillar_date(self) -> date:
        """Return the deposit maturity."""
        return self.maturity_date

    def pricing_error(self, curve: DiscountCurve) -> float:
        r"""Return the model discount factor less the quoted one, :math:`1/(1+r\tau)`."""
        tau = self.day_count.year_fraction(curve.reference_date, self.maturity_date, None)
        quoted = 1.0 / (1.0 + self.rate * tau)
        return curve.df(self.maturity_date) - quoted


@dataclass(frozen=True, slots=True)
class BondQuote:
    """A bond quoted at a clean price, pinning the curve at its maturity.

    Attributes
    ----------
    bond
        The instrument, carrying its own conventions.
    clean_price
        Quoted clean price per 100 face.
    settlement_date
        Settlement date the price is quoted for.
    """

    bond: FixedRateBond
    clean_price: float
    settlement_date: date

    @property
    def pillar_date(self) -> date:
        """Return the bond's maturity date."""
        return self.bond.maturity_date

    def pricing_error(self, curve: DiscountCurve) -> float:
        """Return the model dirty price less the quoted dirty price."""
        target = self.clean_price + self.bond.accrued_interest(self.settlement_date)
        leg = remaining_leg(self.bond, self.settlement_date)
        return leg_present_value(leg, curve, self.settlement_date) - target


@dataclass(frozen=True, slots=True)
class ParSwapQuote:
    r"""A par interest rate swap: fixed rate against a floating leg valued at par.

    Single-curve valuation is assumed, so the floating leg is worth
    :math:`1 - P(0,T)` and the par condition is

    .. math::
        S \sum_i \tau_i P(0, t_i) = 1 - P(0, T)

    Multi-curve (OIS-discounted, IBOR-projected) bootstrapping needs two curves and is
    out of scope for this single-curve implementation; the docstring says so rather than
    the code pretending otherwise.

    References
    ----------
    .. [1] Andersen, L. and Piterbarg, V., *Interest Rate Modeling*, Vol. 1, Ch. 6.
    """

    maturity_date: date
    fixed_rate: float
    fixed_frequency: Frequency
    fixed_day_count: DayCount
    calendar: HolidayCalendar
    business_day_convention: BusinessDayConvention

    @property
    def pillar_date(self) -> date:
        """Return the swap maturity."""
        return self.maturity_date

    def pricing_error(self, curve: DiscountCurve) -> float:
        """Return the swap's net present value, which is zero at the par rate."""
        schedule = Schedule.generate(
            effective_date=curve.reference_date,
            maturity_date=self.maturity_date,
            frequency=self.fixed_frequency,
            calendar=self.calendar,
            business_day_convention=self.business_day_convention,
            termination_business_day_convention=self.business_day_convention,
            date_generation=DateGeneration.BACKWARD,
            end_of_month=False,
            first_coupon_date=None,
            penultimate_coupon_date=None,
        )
        annuity = 0.0
        for period in schedule.periods:
            tau = self.fixed_day_count.year_fraction(
                period.accrual_start,
                period.accrual_end,
                period.coupon_period(self.fixed_frequency),
            )
            annuity += tau * curve.df(period.payment_date)
        floating = 1.0 - curve.df(schedule.payment_dates[-1])
        return self.fixed_rate * annuity - floating


def bootstrap(  # noqa: C901 - validation, sequential pass, and refinement sweeps
    *,
    reference_date: date,
    day_count: DayCount,
    scheme: InterpolationScheme,
    instruments: Sequence[BootstrapInstrument],
) -> DiscountCurve:
    """Bootstrap a discount curve so that it reprices every quoted instrument exactly.

    Instruments are sorted by pillar date and solved one at a time, each solve finding
    the continuously compounded zero rate at that pillar which zeroes its instrument's
    pricing error. The sequential pass is then followed by refinement sweeps until every
    instrument reprices to 1e-12, which is what makes the result correct for non-local
    interpolation schemes as well as local ones.

    Parameters
    ----------
    reference_date
        Curve date; ``df(reference_date) == 1``.
    day_count
        Day count used to convert dates to times. A time measure, not a pricing
        convention.
    scheme
        Interpolation scheme. Re-fitted on every solver evaluation. A non-local scheme
        needs the refinement sweeps described above; a local one converges immediately.
    instruments
        The quoted instruments. Must have strictly increasing pillar dates after
        sorting, all after ``reference_date``.

    Returns
    -------
    DiscountCurve
        The bootstrapped curve.

    Raises
    ------
    ValueError
        If ``instruments`` is empty, if two instruments share a pillar date, or if a
        pillar date is not after the reference date.
    ~bondlab.pricing.solvers.SolverFailure
        If no zero rate in ``[-20%, 100%]`` reprices an instrument, which normally means
        the quote is inconsistent with the shorter-dated ones already fitted.

    References
    ----------
    .. [1] Hagan, P. S. and West, G. (2006), *Applied Mathematical Finance* 13(2).
    """
    if not instruments:
        msg = "bootstrap requires at least one instrument; received none"
        raise ValueError(msg)

    ordered = sorted(instruments, key=lambda i: i.pillar_date)
    for earlier, later in pairwise(ordered):
        if earlier.pillar_date == later.pillar_date:
            msg = (
                f"two instruments both pin the curve at {earlier.pillar_date}; the "
                f"bootstrap needs one instrument per pillar"
            )
            raise ValueError(msg)
    if ordered[0].pillar_date <= reference_date:
        msg = (
            f"instrument pillar {ordered[0].pillar_date} does not follow the reference "
            f"date {reference_date}"
        )
        raise ValueError(msg)

    pillar_dates: list[date] = []
    log_discounts: list[float] = []
    times: list[float] = []

    def solve_pillar(position: int) -> None:
        """Re-solve pillar ``position`` so that its instrument reprices exactly."""
        instrument = ordered[position]
        t = times[position]

        def objective(zero_rate: float) -> float:
            log_discounts[position] = -zero_rate * t
            return instrument.pricing_error(
                _assemble(reference_date, day_count, scheme, pillar_dates, log_discounts)
            )

        solved = brent(
            objective, _ZERO_RATE_LOWER, _ZERO_RATE_UPPER, xtol=_SOLVER_XTOL, max_iter=300
        )
        log_discounts[position] = -solved * t

    # Pass 1: extend the curve one pillar at a time.
    for position, instrument in enumerate(ordered):
        pillar_dates.append(instrument.pillar_date)
        times.append(day_count.year_fraction(reference_date, instrument.pillar_date, None))
        log_discounts.append(0.0)
        solve_pillar(position)

    # Passes 2..n: a non-local interpolation (monotone convex, any spline) means adding a
    # later pillar perturbs earlier segments, so the sequential pass leaves earlier
    # instruments slightly mispriced. Sweeping until every instrument reprices turns the
    # bootstrap into the fixed point it is supposed to be. Local schemes converge on the
    # first check and pay nothing for this.
    for _ in range(_MAX_SWEEPS):
        curve = _assemble(reference_date, day_count, scheme, pillar_dates, log_discounts)
        if max(abs(i.pricing_error(curve)) for i in ordered) <= _REPRICE_TOLERANCE:
            return curve
        for position in range(len(ordered)):
            solve_pillar(position)

    curve = _assemble(reference_date, day_count, scheme, pillar_dates, log_discounts)
    worst = max(abs(i.pricing_error(curve)) for i in ordered)
    if worst > _REPRICE_TOLERANCE:
        msg = (
            f"bootstrap did not converge after {_MAX_SWEEPS} sweeps: the worst "
            f"instrument still misprices by {worst:.3e} against a tolerance of "
            f"{_REPRICE_TOLERANCE:.1e}. This usually means the quotes are mutually "
            f"inconsistent, or that a non-local interpolation scheme is being asked to "
            f"fit pillars that are too closely spaced"
        )
        raise SolverFailure(msg)
    return curve


def _assemble(
    reference_date: date,
    day_count: DayCount,
    scheme: InterpolationScheme,
    pillar_dates: Sequence[date],
    log_discounts: Sequence[float],
) -> DiscountCurve:
    times = np.asarray(
        [day_count.year_fraction(reference_date, d, None) for d in pillar_dates],
        dtype=np.float64,
    )
    values = np.asarray(log_discounts, dtype=np.float64)
    return DiscountCurve(
        reference_date=reference_date,
        day_count=day_count,
        pillar_dates=tuple(pillar_dates),
        pillar_log_discounts=values,
        scheme=scheme,
        interpolation=scheme.fit(times, values),
    )
