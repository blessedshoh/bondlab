r"""The discount curve.

Storage is **log discount factors** on a pillar time grid. That choice is deliberate
and is the one thing about this class worth arguing over, so the reasoning is recorded
here:

* A discount factor carries no compounding convention; a zero rate does not exist as a
  number until one is named. Storing zero rates would give the curve an internal
  convention that leaks into equality, serialisation, and every comparison.
* :math:`z = -\ln P / t` is 0/0 at the reference date, which is exactly where deposit
  bootstrapping lives.
* Forward rates become differences of stored values, so the curve's forwards and its
  discount factors cannot disagree in the eighth decimal.

Consequently :meth:`DiscountCurve.df` takes no convention at all, while
:meth:`DiscountCurve.zero_rate` and :meth:`DiscountCurve.forward_rate` require one with
no default (Invariant 3).

The day count held by the curve measures **time**, and is not a pricing convention. It
answers "how many years from the reference date to this date", nothing more.

References
----------
.. [1] Andersen, L. and Piterbarg, V., *Interest Rate Modeling*, Vol. 1, Ch. 6.
.. [2] Hagan, P. S. and West, G. (2006), *Applied Mathematical Finance* 13(2), 89-129.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from numpy.typing import NDArray

from bondlab.conventions.quoting import Compounding
from bondlab.curves.interpolation import Interpolation, InterpolationScheme
from bondlab.time.daycount import DayCount
from bondlab.time.frequency import Frequency

__all__ = ["DiscountCurve", "discount_from_rate", "rate_from_discount"]


def discount_from_rate(
    rate: float, t: float, compounding: Compounding, frequency: Frequency
) -> float:
    r"""Return the discount factor implied by ``rate`` over ``t`` years.

    .. math::
        P = e^{-rt}, \quad
        P = \left(1+\frac{r}{f}\right)^{-ft}, \quad
        P = \frac{1}{1+rt}

    for continuous, compounded, and simple respectively.

    Raises
    ------
    ValueError
        If the rate makes the discount factor undefined (a compounding factor at or
        below zero, or a simple factor at or below zero).
    """
    if t == 0.0:
        return 1.0
    if compounding is Compounding.CONTINUOUS:
        return float(np.exp(-rate * t))
    if compounding is Compounding.SIMPLE:
        denominator = 1.0 + rate * t
        if denominator <= 0.0:
            msg = f"simple rate {rate} over {t} years gives a non-positive factor {denominator}"
            raise ValueError(msg)
        return 1.0 / denominator
    f = float(frequency.periods_per_year)
    base = 1.0 + rate / f
    if base <= 0.0:
        msg = f"compounded rate {rate} at frequency {f} gives a non-positive factor {base}"
        raise ValueError(msg)
    return float(base ** (-f * t))


def rate_from_discount(
    discount: float, t: float, compounding: Compounding, frequency: Frequency
) -> float:
    """Return the rate implied by a discount factor over ``t`` years.

    The exact inverse of :func:`discount_from_rate`.

    Raises
    ------
    ValueError
        If ``discount`` is not positive or ``t`` is not positive, for which no rate
        exists.
    """
    if discount <= 0.0:
        msg = f"discount factor must be positive to imply a rate; received {discount}"
        raise ValueError(msg)
    if t <= 0.0:
        msg = f"a zero rate is undefined at t = {t}; the quotient -ln(P)/t is 0/0 at t = 0"
        raise ValueError(msg)
    if compounding is Compounding.CONTINUOUS:
        return float(-np.log(discount) / t)
    if compounding is Compounding.SIMPLE:
        return float((1.0 / discount - 1.0) / t)
    f = float(frequency.periods_per_year)
    return float(f * (discount ** (-1.0 / (f * t)) - 1.0))


@dataclass(frozen=True, slots=True)
class DiscountCurve:
    r"""A discount curve stored as log discount factors on a pillar grid.

    Attributes
    ----------
    reference_date
        The curve date. ``df(reference_date) == 1`` exactly.
    day_count
        Used only to convert dates to year fractions. Not a pricing convention.
    pillar_dates
        The dates at which the curve was pinned, earliest first, all after
        ``reference_date``.
    pillar_log_discounts
        :math:`\ln P(0, t_i)` at each pillar. The canonical stored quantity.
    scheme
        The interpolation scheme. Held alongside the fitted interpolation so that
        :meth:`shifted` and :meth:`with_pillar_shifts` can re-fit with the *same*
        scheme. A bumped curve fitted under a different scheme from its base differs
        from it by an interpolation error that does not cancel in the numerator of a
        finite difference, silently corrupting every effective duration and convexity
        computed from the pair.
    interpolation
        The fitted interpolation used between and beyond the pillars.
    """

    reference_date: date
    day_count: DayCount
    pillar_dates: tuple[date, ...]
    pillar_log_discounts: NDArray[np.float64]
    scheme: InterpolationScheme
    interpolation: Interpolation

    def __post_init__(self) -> None:
        """Validate pillar ordering and array alignment."""
        if not self.pillar_dates:
            msg = "a DiscountCurve requires at least one pillar; received none"
            raise ValueError(msg)
        if len(self.pillar_dates) != self.pillar_log_discounts.size:
            msg = (
                f"pillar_dates has {len(self.pillar_dates)} entries but "
                f"pillar_log_discounts has {self.pillar_log_discounts.size}"
            )
            raise ValueError(msg)
        if self.pillar_dates[0] <= self.reference_date:
            msg = (
                f"first pillar {self.pillar_dates[0]} must fall after the reference "
                f"date {self.reference_date}"
            )
            raise ValueError(msg)
        for earlier, later in zip(self.pillar_dates[:-1], self.pillar_dates[1:], strict=True):
            if later <= earlier:
                msg = f"pillar dates must be strictly increasing; {later} follows {earlier}"
                raise ValueError(msg)

    # -- time ---------------------------------------------------------------

    def time_to(self, d: date) -> float:
        """Return the year fraction from the reference date to ``d`` under the curve's day count.

        Raises
        ------
        ValueError
            If ``d`` precedes the reference date.
        """
        if d < self.reference_date:
            msg = f"date {d} precedes the curve reference date {self.reference_date}"
            raise ValueError(msg)
        return self.day_count.year_fraction(self.reference_date, d, None)

    # -- discounting --------------------------------------------------------

    def df(self, d: date) -> float:
        """Return the discount factor :math:`P(0, d)`.

        Takes no compounding convention, because a discount factor does not have one.
        """
        t = self.time_to(d)
        if t == 0.0:
            return 1.0
        return float(np.exp(self.interpolation.log_discount(t)))

    def discount_factors(self, dates: Sequence[date]) -> NDArray[np.float64]:
        """Return discount factors for many dates in one pass.

        The library's only public array-valued method. It exists because the Z-spread
        and OAS solvers evaluate a whole cashflow leg on every iteration, and looping in
        Python there is the difference between a millisecond and a second.
        """
        times = np.asarray([self.time_to(d) for d in dates], dtype=np.float64)
        out = np.ones_like(times)
        future = times > 0.0
        if bool(np.any(future)):
            out[future] = np.exp(self.interpolation.log_discounts(times[future]))
        return out

    # -- rates --------------------------------------------------------------

    def zero_rate(self, d: date, *, compounding: Compounding, frequency: Frequency) -> float:
        """Return the zero rate to ``d``.

        ``compounding`` and ``frequency`` are required keyword arguments with no
        defaults: the same curve gives 4.00% continuously compounded and 4.04%
        semiannually compounded for the same discount factor, and neither is "the"
        answer (Invariant 3).

        Raises
        ------
        ValueError
            If ``d`` is the reference date, where the zero rate is 0/0.
        """
        t = self.time_to(d)
        return rate_from_discount(self.df(d), t, compounding, frequency)

    def forward_rate(
        self,
        start: date,
        end: date,
        *,
        compounding: Compounding,
        frequency: Frequency,
    ) -> float:
        r"""Return the forward rate between ``start`` and ``end``.

        .. math::
            P(0,\text{end}) = P(0,\text{start}) \, P(\text{start},\text{end})

        so the forward is the rate implied by the ratio of discount factors over the
        interval. Because the curve stores log discount factors, this is a difference of
        stored values and is exactly consistent with :meth:`df`.

        Raises
        ------
        ValueError
            If ``end`` does not strictly follow ``start``.
        """
        if end <= start:
            msg = f"forward rate requires end {end} to follow start {start}"
            raise ValueError(msg)
        t_start = self.time_to(start)
        t_end = self.time_to(end)
        ratio = self.df(end) / self.df(start)
        return rate_from_discount(ratio, t_end - t_start, compounding, frequency)

    def instantaneous_forward(self, d: date, *, bump_days: int = 1) -> float:
        """Return the instantaneous forward rate at ``d`` by a one-day forward.

        A finite-difference approximation, honestly labelled as one: the schemes in
        :mod:`bondlab.curves.interpolation` are only :math:`C^0` or :math:`C^1` in the
        forward, so an exact instantaneous forward is scheme-specific.
        """
        later = d + timedelta(days=bump_days)
        return self.forward_rate(
            d, later, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
        )

    # -- construction -------------------------------------------------------

    @classmethod
    def from_discount_factors(
        cls,
        *,
        reference_date: date,
        pillar_dates: Sequence[date],
        discount_factors: Sequence[float],
        day_count: DayCount,
        scheme: InterpolationScheme,
    ) -> DiscountCurve:
        """Build a curve from discount factors observed at the pillars.

        Raises
        ------
        ValueError
            If any discount factor is not positive.
        """
        factors = np.asarray(discount_factors, dtype=np.float64)
        if bool(np.any(factors <= 0.0)):
            msg = f"every discount factor must be positive; received {factors.tolist()}"
            raise ValueError(msg)
        dates = tuple(pillar_dates)
        log_discounts = np.log(factors)
        times = np.asarray(
            [day_count.year_fraction(reference_date, d, None) for d in dates], dtype=np.float64
        )
        return cls(
            reference_date=reference_date,
            day_count=day_count,
            pillar_dates=dates,
            pillar_log_discounts=log_discounts,
            scheme=scheme,
            interpolation=scheme.fit(times, log_discounts),
        )

    @classmethod
    def from_zero_rates(
        cls,
        *,
        reference_date: date,
        pillar_dates: Sequence[date],
        zero_rates: Sequence[float],
        compounding: Compounding,
        frequency: Frequency,
        day_count: DayCount,
        scheme: InterpolationScheme,
    ) -> DiscountCurve:
        """Build a curve from zero rates quoted in an explicitly stated convention."""
        dates = tuple(pillar_dates)
        times = [day_count.year_fraction(reference_date, d, None) for d in dates]
        factors = [
            discount_from_rate(rate, t, compounding, frequency)
            for rate, t in zip(zero_rates, times, strict=True)
        ]
        return cls.from_discount_factors(
            reference_date=reference_date,
            pillar_dates=dates,
            discount_factors=factors,
            day_count=day_count,
            scheme=scheme,
        )

    def _refit(self, log_discounts: NDArray[np.float64]) -> DiscountCurve:
        """Return a copy carrying new pillar values, re-fitted under the same scheme."""
        times = np.asarray([self.time_to(d) for d in self.pillar_dates], dtype=np.float64)
        return DiscountCurve(
            reference_date=self.reference_date,
            day_count=self.day_count,
            pillar_dates=self.pillar_dates,
            pillar_log_discounts=log_discounts,
            scheme=self.scheme,
            interpolation=self.scheme.fit(times, log_discounts),
        )

    def shifted(self, spread: float) -> DiscountCurve:
        """Return a copy with a parallel shift of ``spread`` on the continuous zero rate.

        Shifting the continuous zero rate by :math:`s` multiplies every discount factor
        by :math:`e^{-st}`, which is a parallel shift of the whole curve and shifts every
        forward by :math:`s` too.

        The shifted curve is re-fitted under **this curve's own scheme**. That is not a
        detail: a bumped curve fitted under a different interpolation than its base
        differs from it by an interpolation error that does not cancel in the numerator
        of a finite difference, which corrupts every effective duration and convexity
        computed from the pair.

        References
        ----------
        .. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 5.
        """
        times = np.asarray([self.time_to(d) for d in self.pillar_dates], dtype=np.float64)
        return self._refit(self.pillar_log_discounts - spread * times)

    def with_pillar_shifts(self, shifts: Sequence[float]) -> DiscountCurve:
        """Return a copy with a per-pillar shift of the continuous zero rate.

        The primitive behind key rate durations and non-parallel scenario shocks:
        ``shifts[i]`` is added to the continuous zero rate at ``pillar_dates[i]``.
        Re-fitted under this curve's own scheme, for the reason given in :meth:`shifted`.

        Raises
        ------
        ValueError
            If ``shifts`` does not have one entry per pillar.
        """
        if len(shifts) != len(self.pillar_dates):
            msg = (
                f"shifts has {len(shifts)} entries but the curve has "
                f"{len(self.pillar_dates)} pillars"
            )
            raise ValueError(msg)
        times = np.asarray([self.time_to(d) for d in self.pillar_dates], dtype=np.float64)
        return self._refit(self.pillar_log_discounts - np.asarray(shifts, dtype=np.float64) * times)
