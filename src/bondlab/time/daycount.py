"""Day count conventions.

Every accrual factor in the library is produced here. A day count answers one question:
what fraction of a year elapsed between two dates? The conventions disagree, sometimes
by several days of interest, and the disagreement is contractual rather than
approximate — so each implementation below reproduces its published definition exactly
rather than a numerically convenient near-equivalent.

Two conventions cannot be evaluated from a date pair alone:

* **ACT/ACT (ICMA)** divides by the length of the enclosing coupon period times the
  coupon frequency, so it needs the period.
* **ACT/365L** chooses a 365 or 366 denominator from the *payment* date's year (or from
  whether 29 February falls in the period, for annual payers), so it needs the period.

Both therefore raise an actionable error rather than guessing when handed
``period=None``. This is why :meth:`DayCount.year_fraction` takes ``period`` as a
required argument with no default (Invariant 3, applied one level below the instrument).

References
----------
.. [1] ISDA, *2006 ISDA Definitions*, Section 4.16 ("Day Count Fraction"), paragraphs
   (b) through (j).
.. [2] ICMA, *Rule 251* — accrued interest calculation for international securities.
.. [3] EMU/ISDA, *30E/360 (ISDA)* memorandum, 2006 Definitions 4.16(h).
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import Protocol, runtime_checkable

from bondlab.time.frequency import Frequency, add_months, is_end_of_month

_LAST_DAY_OF_MONTH = 31
_THIRTY = 30

__all__ = [
    "Act360",
    "Act365Fixed",
    "Act365Leap",
    "ActActICMA",
    "ActActISDA",
    "CouponPeriod",
    "DayCount",
    "NoLeap365",
    "Thirty360",
    "ThirtyE360",
    "ThirtyE360ISDA",
]


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    """The coupon period enclosing an accrual calculation.

    ``reference_start`` and ``reference_end`` are the *notional* (quasi-coupon) period
    boundaries used by ACT/ACT (ICMA). For a regular period they equal the accrual
    boundaries; for a stub they are the boundaries of the notional period the stub sits
    inside, which is what ICMA Rule 251 divides by.

    Parameters
    ----------
    accrual_start, accrual_end
        The period over which interest contractually accrues.
    payment_date
        When the coupon is paid. Distinct from ``accrual_end`` whenever a business day
        convention has shifted the payment. ACT/365L reads its denominator from here.
    frequency
        Coupon frequency; the ``F`` in the ACT/ACT (ICMA) denominator.
    reference_start, reference_end
        Notional coupon period boundaries. Equal to the accrual boundaries for regular
        periods.
    is_final
        Whether ``accrual_end`` is the instrument's termination date. 30E/360 (ISDA)
        suppresses its end-of-month adjustment on a February termination date.

    References
    ----------
    .. [1] ICMA, *Rule 251*, definition of the notional coupon period for irregular
       first and last coupons.
    """

    accrual_start: date
    accrual_end: date
    payment_date: date
    frequency: Frequency
    reference_start: date
    reference_end: date
    is_final: bool

    def __post_init__(self) -> None:
        """Validate period ordering."""
        if self.accrual_end < self.accrual_start:
            msg = f"accrual_end {self.accrual_end} precedes accrual_start {self.accrual_start}"
            raise ValueError(msg)
        if self.reference_end <= self.reference_start:
            msg = (
                f"reference_end {self.reference_end} does not follow reference_start "
                f"{self.reference_start}"
            )
            raise ValueError(msg)

    @classmethod
    def regular(
        cls,
        accrual_start: date,
        accrual_end: date,
        *,
        payment_date: date,
        frequency: Frequency,
        is_final: bool,
    ) -> CouponPeriod:
        """Build a period whose notional boundaries coincide with its accrual dates."""
        return cls(
            accrual_start=accrual_start,
            accrual_end=accrual_end,
            payment_date=payment_date,
            frequency=frequency,
            reference_start=accrual_start,
            reference_end=accrual_end,
            is_final=is_final,
        )


@runtime_checkable
class DayCount(Protocol):
    """Structural contract for a day count convention.

    Implementations are stateless frozen value objects. ``period`` is required with no
    default: conventions that ignore it accept ``None``, and conventions that need it
    raise :class:`ValueError` naming what is missing.
    """

    @property
    def name(self) -> str:
        """Return the market name of the convention, e.g. ``"ACT/ACT ICMA"``."""
        ...

    def day_count(self, start: date, end: date) -> int:
        """Return the convention's day count in the numerator between two dates."""
        ...

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return the accrual factor in years between ``start`` and ``end``."""
        ...


def _require_period(name: str, period: CouponPeriod | None) -> CouponPeriod:
    if period is None:
        msg = (
            f"{name} requires the enclosing coupon period to determine its denominator; "
            f"pass period=CouponPeriod(...) rather than None"
        )
        raise ValueError(msg)
    return period


def _check_order(name: str, start: date, end: date) -> None:
    if end < start:
        msg = f"{name}: end date {end} precedes start date {start}"
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# 30/360 family
# ---------------------------------------------------------------------------


def _thirty_360(d1: int, m1: int, y1: int, d2: int, m2: int, y2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


@dataclass(frozen=True, slots=True)
class Thirty360:
    r"""30/360 (Bond Basis).

    ``D1`` is capped at 30; ``D2`` is capped at 30 only when ``D1`` has been capped.

    .. math::
        \tau = \frac{360(Y_2-Y_1) + 30(M_2-M_1) + (D_2-D_1)}{360}

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.16(f), "30/360" / "Bond Basis".
    """

    @property
    def name(self) -> str:
        """Return ``"30/360"``."""
        return "30/360"

    def day_count(self, start: date, end: date) -> int:
        """Return the adjusted 30/360 day count. See class docstring for the formula."""
        _check_order(self.name, start, end)
        d1 = min(start.day, 30)
        d2 = _THIRTY if (end.day == _LAST_DAY_OF_MONTH and d1 == _THIRTY) else end.day
        return _thirty_360(d1, start.month, start.year, d2, end.month, end.year)

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return the 30/360 accrual factor. ``period`` is not used."""
        del period
        return self.day_count(start, end) / 360.0


@dataclass(frozen=True, slots=True)
class ThirtyE360:
    """30E/360 (Eurobond Basis). Both day numbers are capped at 30, unconditionally.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.16(g), "30E/360" / "Eurobond Basis".
    """

    @property
    def name(self) -> str:
        """Return ``"30E/360"``."""
        return "30E/360"

    def day_count(self, start: date, end: date) -> int:
        """Return the adjusted 30E/360 day count."""
        _check_order(self.name, start, end)
        return _thirty_360(
            min(start.day, 30), start.month, start.year, min(end.day, 30), end.month, end.year
        )

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return the 30E/360 accrual factor. ``period`` is not used."""
        del period
        return self.day_count(start, end) / 360.0


@dataclass(frozen=True, slots=True)
class ThirtyE360ISDA:
    """30E/360 (ISDA).

    A day number becomes 30 when it is the last day of its month — which, unlike plain
    30E/360, catches 28 February. The single exception is that the adjustment is
    suppressed when the end date is the instrument's termination date falling in
    February; ``CouponPeriod.is_final`` supplies that fact.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.16(h), "30E/360 (ISDA)".
    """

    @property
    def name(self) -> str:
        """Return ``"30E/360 ISDA"``."""
        return "30E/360 ISDA"

    def day_count(self, start: date, end: date) -> int:
        """Return the day count treating a non-final February month end as day 30."""
        return self._day_count(start, end, end_is_termination=False)

    def _day_count(self, start: date, end: date, *, end_is_termination: bool) -> int:
        _check_order(self.name, start, end)
        d1 = 30 if is_end_of_month(start) else start.day
        d2 = end.day
        if is_end_of_month(end) and not (end_is_termination and end.month == 2):  # noqa: PLR2004
            d2 = 30
        return _thirty_360(d1, start.month, start.year, d2, end.month, end.year)

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return the 30E/360 (ISDA) accrual factor.

        ``period`` is optional; when supplied, ``period.is_final`` activates the
        February termination-date exception.
        """
        is_termination = period is not None and period.is_final and end == period.accrual_end
        return self._day_count(start, end, end_is_termination=is_termination) / 360.0


# ---------------------------------------------------------------------------
# Actual/* family
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Act360:
    """ACT/360 (Money Market Basis): actual days over a 360-day year.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.16(e), "Actual/360".
    """

    @property
    def name(self) -> str:
        """Return ``"ACT/360"``."""
        return "ACT/360"

    def day_count(self, start: date, end: date) -> int:
        """Return the actual number of calendar days."""
        _check_order(self.name, start, end)
        return (end - start).days

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return actual days divided by 360. ``period`` is not used."""
        del period
        return self.day_count(start, end) / 360.0


@dataclass(frozen=True, slots=True)
class Act365Fixed:
    """ACT/365F (Fixed): actual days over a 365-day year, leap years included.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.16(d), "Actual/365 (Fixed)".
    """

    @property
    def name(self) -> str:
        """Return ``"ACT/365F"``."""
        return "ACT/365F"

    def day_count(self, start: date, end: date) -> int:
        """Return the actual number of calendar days."""
        _check_order(self.name, start, end)
        return (end - start).days

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return actual days divided by 365. ``period`` is not used."""
        del period
        return self.day_count(start, end) / 365.0


@dataclass(frozen=True, slots=True)
class Act365Leap:
    """ACT/365L (ISMA-Year): actual days over a denominator chosen from the period.

    For annual payers the denominator is 366 if 29 February falls within the notional
    coupon period, else 365. For all other frequencies it is 366 if the *payment* date
    falls in a leap year, else 365.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.16(i), "Actual/365L".
    """

    @property
    def name(self) -> str:
        """Return ``"ACT/365L"``."""
        return "ACT/365L"

    def day_count(self, start: date, end: date) -> int:
        """Return the actual number of calendar days."""
        _check_order(self.name, start, end)
        return (end - start).days

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return actual days over the period-dependent denominator.

        Raises
        ------
        ValueError
            If ``period`` is ``None``; the denominator is not determinable from the date
            pair alone.
        """
        p = _require_period(self.name, period)
        if p.frequency is Frequency.ANNUAL:
            denominator = 366.0 if _contains_leap_day(p.reference_start, p.reference_end) else 365.0
        else:
            denominator = 366.0 if calendar.isleap(p.payment_date.year) else 365.0
        return self.day_count(start, end) / denominator


@dataclass(frozen=True, slots=True)
class NoLeap365:
    """NL/365: actual days excluding 29 February, over a 365-day year.

    Used by some Canadian and Australian instruments to make every year identical in
    length.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5,
       "Day count conventions".
    """

    @property
    def name(self) -> str:
        """Return ``"NL/365"``."""
        return "NL/365"

    def day_count(self, start: date, end: date) -> int:
        """Return actual days less the number of 29 Februaries in ``(start, end]``."""
        _check_order(self.name, start, end)
        return (end - start).days - _leap_days(start, end)

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return leap-adjusted days divided by 365. ``period`` is not used."""
        del period
        return self.day_count(start, end) / 365.0


@dataclass(frozen=True, slots=True)
class ActActISDA:
    r"""ACT/ACT (ISDA): days are apportioned to the calendar years they fall in.

    .. math::
        \tau = \frac{d_{\mathrm{leap}}}{366} + \frac{d_{\mathrm{non\text{-}leap}}}{365}

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.16(b), "Actual/Actual (ISDA)".
    """

    @property
    def name(self) -> str:
        """Return ``"ACT/ACT ISDA"``."""
        return "ACT/ACT ISDA"

    def day_count(self, start: date, end: date) -> int:
        """Return the actual number of calendar days."""
        _check_order(self.name, start, end)
        return (end - start).days

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return the year-split accrual factor. ``period`` is not used."""
        del period
        _check_order(self.name, start, end)
        if start == end:
            return 0.0
        total = 0.0
        for year in range(start.year, end.year + 1):
            year_start = max(start, date(year, 1, 1))
            year_end = min(end, date(year + 1, 1, 1))
            if year_end <= year_start:
                continue
            days_in_year = 366.0 if calendar.isleap(year) else 365.0
            total += (year_end - year_start).days / days_in_year
        return total


@dataclass(frozen=True, slots=True)
class ActActICMA:
    r"""ACT/ACT (ICMA), also called ACT/ACT (Bond) — the US Treasury accrual convention.

    For a regular coupon period,

    .. math::
        \tau = \frac{d(\text{start}, \text{end})}
                     {F \cdot d(\text{period start}, \text{period end})}

    so that a full coupon period is exactly :math:`1/F` of a year regardless of its
    actual length. Irregular (stub) periods are decomposed into notional coupon periods
    of length :math:`1/F` measured back from ``reference_end``, and the fractions are
    summed — which is what makes a long first coupon exceed :math:`1/F`.

    References
    ----------
    .. [1] ICMA, *Rule 251*.
    .. [2] ISDA, *2006 ISDA Definitions*, Section 4.16(c), "Actual/Actual (ICMA)".
    """

    @property
    def name(self) -> str:
        """Return ``"ACT/ACT ICMA"``."""
        return "ACT/ACT ICMA"

    def day_count(self, start: date, end: date) -> int:
        """Return the actual number of calendar days."""
        _check_order(self.name, start, end)
        return (end - start).days

    def year_fraction(self, start: date, end: date, period: CouponPeriod | None) -> float:
        """Return the ICMA accrual factor, decomposing stubs into notional periods.

        Raises
        ------
        ValueError
            If ``period`` is ``None``, or if its frequency is ``Frequency.ONCE`` (the
            denominator ``F`` would be zero).
        """
        p = _require_period(self.name, period)
        _check_order(self.name, start, end)
        if start == end:
            return 0.0
        if p.frequency is Frequency.ONCE:
            msg = (
                "ACT/ACT ICMA is undefined for Frequency.ONCE: the denominator F is "
                "zero. Use ACT/ACT ISDA for single-payment instruments"
            )
            raise ValueError(msg)
        f = float(p.frequency.periods_per_year)
        total = 0.0
        for quasi_start, quasi_end in _quasi_periods(p):
            overlap_start = max(start, quasi_start)
            overlap_end = min(end, quasi_end)
            if overlap_end <= overlap_start:
                continue
            total += (overlap_end - overlap_start).days / (f * (quasi_end - quasi_start).days)
        return total


def _quasi_periods(period: CouponPeriod) -> list[tuple[date, date]]:
    """Decompose a notional coupon period into whole quasi-periods, earliest first.

    Quasi-coupon dates are stepped backwards from ``reference_end`` in whole coupon
    periods until the span covers ``reference_start``; the earliest quasi-period may
    therefore begin before ``reference_start``, which is exactly the ICMA treatment of a
    long first coupon.

    The steps keep ``reference_end``'s day of month, rolling to month ends when
    ``reference_end`` is one (the EOM rule). A month end can also be a clipped date of
    another cycle, though: Feb 28 is on the Aug-30 cycle, whose previous date is Aug 30,
    not Aug 31, and no backward step from Feb 28 recovers the 30th. So when the backward
    steps miss ``reference_start`` but steps forward from ``reference_start`` (EOM rule
    read from it) land exactly on ``reference_end``, the reference period is whole periods
    of the cycle that starts there, and those are its quasi-periods (ISDA 2006
    Definitions, Section 4.13: the EOM rule follows the roll date). Otherwise the backward
    steps are kept.
    """
    months = period.frequency.months
    start, end = period.reference_start, period.reference_end
    eom = is_end_of_month(end)
    boundaries = [end]
    cursor = end
    step = 0
    while cursor > start:
        step += 1
        cursor = add_months(end, -months * step, preserve_end_of_month=eom)
        boundaries.append(cursor)
    if boundaries[-1] != start:
        forward = [start]
        start_eom = is_end_of_month(start)
        while forward[-1] < end:
            forward.append(
                add_months(start, months * len(forward), preserve_end_of_month=start_eom)
            )
        if forward[-1] == end:
            return list(pairwise(forward))
    if len(boundaries) == 1:
        boundaries.append(start)
    boundaries.reverse()
    return list(pairwise(boundaries))


def _contains_leap_day(start: date, end: date) -> bool:
    """Return whether a 29 February falls in ``(start, end]``."""
    for year in range(start.year, end.year + 1):
        if not calendar.isleap(year):
            continue
        leap_day = date(year, 2, 29)
        if start < leap_day <= end:
            return True
    return False


def _leap_days(start: date, end: date) -> int:
    """Return the count of 29 Februaries in ``(start, end]``."""
    return sum(
        1
        for year in range(start.year, end.year + 1)
        if calendar.isleap(year) and start < date(year, 2, 29) <= end
    )
