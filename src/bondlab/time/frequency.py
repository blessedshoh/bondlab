"""Coupon frequency and calendar-month date arithmetic.

The library measures coupon periods in whole months so that schedule generation is
exact: adding six months to 2025-02-28 and then six more must land on 2026-02-28, not
drift by the rounding of an average month length.

References
----------
.. [1] ISDA, *2006 ISDA Definitions*, Section 4.13 ("Period End Date").
.. [2] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
"""

from __future__ import annotations

import calendar
from datetime import date
from enum import IntEnum

__all__ = ["Frequency", "add_months", "end_of_month", "is_end_of_month", "months_between"]


class Frequency(IntEnum):
    """Number of coupon periods per year.

    ``ONCE`` denotes a single payment at maturity (zero-coupon bonds and bullet
    discount instruments). It is deliberately distinct from ``ANNUAL``: a zero-coupon
    bond has no coupon period structure at all, and conventions such as ACT/ACT ICMA
    that divide by the frequency must reject it rather than silently treat it as 1.

    References
    ----------
    .. [1] ICMA, *Rule 251* (accrued interest), which defines the coupon frequency
       ``F`` entering the ACT/ACT (ICMA) denominator.
    """

    ONCE = 0
    ANNUAL = 1
    SEMIANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months(self) -> int:
        """Return the length of one coupon period in whole months.

        Raises
        ------
        ValueError
            If the frequency is ``ONCE``, which has no repeating period.
        """
        if self is Frequency.ONCE:
            msg = (
                "Frequency.ONCE has no repeating coupon period; a single-payment "
                "instrument must be built with an explicit maturity date instead"
            )
            raise ValueError(msg)
        return 12 // int(self)

    @property
    def periods_per_year(self) -> int:
        """Return the number of coupon periods per year as an integer.

        Raises
        ------
        ValueError
            If the frequency is ``ONCE``.
        """
        if self is Frequency.ONCE:
            msg = (
                "Frequency.ONCE has no periods per year; compounding a yield at "
                "Frequency.ONCE is undefined -- use Compounding.SIMPLE or "
                "Compounding.CONTINUOUS, or state an explicit compounding frequency"
            )
            raise ValueError(msg)
        return int(self)


def end_of_month(year: int, month: int) -> date:
    """Return the last calendar day of ``month`` in ``year``.

    Parameters
    ----------
    year, month
        Gregorian year and month (1-12).
    """
    return date(year, month, calendar.monthrange(year, month)[1])


def is_end_of_month(d: date) -> bool:
    """Return whether ``d`` is the last calendar day of its month."""
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, n: int, *, preserve_end_of_month: bool) -> date:
    """Add ``n`` calendar months to ``d``.

    The day of month is preserved where possible and clipped to the last day of the
    target month otherwise: ``2025-01-31 + 1 month = 2025-02-28``.

    ``preserve_end_of_month`` implements the EOM (end-of-month) roll convention: when
    ``d`` is the last day of its month, the result is rolled to the last day of the
    target month, so ``2025-02-28 + 1 month = 2025-03-31`` rather than ``2025-03-28``.
    This is the convention under which a bond issued on the 30th of a 30-day month pays
    on month ends thereafter.

    Parameters
    ----------
    d
        Base date.
    n
        Number of months to add; may be negative.
    preserve_end_of_month
        Whether to apply the EOM roll rule. Required — there is no market-neutral
        default (Invariant 3).

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.13, "FRN Convention" / EOM rule.
    """
    total = d.year * 12 + (d.month - 1) + n
    year, month = divmod(total, 12)
    month += 1
    last = calendar.monthrange(year, month)[1]
    if preserve_end_of_month and is_end_of_month(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))


def months_between(start: date, end: date) -> int:
    """Return the number of whole calendar months from ``start`` to ``end``.

    Truncates toward zero on the day component: 2025-01-31 to 2025-03-30 is 1 month.
    """
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return months
