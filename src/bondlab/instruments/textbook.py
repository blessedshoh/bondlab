"""Textbook bonds: whole coupon periods, settled on a coupon date.

The bond of an introductory fixed income course has no calendar: it pays ``f`` equal
coupons a year for a whole number of years, and it is priced on a coupon date, so there
is no accrued interest and every cash flow is a whole number of periods away. This
preset builds exactly that bond out of the library's explicit conventions, so the same
pricing and risk functions that value a Treasury value the textbook bond too.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5 (bond
   pricing and yield measures).
"""

from __future__ import annotations

from datetime import date

from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.time.calendars import WeekendOnly
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.daycount import Thirty360
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration

#: The date textbook bonds are issued and priced on when no date matters. Under street
#: time a price depends only on how many periods remain, so the choice is arbitrary; a
#: first-of-the-month date keeps every 30/360 period exactly ``1/f`` of a year.
TEXTBOOK_ISSUE_DATE = date(2000, 1, 1)


def _add_months(start: date, months: int) -> date:
    total = start.month - 1 + months
    return date(start.year + total // 12, total % 12 + 1, start.day)


def textbook_bond(
    *, face: float, coupon_rate: float, years: int, frequency: Frequency, issue_date: date
) -> FixedRateBond:
    """Build a textbook bond with ``years`` years to run; see :func:`textbook_bond_periods`.

    Raises
    ------
    ValueError
        If ``years`` is below 1, or for any reason :func:`textbook_bond_periods` gives.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    """
    if years < 1:
        msg = f"years must be at least 1; received {years}"
        raise ValueError(msg)
    if frequency is Frequency.ONCE:
        msg = "a textbook bond pays coupons: use ANNUAL, SEMIANNUAL, QUARTERLY or MONTHLY, not ONCE"
        raise ValueError(msg)
    return textbook_bond_periods(
        face=face,
        coupon_rate=coupon_rate,
        periods=years * int(frequency),
        frequency=frequency,
        issue_date=issue_date,
    )


def textbook_bond_periods(
    *, face: float, coupon_rate: float, periods: int, frequency: Frequency, issue_date: date
) -> FixedRateBond:
    """Build a textbook bond: ``periods`` equal coupons, redeemed at par.

    Conventions filled in, stated here so they are visible rather than defaulted:

    =========================  =================================================
    Schedule                   Whole periods back from ``issue_date + periods/f``
    Day count                  30/360 (bond basis): every period exactly ``1/f``
    Calendar                   Weekends only, and no date is ever adjusted
    Settlement                 Same day (T+0), on a coupon date: no accrued
    Ex-dividend period         None
    Redemption                 Par
    =========================  =================================================

    ``issue_date`` must be the first of a month (so 30/360 periods are exact) and not
    the 29th of February.

    Raises
    ------
    ValueError
        If ``face`` is not positive, ``periods`` is below 1, ``frequency`` is ``ONCE``
        or does not divide a year into whole months, or ``issue_date`` is not the first
        of a month.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    """
    if face <= 0.0:
        msg = f"face must be positive; received {face}"
        raise ValueError(msg)
    if periods < 1:
        msg = f"periods must be at least 1; received {periods}"
        raise ValueError(msg)
    if frequency is Frequency.ONCE or 12 % int(frequency) != 0:
        msg = "a textbook bond pays coupons: use ANNUAL, SEMIANNUAL, QUARTERLY or MONTHLY, not ONCE"
        raise ValueError(msg)
    if issue_date.day != 1:
        msg = (
            "textbook bonds are issued on the first of a month so 30/360 periods are exact; "
            f"received {issue_date}"
        )
        raise ValueError(msg)
    return FixedRateBond.create(
        issue_date=issue_date,
        maturity_date=_add_months(issue_date, periods * (12 // int(frequency))),
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=Thirty360(),
        calendar=WeekendOnly(),
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=False,
        settlement_days=0,
        ex_dividend_days=0,
        face=face,
        redemption=100.0,
    )


__all__ = ["TEXTBOOK_ISSUE_DATE", "textbook_bond", "textbook_bond_periods"]
