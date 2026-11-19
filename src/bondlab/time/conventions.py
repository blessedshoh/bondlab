"""Business day conventions and date rolling.

A business day convention resolves what happens when a scheduled date lands on a day
the market is shut. The choice changes the payment date, and through the day count it
can change accrued interest, so it is a required construction parameter everywhere
(Invariant 3).

References
----------
.. [1] ISDA, *2006 ISDA Definitions*, Section 4.12 ("Business Day Convention").
"""

from __future__ import annotations

from datetime import date, timedelta
from enum import Enum

from bondlab.time.calendars import HolidayCalendar

__all__ = ["BusinessDayConvention", "add_business_days", "adjust"]

_MAX_ROLL_DAYS = 400


class BusinessDayConvention(Enum):
    """How a date that is not a business day is moved.

    Attributes
    ----------
    UNADJUSTED
        Leave the date alone. Correct for accrual dates on instruments whose coupon
        accrues to the unadjusted date even when it is paid later.
    FOLLOWING
        Move forward to the next business day.
    MODIFIED_FOLLOWING
        Move forward, unless that crosses into the next calendar month, in which case
        move backward instead. The market standard for swap and most bond payments.
    PRECEDING
        Move backward to the previous business day.
    MODIFIED_PRECEDING
        Move backward, unless that crosses into the previous calendar month, in which
        case move forward instead.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.12.
    """

    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified_preceding"


def _next_business_day(d: date, calendar: HolidayCalendar) -> date:
    cursor = d
    for _ in range(_MAX_ROLL_DAYS):
        if calendar.is_business_day(cursor):
            return cursor
        cursor += timedelta(days=1)
    msg = (
        f"calendar {calendar.name!r} reports no business day within {_MAX_ROLL_DAYS} "
        f"days after {d}; the calendar is almost certainly misconfigured"
    )
    raise ValueError(msg)


def _previous_business_day(d: date, calendar: HolidayCalendar) -> date:
    cursor = d
    for _ in range(_MAX_ROLL_DAYS):
        if calendar.is_business_day(cursor):
            return cursor
        cursor -= timedelta(days=1)
    msg = (
        f"calendar {calendar.name!r} reports no business day within {_MAX_ROLL_DAYS} "
        f"days before {d}; the calendar is almost certainly misconfigured"
    )
    raise ValueError(msg)


def adjust(  # noqa: PLR0911 - one return per convention is clearer than a table
    d: date, convention: BusinessDayConvention, calendar: HolidayCalendar
) -> date:
    """Roll ``d`` to a business day under ``convention``.

    Parameters
    ----------
    d
        The unadjusted date.
    convention
        Which direction to roll, and whether to respect the month boundary.
    calendar
        The market calendar deciding what counts as a business day.

    Returns
    -------
    date
        The adjusted date. Equal to ``d`` when ``d`` is already a business day, or when
        the convention is ``UNADJUSTED``.

    References
    ----------
    .. [1] ISDA, *2006 ISDA Definitions*, Section 4.12.
    """
    if convention is BusinessDayConvention.UNADJUSTED or calendar.is_business_day(d):
        return d
    if convention is BusinessDayConvention.FOLLOWING:
        return _next_business_day(d, calendar)
    if convention is BusinessDayConvention.PRECEDING:
        return _previous_business_day(d, calendar)
    if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
        rolled = _next_business_day(d, calendar)
        if rolled.month != d.month:
            return _previous_business_day(d, calendar)
        return rolled
    rolled = _previous_business_day(d, calendar)
    if rolled.month != d.month:
        return _next_business_day(d, calendar)
    return rolled


def add_business_days(d: date, n: int, calendar: HolidayCalendar) -> date:
    """Advance ``d`` by ``n`` business days.

    This is the settlement lag primitive: a T+1 US Treasury settles at
    ``add_business_days(trade_date, 1, UnitedStates())``. ``n`` may be negative.
    ``n == 0`` rolls forward to the next business day if ``d`` is not one, matching the
    market meaning of "same-day settlement".

    References
    ----------
    .. [1] SIFMA, *Standard settlement conventions for US Treasury securities* (T+1).
    """
    if n == 0:
        return _next_business_day(d, calendar)
    step = 1 if n > 0 else -1
    cursor = d
    remaining = abs(n)
    guard = 0
    while remaining > 0:
        cursor += timedelta(days=step)
        guard += 1
        if guard > _MAX_ROLL_DAYS * max(abs(n), 1):
            msg = (
                f"calendar {calendar.name!r} yielded fewer than {abs(n)} business days "
                f"from {d}; the calendar is almost certainly misconfigured"
            )
            raise ValueError(msg)
        if calendar.is_business_day(cursor):
            remaining -= 1
    return cursor
