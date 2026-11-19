"""Zero-coupon bonds and discount bills.

A zero-coupon bond is a :class:`~bondlab.instruments.fixed_rate_bond.FixedRateBond`
with ``Frequency.ONCE`` and a zero coupon rate, so these are factory functions rather
than a separate class. Duplicating the pricing and risk paths for a degenerate case is
how the two implementations drift apart, and there is nothing a dedicated class would
express that the schedule does not already.

``Frequency.ONCE`` is genuinely distinct from ``Frequency.ANNUAL`` here: it has no
coupon period structure, so ACT/ACT (ICMA) correctly refuses to apply to it (its
denominator ``F`` would be zero) and the yield time measure falls back to the accrual
day count.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 1.
.. [2] US Treasury, *Uniform Offering Circular*, 31 CFR Part 356, Appendix B, Section
   II (bills).
"""

from __future__ import annotations

from datetime import date

from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.time.calendars import HolidayCalendar, UnitedStates
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.daycount import Act360, DayCount
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration

__all__ = ["treasury_bill", "zero_coupon_bond"]


def zero_coupon_bond(
    *,
    issue_date: date,
    maturity_date: date,
    day_count: DayCount,
    calendar: HolidayCalendar,
    business_day_convention: BusinessDayConvention,
    settlement_days: int,
    face: float,
    redemption: float,
) -> FixedRateBond:
    """Build a zero-coupon bond: one payment of ``redemption`` at maturity.

    Every convention is required and explicit (Invariant 3). Accrued interest is
    identically zero, so clean and dirty price coincide.

    Parameters
    ----------
    issue_date
        Dated date. Affects nothing about the cashflows, but fixes the instrument's
        life for reporting.
    maturity_date
        When the single payment is made.
    day_count
        Used to measure time to maturity when converting between price and yield.
        Cannot be ACT/ACT (ICMA), which has no meaning without a coupon period.
    calendar, business_day_convention
        Applied to the redemption payment date.
    settlement_days
        Settlement lag in business days.
    face
        Quotation basis, conventionally 100.
    redemption
        Redemption price per 100 of face.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 1.
    """
    return FixedRateBond.create(
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=0.0,
        frequency=Frequency.ONCE,
        day_count=day_count,
        calendar=calendar,
        business_day_convention=business_day_convention,
        termination_business_day_convention=business_day_convention,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=False,
        settlement_days=settlement_days,
        ex_dividend_days=0,
        face=face,
        redemption=redemption,
    )


def treasury_bill(*, issue_date: date, maturity_date: date) -> FixedRateBond:
    """Build a US Treasury bill.

    Conventions filled in, stated so they are visible rather than defaulted:

    =========================  ==========================================
    Coupon                     None (pure discount)
    Accrual day count          ACT/360 for the discount rate quotation
    Calendar                   SIFMA US bond market
    Payment adjustment         Following
    Settlement                 T+1
    Redemption                 Par
    =========================  ==========================================

    .. note::
        Bills are quoted on a **discount rate** basis, not a yield basis: the quoted
        rate ``d`` implies a price of ``100(1 - d * ACT/360)``. Converting that quote to
        a bond-equivalent yield is a separate step; this function builds the instrument,
        it does not interpret the quote.

    References
    ----------
    .. [1] US Treasury, *Uniform Offering Circular*, 31 CFR Part 356, Appendix B,
       Section II.
    """
    return zero_coupon_bond(
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=Act360(),
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.FOLLOWING,
        settlement_days=1,
        face=100.0,
        redemption=100.0,
    )
