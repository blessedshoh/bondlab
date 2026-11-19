"""Instrument protocols and the mechanics shared by every bond.

Instruments **describe**; functions **compute**. An instrument owns only what its own
contract defines with no market input — its schedule, its cashflows, its accrued
interest — and every price and risk number is produced by a free function in
:mod:`bondlab.pricing` or :mod:`bondlab.risk` taking ``(instrument, market)``.

The helpers here are free functions rather than base-class methods so that the
concrete bond classes compose them without an inheritance hierarchy, keeping every
instrument a flat frozen value object.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
.. [2] UK Debt Management Office, *Formulae for Calculating Gilt Prices from Yields*,
   Section 1 (ex-dividend accrued interest is negative).
"""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from bondlab.cashflows import CashflowKind, CashflowLeg
from bondlab.time.calendars import HolidayCalendar
from bondlab.time.conventions import add_business_days
from bondlab.time.daycount import DayCount
from bondlab.time.schedule import Schedule

__all__ = [
    "Bond",
    "Instrument",
    "accrued_interest_from_schedule",
    "entitled_cashflows",
    "is_ex_dividend",
    "settlement_from_trade",
]


@runtime_checkable
class Instrument(Protocol):
    """The minimum an object must expose to be priced off a discount curve."""

    @property
    def maturity_date(self) -> date:
        """Return the instrument's final contractual date."""
        ...

    def cashflows(self) -> CashflowLeg:
        """Return every contractual cashflow, in payment-date order."""
        ...


@runtime_checkable
class Bond(Instrument, Protocol):
    """A cash bond: an instrument with a coupon schedule and a settlement convention."""

    @property
    def schedule(self) -> Schedule:
        """Return the coupon schedule."""
        ...

    @property
    def day_count(self) -> DayCount:
        """Return the accrual day count convention."""
        ...

    @property
    def face(self) -> float:
        """Return the quotation basis, conventionally 100."""
        ...

    @property
    def settlement_days(self) -> int:
        """Return the settlement lag in business days (T+1 for US Treasuries)."""
        ...

    @property
    def calendar(self) -> HolidayCalendar:
        """Return the settlement calendar."""
        ...

    def settlement_date(self, trade_date: date) -> date:
        """Return the settlement date implied by ``trade_date`` and the settlement lag."""
        ...

    def accrued_interest(self, settlement: date) -> float:
        """Return accrued interest per :attr:`face`, negative when ex-dividend."""
        ...

    def is_ex_dividend(self, settlement: date) -> bool:
        """Return whether ``settlement`` falls in the ex-dividend period."""
        ...


def settlement_from_trade(
    trade_date: date, settlement_days: int, calendar: HolidayCalendar
) -> date:
    """Return the settlement date for a trade struck on ``trade_date``.

    ``settlement_days`` is a count of business days: T+1 US Treasuries, T+2 most
    European government bonds. ``settlement_days == 0`` means same day, rolled forward
    if the trade date is not itself a business day.

    Raises
    ------
    ValueError
        If ``settlement_days`` is negative.

    References
    ----------
    .. [1] SIFMA, *Standard settlement conventions for US Treasury securities*.
    """
    if settlement_days < 0:
        msg = f"settlement_days must be non-negative; received {settlement_days}"
        raise ValueError(msg)
    return add_business_days(trade_date, settlement_days, calendar)


def is_ex_dividend(
    schedule: Schedule,
    settlement: date,
    ex_dividend_days: int,
    calendar: HolidayCalendar,
) -> bool:
    """Return whether ``settlement`` falls on or after the ex-dividend date.

    The ex-dividend date is ``ex_dividend_days`` business days before the coupon payment
    date. A buyer settling on or after it does not receive that coupon; the seller does.
    Markets with no ex-dividend period (US Treasuries) pass ``ex_dividend_days=0``, for
    which this is always ``False``.

    References
    ----------
    .. [1] UK Debt Management Office, *Formulae for Calculating Gilt Prices from
       Yields*, Section 1: gilts go ex-dividend seven business days before a coupon.
    """
    if ex_dividend_days <= 0:
        return False
    period = schedule.period_containing(settlement)
    if period is None:
        return False
    ex_date = add_business_days(period.payment_date, -ex_dividend_days, calendar)
    return settlement >= ex_date


def entitled_cashflows(bond: Bond, settlement: date) -> CashflowLeg:
    """Return the cashflows a buyer settling on ``settlement`` is actually entitled to.

    Entitlement follows the **accrual end**, not the rolled payment date. A coupon whose
    accrual period ended on or before settlement belongs to the seller even when the
    business day convention has pushed its payment a few days past settlement — the
    record date has already passed. Filtering on the payment date alone would hand the
    buyer a coupon they do not receive and discount it over zero periods.

    Three filters apply, all of them settlement mechanics rather than pricing:

    1. Flows paid on or before ``settlement`` are gone.
    2. Flows belonging to a period whose accrual ended on or before ``settlement`` are
       the seller's.
    3. The next coupon is the seller's when the bond is trading ex-dividend.

    Raises
    ------
    ValueError
        If nothing remains, which means the instrument has already matured.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    .. [2] UK Debt Management Office, *Formulae for Calculating Gilt Prices from
       Yields*, Section 1.
    """
    schedule = bond.schedule
    accrual_end_by_payment = {p.payment_date: p.accrual_end for p in schedule.periods}
    current = schedule.period_containing(settlement)
    ex_div = bond.is_ex_dividend(settlement)
    forgone_payment = current.payment_date if (ex_div and current is not None) else None

    kept = []
    for flow in bond.cashflows().flows:
        if flow.payment_date <= settlement:
            continue
        accrual_end = accrual_end_by_payment.get(flow.payment_date)
        if accrual_end is not None and accrual_end <= settlement:
            continue
        if flow.kind is CashflowKind.COUPON and flow.payment_date == forgone_payment:
            continue
        kept.append(flow)

    if not kept:
        msg = (
            f"no cashflows remain for settlement {settlement}; the final payment was "
            f"{bond.cashflows().final_payment_date}"
        )
        raise ValueError(msg)
    return CashflowLeg(flows=tuple(kept))


def accrued_interest_from_schedule(
    *,
    schedule: Schedule,
    day_count: DayCount,
    settlement: date,
    period_notionals: tuple[float, ...],
    period_rates: tuple[float, ...],
    ex_dividend_days: int,
    calendar: HolidayCalendar,
) -> float:
    r"""Return accrued interest on the settlement date, per unit of notional rate basis.

    For a settlement inside coupon period :math:`i`,

    .. math::
        AI = N_i \, c_i \, \tau(\text{accrual start}, \text{settlement})

    where :math:`\tau` is the day count's accrual factor. When settlement falls in the
    ex-dividend period the buyer forgoes the whole coupon, so accrued interest becomes
    the **negative** rebate of the unearned remainder:

    .. math::
        AI = N_i \, c_i \, [\tau(\text{accrual start}, \text{settlement})
                              - \tau(\text{accrual start}, \text{accrual end})]

    Returns
    -------
    float
        Accrued interest. Zero if settlement precedes the dated date or falls on or
        after maturity.

    References
    ----------
    .. [1] ICMA, *Rule 251*.
    .. [2] UK Debt Management Office, *Formulae for Calculating Gilt Prices from
       Yields*, Section 1.
    """
    if settlement < schedule.effective_date or settlement >= schedule.maturity_date:
        return 0.0
    period = schedule.period_containing(settlement)
    if period is None:
        return 0.0
    index = schedule.periods.index(period)
    coupon_period = period.coupon_period(schedule.frequency)
    earned = day_count.year_fraction(period.accrual_start, settlement, coupon_period)
    factor = earned
    if is_ex_dividend(schedule, settlement, ex_dividend_days, calendar):
        full = day_count.year_fraction(period.accrual_start, period.accrual_end, coupon_period)
        factor = earned - full
    return period_notionals[index] * period_rates[index] * factor
