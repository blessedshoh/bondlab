r"""Floating rate notes and discount margin.

An FRN's future coupons are not contractual — they are whatever the index fixes at.
That has a design consequence worth stating rather than papering over: a
:class:`FloatingRateNote` **does not** implement
:meth:`~bondlab.instruments.base.Instrument.cashflows`, because there is no honest
answer without a projection curve. Its cashflows are produced by
:func:`projected_cashflows`, which takes the curve explicitly.

What *is* known is the current period's fixing, which was set at the start of the
period. The note therefore carries ``current_fixing`` as a term, and accrued interest
is exact.

Discount margin is the FRN analogue of a yield: the constant spread over projected
index rates that reproduces the observed price.

.. math::
    P_{\text{dirty}} = \sum_k \frac{(F_k + \text{QM})\,\tau_k N_k + \Delta N_k}
                                     {\prod_{j \le k}\left(1 + (F_j + \text{DM})\tau_j\right)}

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 2 and Ch. 13
   ("Floating-rate securities" and their spread measures).
.. [2] ICMA, *Rule 251*.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from bondlab.cashflows import Cashflow, CashflowKind, CashflowLeg
from bondlab.conventions.quoting import Compounding
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.instruments.base import (
    accrued_interest_from_schedule,
    is_ex_dividend,
    settlement_from_trade,
)
from bondlab.pricing.solvers import bracket_root, brent
from bondlab.time.calendars import HolidayCalendar
from bondlab.time.daycount import DayCount
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import Schedule

__all__ = [
    "FloatingRateNote",
    "dirty_price_from_discount_margin",
    "discount_margin",
    "projected_cashflows",
    "projected_rates",
]

_MARGIN_LOWER = -0.20
_MARGIN_UPPER = 1.00


@dataclass(frozen=True, slots=True)
class FloatingRateNote:
    """A note paying the index rate plus a fixed quoted margin.

    Attributes
    ----------
    schedule
        Coupon schedule.
    day_count
        Accrual day count for the coupon.
    quoted_margin
        The contractual spread over the index, as a decimal.
    current_fixing
        The index rate already fixed for the period containing settlement, as a decimal.
        Known, not projected — this is why accrued interest on an FRN is exact.
    notionals
        Notional outstanding during each period, in units of ``face``.
    redemption
        Redemption price per 100 of the notional outstanding at maturity.
    face
        Quotation basis, conventionally 100.
    settlement_days, ex_dividend_days, calendar
        Settlement mechanics, as for a fixed-rate bond.
    cap, floor
        Optional coupon cap and floor, as decimals on the total coupon (index plus
        margin). ``None`` means uncapped / unfloored. Applied to projected coupons only;
        the current fixing is taken as given.
    """

    schedule: Schedule
    day_count: DayCount
    quoted_margin: float
    current_fixing: float
    notionals: tuple[float, ...]
    redemption: float
    face: float
    settlement_days: int
    ex_dividend_days: int
    calendar: HolidayCalendar
    cap: float | None
    floor: float | None

    def __post_init__(self) -> None:
        """Validate the per-period vectors and the cap/floor ordering."""
        n = len(self.schedule.periods)
        if len(self.notionals) != n:
            msg = f"notionals has {len(self.notionals)} entries but the schedule has {n} periods"
            raise ValueError(msg)
        if self.face <= 0.0:
            msg = f"face must be positive; received {self.face}"
            raise ValueError(msg)
        if self.cap is not None and self.floor is not None and self.cap < self.floor:
            msg = f"coupon cap {self.cap} is below the floor {self.floor}"
            raise ValueError(msg)

    @property
    def maturity_date(self) -> date:
        """Return the termination date."""
        return self.schedule.maturity_date

    @property
    def frequency(self) -> Frequency:
        """Return the coupon frequency."""
        return self.schedule.frequency

    def settlement_date(self, trade_date: date) -> date:
        """Return the settlement date for a trade struck on ``trade_date``."""
        return settlement_from_trade(trade_date, self.settlement_days, self.calendar)

    def is_ex_dividend(self, settlement: date) -> bool:
        """Return whether ``settlement`` falls in the ex-dividend period."""
        return is_ex_dividend(self.schedule, settlement, self.ex_dividend_days, self.calendar)

    def accrued_interest(self, settlement: date) -> float:
        """Return accrued interest at the current fixing plus the quoted margin.

        Exact, not projected: the rate for the period containing settlement was fixed at
        the start of that period.

        References
        ----------
        .. [1] ICMA, *Rule 251*.
        """
        rate = self.current_fixing + self.quoted_margin
        return accrued_interest_from_schedule(
            schedule=self.schedule,
            day_count=self.day_count,
            settlement=settlement,
            period_notionals=self.notionals,
            period_rates=tuple([rate] * len(self.schedule.periods)),
            ex_dividend_days=self.ex_dividend_days,
            calendar=self.calendar,
        )

    def period_accrual(self, index: int) -> float:
        """Return the day count accrual factor for coupon period ``index``."""
        period = self.schedule.periods[index]
        return self.day_count.year_fraction(
            period.accrual_start,
            period.accrual_end,
            period.coupon_period(self.schedule.frequency),
        )


def projected_rates(
    note: FloatingRateNote, curve: DiscountCurve, settlement: date
) -> tuple[float, ...]:
    """Return the index rate assumed for each remaining coupon period.

    The period containing settlement uses ``note.current_fixing``, which is known. Every
    later period uses the simple forward rate implied by ``curve`` over that period's
    accrual dates — the standard projection, and the reason an FRN prices close to par
    on its own curve.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 13.
    """
    current = note.schedule.period_containing(settlement)
    current_index = note.schedule.periods.index(current) if current is not None else 0
    rates: list[float] = []
    for index, period in enumerate(note.schedule.periods):
        if period.payment_date <= settlement:
            continue
        if index <= current_index:
            rates.append(note.current_fixing)
            continue
        forward = curve.forward_rate(
            period.accrual_start,
            period.accrual_end,
            compounding=Compounding.SIMPLE,
            frequency=note.schedule.frequency,
        )
        rates.append(forward)
    return tuple(rates)


def _collar(note: FloatingRateNote, coupon_rate: float) -> float:
    if note.floor is not None:
        coupon_rate = max(coupon_rate, note.floor)
    if note.cap is not None:
        coupon_rate = min(coupon_rate, note.cap)
    return coupon_rate


def projected_cashflows(
    note: FloatingRateNote, curve: DiscountCurve, settlement: date
) -> CashflowLeg:
    """Return the note's cashflows with future coupons projected off ``curve``.

    Takes the curve explicitly because an FRN's future coupons are not contractual — see
    the module docstring for why this is not a :meth:`Instrument.cashflows` override.
    """
    rates = projected_rates(note, curve, settlement)
    flows: list[Cashflow] = []
    periods = note.schedule.periods
    last = len(periods) - 1
    position = 0
    for index, period in enumerate(periods):
        if period.payment_date <= settlement:
            continue
        index_rate = rates[position]
        position += 1
        coupon_rate = _collar(note, index_rate + note.quoted_margin)
        amount = note.notionals[index] * coupon_rate * note.period_accrual(index)
        flows.append(
            Cashflow(
                payment_date=period.payment_date,
                amount=amount,
                kind=CashflowKind.COUPON,
                accrual_start=period.accrual_start,
                accrual_end=period.accrual_end,
                notional=note.notionals[index],
                rate=coupon_rate,
            )
        )
        if index < last:
            repaid = note.notionals[index] - note.notionals[index + 1]
            if repaid > 0.0:
                flows.append(
                    Cashflow(
                        payment_date=period.payment_date,
                        amount=repaid,
                        kind=CashflowKind.AMORTIZATION,
                        accrual_start=None,
                        accrual_end=None,
                        notional=note.notionals[index],
                        rate=None,
                    )
                )
        else:
            flows.append(
                Cashflow(
                    payment_date=period.payment_date,
                    amount=note.notionals[index] * note.redemption / 100.0,
                    kind=CashflowKind.REDEMPTION,
                    accrual_start=None,
                    accrual_end=None,
                    notional=note.notionals[index],
                    rate=None,
                )
            )
    return CashflowLeg(flows=tuple(flows))


def dirty_price_from_discount_margin(
    note: FloatingRateNote, curve: DiscountCurve, settlement: date, margin: float
) -> float:
    r"""Return the dirty price implied by a discount margin of ``margin``.

    Each period is discounted at its own projected index rate plus the discount margin,
    compounded period by period on the accrual basis:

    .. math::
        P_{\text{dirty}} = \sum_k \frac{\mathrm{CF}_k}
            {\prod_{j \le k}\left(1 + (F_j + \mathrm{DM})\tau_j\right)}

    with the first factor scaled by the unexpired fraction of the current period.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 13.
    """
    rates = projected_rates(note, curve, settlement)
    leg = projected_cashflows(note, curve, settlement)
    periods = [p for p in note.schedule.periods if p.payment_date > settlement]

    unexpired = _unexpired_fraction(note, settlement)
    discount = 1.0
    factor_by_date: dict[date, float] = {}
    for position, period in enumerate(periods):
        index = note.schedule.periods.index(period)
        tau = note.period_accrual(index)
        if position == 0:
            tau *= unexpired
        discount *= 1.0 + (rates[position] + margin) * tau
        factor_by_date[period.payment_date] = 1.0 / discount

    return sum(flow.amount * factor_by_date[flow.payment_date] for flow in leg.flows)


def _unexpired_fraction(note: FloatingRateNote, settlement: date) -> float:
    period = note.schedule.period_containing(settlement)
    if period is None:
        return 1.0
    index = note.schedule.periods.index(period)
    full = note.period_accrual(index)
    if full <= 0.0:  # pragma: no cover - defensive
        return 1.0
    earned = note.day_count.year_fraction(
        period.accrual_start, settlement, period.coupon_period(note.schedule.frequency)
    )
    return (full - earned) / full


def discount_margin(
    note: FloatingRateNote, curve: DiscountCurve, settlement: date, clean_price: float
) -> float:
    """Solve for the discount margin that reproduces ``clean_price``.

    A note trading at par with its quoted margin has a discount margin equal to its
    quoted margin — the round trip the test suite checks.

    Raises
    ------
    ~bondlab.pricing.solvers.SolverFailure
        If no margin in ``[-20%, 100%]`` reproduces the price.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 13.
    """
    target = clean_price + note.accrued_interest(settlement)

    def objective(margin: float) -> float:
        return dirty_price_from_discount_margin(note, curve, settlement, margin) - target

    lower, upper = bracket_root(
        objective,
        note.quoted_margin,
        lower_bound=_MARGIN_LOWER,
        upper_bound=_MARGIN_UPPER,
        initial_width=0.01,
        max_expansions=60,
    )
    if lower == upper:
        return lower
    return brent(objective, lower, upper, xtol=1e-16, max_iter=300)
