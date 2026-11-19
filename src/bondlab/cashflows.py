"""Cashflows and cashflow legs.

Every instrument in the library reduces to a :class:`CashflowLeg`, and every pricer
consumes one. Keeping the reduction explicit is what allows the risk functions in
:mod:`bondlab.risk` to be free functions over a structural protocol rather than methods
duplicated on each instrument.

A cashflow carries the accrual period that produced it, not merely a date and an
amount. Discarding the accrual period would make accrued interest unrecoverable from
the leg, and would force every pricer to re-derive the schedule.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

__all__ = ["Cashflow", "CashflowKind", "CashflowLeg"]


class CashflowKind(Enum):
    """What a cashflow represents.

    Attributes
    ----------
    COUPON
        Periodic interest.
    REDEMPTION
        Repayment of remaining principal at maturity.
    AMORTIZATION
        Scheduled principal repayment before maturity (sinking fund).
    """

    COUPON = "coupon"
    REDEMPTION = "redemption"
    AMORTIZATION = "amortization"


@dataclass(frozen=True, slots=True)
class Cashflow:
    """A single dated payment together with the accrual period that produced it.

    Attributes
    ----------
    payment_date
        When the money moves. Already adjusted by the business day convention.
    amount
        Payment size in the instrument's notional units (per 100 face for bonds priced
        on a 100 basis).
    kind
        Whether this is interest or principal.
    accrual_start, accrual_end
        The unadjusted accrual period. ``None`` for principal flows, which do not
        accrue.
    notional
        The notional outstanding over the accrual period. Constant for a bullet, and
        stepping down for an amortizer.
    rate
        The annualised rate applied over the accrual period, as a decimal. ``None`` for
        principal flows.
    """

    payment_date: date
    amount: float
    kind: CashflowKind
    accrual_start: date | None
    accrual_end: date | None
    notional: float
    rate: float | None

    def __post_init__(self) -> None:
        """Validate accrual-period consistency."""
        if (self.accrual_start is None) != (self.accrual_end is None):
            msg = (
                f"cashflow on {self.payment_date} has accrual_start="
                f"{self.accrual_start} and accrual_end={self.accrual_end}; supply both "
                f"or neither"
            )
            raise ValueError(msg)
        if (
            self.accrual_start is not None
            and self.accrual_end is not None
            and self.accrual_end < self.accrual_start
        ):
            msg = (
                f"cashflow on {self.payment_date} has accrual_end {self.accrual_end} "
                f"before accrual_start {self.accrual_start}"
            )
            raise ValueError(msg)

    @property
    def is_principal(self) -> bool:
        """Return whether this flow repays principal."""
        return self.kind in (CashflowKind.REDEMPTION, CashflowKind.AMORTIZATION)


@dataclass(frozen=True, slots=True)
class CashflowLeg:
    """An ordered sequence of cashflows.

    Flows are held in payment-date order. Several flows may share a payment date — a
    final coupon and the redemption normally do — and are kept separate rather than
    netted, because accrued interest and principal risk need to be distinguishable.
    """

    flows: tuple[Cashflow, ...]

    def __post_init__(self) -> None:
        """Validate that flows are non-empty and chronologically ordered."""
        if not self.flows:
            msg = "CashflowLeg requires at least one cashflow; received none"
            raise ValueError(msg)
        for earlier, later in zip(self.flows[:-1], self.flows[1:], strict=True):
            if later.payment_date < earlier.payment_date:
                msg = (
                    f"cashflows are out of order: payment on {later.payment_date} "
                    f"follows payment on {earlier.payment_date}"
                )
                raise ValueError(msg)

    def __len__(self) -> int:
        """Return the number of flows."""
        return len(self.flows)

    def after(self, d: date) -> CashflowLeg:
        """Return the sub-leg of flows paying strictly after ``d``.

        This is the settlement filter: a bond bought for settlement on ``d`` does not
        receive a coupon paid on ``d``.

        Raises
        ------
        ValueError
            If no flow remains, which means the instrument has already matured.
        """
        remaining = tuple(f for f in self.flows if f.payment_date > d)
        if not remaining:
            last = self.flows[-1].payment_date
            msg = f"no cashflows remain after {d}; the final payment was {last}"
            raise ValueError(msg)
        return CashflowLeg(flows=remaining)

    @property
    def payment_dates(self) -> tuple[date, ...]:
        """Return the payment date of every flow, in order."""
        return tuple(f.payment_date for f in self.flows)

    @property
    def amounts(self) -> tuple[float, ...]:
        """Return the amount of every flow, in order."""
        return tuple(f.amount for f in self.flows)

    @property
    def total(self) -> float:
        """Return the undiscounted sum of all flows."""
        return sum(f.amount for f in self.flows)

    @property
    def final_payment_date(self) -> date:
        """Return the payment date of the last flow."""
        return self.flows[-1].payment_date
