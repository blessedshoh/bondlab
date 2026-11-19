"""Callable and putable bonds.

A callable bond is an ordinary bond less a short option; a putable bond is an ordinary
bond plus a long one. This module describes the embedded option — it computes nothing.
Valuation lives in :mod:`bondlab.models.oas`, which needs a lattice and therefore a
market.

Exercise rights are expressed as **windows** rather than single dates, which makes the
Bermudan and American cases one type instead of two: a Bermudan right is a window whose
start and end coincide, and an American right is a window spanning many lattice slices.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 1 and Ch. 39
   ("Valuation of bonds with embedded options").
.. [2] Hull, J., *Options, Futures, and Other Derivatives*, 11th ed., Ch. 32.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from bondlab.cashflows import CashflowLeg
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.time.calendars import HolidayCalendar
from bondlab.time.daycount import DayCount
from bondlab.time.schedule import Schedule

__all__ = ["CallableBond", "ExerciseRight"]


@dataclass(frozen=True, slots=True)
class ExerciseRight:
    """A window during which the option may be exercised, at a stated clean price.

    Attributes
    ----------
    start_date, end_date
        Inclusive window bounds. Equal for a single Bermudan exercise date; spanning a
        period for an American right.
    clean_price
        Strike as a **clean** price per 100 of the notional then outstanding. Accrued
        interest is added on exercise, matching the market convention that a call is
        struck on the clean price and the issuer still owes accrued.
    """

    start_date: date
    end_date: date
    clean_price: float

    def __post_init__(self) -> None:
        """Validate the window and the strike."""
        if self.end_date < self.start_date:
            msg = f"exercise window end {self.end_date} precedes start {self.start_date}"
            raise ValueError(msg)
        if self.clean_price <= 0.0:
            msg = f"exercise clean price must be positive; received {self.clean_price}"
            raise ValueError(msg)

    @property
    def is_bermudan(self) -> bool:
        """Return whether the right is exercisable on a single date."""
        return self.start_date == self.end_date

    def covers(self, d: date) -> bool:
        """Return whether ``d`` falls inside the exercise window."""
        return self.start_date <= d <= self.end_date


@dataclass(frozen=True, slots=True)
class CallableBond:
    """A fixed-rate bond with issuer call rights, holder put rights, or both.

    The underlying bond is held rather than subclassed, so every function that accepts
    a :class:`~bondlab.instruments.base.Bond` can be given ``callable_bond.underlying``
    to obtain the option-free value — which is exactly what
    :func:`~bondlab.models.oas.option_value` does.

    Attributes
    ----------
    underlying
        The option-free bond.
    calls
        Issuer rights to redeem early. The issuer exercises when continuation value
        exceeds the strike, which caps the bond's price.
    puts
        Holder rights to sell back early. The holder exercises when continuation value
        falls below the strike, which floors the bond's price.
    """

    underlying: FixedRateBond
    calls: tuple[ExerciseRight, ...]
    puts: tuple[ExerciseRight, ...]

    def __post_init__(self) -> None:
        """Validate that exercise windows lie within the bond's life."""
        for right in (*self.calls, *self.puts):
            if right.start_date <= self.underlying.issue_date:
                msg = (
                    f"exercise window starting {right.start_date} is not after the "
                    f"issue date {self.underlying.issue_date}"
                )
                raise ValueError(msg)
            if right.end_date > self.underlying.maturity_date:
                msg = (
                    f"exercise window ending {right.end_date} extends beyond maturity "
                    f"{self.underlying.maturity_date}"
                )
                raise ValueError(msg)

    # -- Bond protocol, delegated ------------------------------------------

    @property
    def schedule(self) -> Schedule:
        """Return the underlying bond's coupon schedule."""
        return self.underlying.schedule

    @property
    def day_count(self) -> DayCount:
        """Return the underlying bond's accrual day count."""
        return self.underlying.day_count

    @property
    def face(self) -> float:
        """Return the quotation basis."""
        return self.underlying.face

    @property
    def settlement_days(self) -> int:
        """Return the settlement lag in business days."""
        return self.underlying.settlement_days

    @property
    def calendar(self) -> HolidayCalendar:
        """Return the settlement calendar."""
        return self.underlying.calendar

    @property
    def maturity_date(self) -> date:
        """Return the termination date."""
        return self.underlying.maturity_date

    def cashflows(self) -> CashflowLeg:
        """Return the cashflows assuming the option is never exercised.

        This is the option-free leg. Pricing it directly gives the value the bond would
        have with no embedded option, not the callable bond's value.
        """
        return self.underlying.cashflows()

    def settlement_date(self, trade_date: date) -> date:
        """Return the settlement date for a trade struck on ``trade_date``."""
        return self.underlying.settlement_date(trade_date)

    def is_ex_dividend(self, settlement: date) -> bool:
        """Return whether ``settlement`` falls in the ex-dividend period."""
        return self.underlying.is_ex_dividend(settlement)

    def accrued_interest(self, settlement: date) -> float:
        """Return accrued interest per :attr:`face`."""
        return self.underlying.accrued_interest(settlement)

    # -- exercise ----------------------------------------------------------

    @property
    def is_callable(self) -> bool:
        """Return whether the issuer holds any call right."""
        return bool(self.calls)

    @property
    def is_putable(self) -> bool:
        """Return whether the holder holds any put right."""
        return bool(self.puts)

    def call_strike(self, d: date) -> float | None:
        """Return the clean call price applicable on ``d``, or ``None`` if not callable.

        Where windows overlap the **lowest** strike applies: the issuer will use
        whichever right is cheapest.
        """
        strikes = [r.clean_price for r in self.calls if r.covers(d)]
        return min(strikes) if strikes else None

    def put_strike(self, d: date) -> float | None:
        """Return the clean put price applicable on ``d``, or ``None`` if not putable.

        Where windows overlap the **highest** strike applies: the holder will use
        whichever right is most valuable.
        """
        strikes = [r.clean_price for r in self.puts if r.covers(d)]
        return max(strikes) if strikes else None

    def exercise_dates(self) -> tuple[date, ...]:
        """Return the window boundary dates, which the lattice grid must contain.

        Only the boundaries are returned. Interior dates of an American window are
        picked up by whatever filler density the lattice is built with, and every slice
        inside the window is tested for exercise.
        """
        dates = {r.start_date for r in (*self.calls, *self.puts)}
        dates |= {r.end_date for r in (*self.calls, *self.puts)}
        return tuple(sorted(dates))

    @classmethod
    def bermudan_callable(
        cls,
        underlying: FixedRateBond,
        call_dates: tuple[date, ...],
        clean_price: float,
    ) -> CallableBond:
        """Build a bond callable on a discrete set of dates at a single strike.

        The common structure for an agency or corporate bond callable on coupon dates.
        """
        return cls(
            underlying=underlying,
            calls=tuple(
                ExerciseRight(start_date=d, end_date=d, clean_price=clean_price) for d in call_dates
            ),
            puts=(),
        )

    @classmethod
    def american_callable(
        cls,
        underlying: FixedRateBond,
        first_call_date: date,
        clean_price: float,
    ) -> CallableBond:
        """Build a bond continuously callable from ``first_call_date`` to maturity.

        The classic "callable at par any time after five years" structure.
        """
        return cls(
            underlying=underlying,
            calls=(
                ExerciseRight(
                    start_date=first_call_date,
                    end_date=underlying.maturity_date,
                    clean_price=clean_price,
                ),
            ),
            puts=(),
        )
