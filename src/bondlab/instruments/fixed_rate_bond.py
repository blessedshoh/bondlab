"""Fixed-rate bonds: bullet, step-up, and amortizing.

One class covers all three because they differ only in whether the per-period coupon
rate or the per-period outstanding notional varies. A bullet holds both constant; a
step-up varies the rate; an amortizer (sinking fund) varies the notional. Modelling
them as one type means the pricing and risk functions need no special cases and cannot
drift apart.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 1 and Ch. 5.
.. [2] ICMA, *Rule 251*.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from bondlab.cashflows import Cashflow, CashflowKind, CashflowLeg
from bondlab.instruments.base import (
    accrued_interest_from_schedule,
    is_ex_dividend,
    settlement_from_trade,
)
from bondlab.time.calendars import HolidayCalendar, Target, UnitedKingdom, UnitedStates
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.daycount import ActActICMA, DayCount
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration, Schedule

__all__ = ["FixedRateBond"]


@dataclass(frozen=True, slots=True)
class FixedRateBond:
    """A fixed-rate bond with per-period coupon rates and per-period notionals.

    Attributes
    ----------
    schedule
        The coupon schedule, which carries the calendar and business day convention
        used to generate it.
    day_count
        Accrual day count. Distinct from any convention used to quote a yield.
    coupon_rates
        Annualised coupon rate for each period, as a decimal (``0.045`` for 4.5%). One
        entry per schedule period; a constant tuple gives a bullet, a varying one gives
        a step-up.
    notionals
        Notional outstanding during each period, in units of :attr:`face`. Must be
        non-increasing: a bond cannot re-borrow. A constant tuple gives a bullet, a
        decreasing one gives an amortizing / sinking-fund structure.
    redemption
        Redemption price per 100 of the notional still outstanding at maturity. ``100``
        redeems at par.
    face
        Quotation basis, conventionally 100.
    settlement_days
        Settlement lag in business days.
    ex_dividend_days
        Length of the ex-dividend period in business days before each coupon payment.
        Zero for markets without one (US Treasuries).
    calendar
        Settlement calendar, used for the settlement lag and the ex-dividend date.
    """

    schedule: Schedule
    day_count: DayCount
    coupon_rates: tuple[float, ...]
    notionals: tuple[float, ...]
    redemption: float
    face: float
    settlement_days: int
    ex_dividend_days: int
    calendar: HolidayCalendar

    def __post_init__(self) -> None:
        """Validate the per-period vectors against the schedule."""
        n = len(self.schedule.periods)
        if len(self.coupon_rates) != n:
            msg = (
                f"coupon_rates has {len(self.coupon_rates)} entries but the schedule "
                f"has {n} periods"
            )
            raise ValueError(msg)
        if len(self.notionals) != n:
            msg = f"notionals has {len(self.notionals)} entries but the schedule has {n} periods"
            raise ValueError(msg)
        if self.face <= 0.0:
            msg = f"face must be positive; received {self.face}"
            raise ValueError(msg)
        if any(x <= 0.0 for x in self.notionals):
            msg = f"every notional must be positive; received {self.notionals}"
            raise ValueError(msg)
        for earlier, later in zip(self.notionals[:-1], self.notionals[1:], strict=True):
            if later > earlier:
                msg = (
                    f"notionals must be non-increasing; {later} follows {earlier}, "
                    f"which would mean the issuer re-borrowed mid-life"
                )
                raise ValueError(msg)
        if self.redemption <= 0.0:
            msg = f"redemption must be positive; received {self.redemption}"
            raise ValueError(msg)
        if self.settlement_days < 0:
            msg = f"settlement_days must be non-negative; received {self.settlement_days}"
            raise ValueError(msg)
        if self.ex_dividend_days < 0:
            msg = f"ex_dividend_days must be non-negative; received {self.ex_dividend_days}"
            raise ValueError(msg)

    # -- description -------------------------------------------------------

    @property
    def maturity_date(self) -> date:
        """Return the termination date."""
        return self.schedule.maturity_date

    @property
    def issue_date(self) -> date:
        """Return the dated date, from which interest first accrues."""
        return self.schedule.effective_date

    @property
    def frequency(self) -> Frequency:
        """Return the coupon frequency."""
        return self.schedule.frequency

    @property
    def is_amortizing(self) -> bool:
        """Return whether the notional steps down before maturity."""
        return len(set(self.notionals)) > 1

    @property
    def is_step_up(self) -> bool:
        """Return whether the coupon rate varies over the bond's life."""
        return len(set(self.coupon_rates)) > 1

    def period_coupon(self, index: int) -> float:
        r"""Return the cash coupon paid at the end of period ``index``.

        .. math::
            C_i = N_i \, c_i \, \tau(\text{accrual start}_i, \text{accrual end}_i)

        References
        ----------
        .. [1] ICMA, *Rule 251*.
        """
        period = self.schedule.periods[index]
        tau = self.day_count.year_fraction(
            period.accrual_start,
            period.accrual_end,
            period.coupon_period(self.schedule.frequency),
        )
        return self.notionals[index] * self.coupon_rates[index] * tau

    def cashflows(self) -> CashflowLeg:
        r"""Return every contractual cashflow: coupons, amortizations, and redemption.

        Amortization at the end of period :math:`i` is :math:`N_i - N_{i+1}`; the final
        principal payment is :math:`N_{n-1} \times \text{redemption}/100`.
        """
        flows: list[Cashflow] = []
        periods = self.schedule.periods
        last = len(periods) - 1
        for index, period in enumerate(periods):
            coupon = self.period_coupon(index)
            if coupon != 0.0:
                flows.append(
                    Cashflow(
                        payment_date=period.payment_date,
                        amount=coupon,
                        kind=CashflowKind.COUPON,
                        accrual_start=period.accrual_start,
                        accrual_end=period.accrual_end,
                        notional=self.notionals[index],
                        rate=self.coupon_rates[index],
                    )
                )
            if index < last:
                repaid = self.notionals[index] - self.notionals[index + 1]
                if repaid > 0.0:
                    flows.append(
                        Cashflow(
                            payment_date=period.payment_date,
                            amount=repaid,
                            kind=CashflowKind.AMORTIZATION,
                            accrual_start=None,
                            accrual_end=None,
                            notional=self.notionals[index],
                            rate=None,
                        )
                    )
            else:
                flows.append(
                    Cashflow(
                        payment_date=period.payment_date,
                        amount=self.notionals[index] * self.redemption / 100.0,
                        kind=CashflowKind.REDEMPTION,
                        accrual_start=None,
                        accrual_end=None,
                        notional=self.notionals[index],
                        rate=None,
                    )
                )
        return CashflowLeg(flows=tuple(flows))

    def settlement_date(self, trade_date: date) -> date:
        """Return the settlement date for a trade struck on ``trade_date``."""
        return settlement_from_trade(trade_date, self.settlement_days, self.calendar)

    def is_ex_dividend(self, settlement: date) -> bool:
        """Return whether ``settlement`` falls in the ex-dividend period."""
        return is_ex_dividend(self.schedule, settlement, self.ex_dividend_days, self.calendar)

    def accrued_interest(self, settlement: date) -> float:
        """Return accrued interest per :attr:`face`, negative when ex-dividend.

        References
        ----------
        .. [1] ICMA, *Rule 251*.
        """
        return accrued_interest_from_schedule(
            schedule=self.schedule,
            day_count=self.day_count,
            settlement=settlement,
            period_notionals=self.notionals,
            period_rates=self.coupon_rates,
            ex_dividend_days=self.ex_dividend_days,
            calendar=self.calendar,
        )

    # -- constructors ------------------------------------------------------

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        issue_date: date,
        maturity_date: date,
        coupon_rate: float | tuple[float, ...],
        frequency: Frequency,
        day_count: DayCount,
        calendar: HolidayCalendar,
        business_day_convention: BusinessDayConvention,
        termination_business_day_convention: BusinessDayConvention,
        date_generation: DateGeneration,
        end_of_month: bool,
        settlement_days: int,
        ex_dividend_days: int,
        face: float,
        redemption: float,
        notionals: tuple[float, ...] | None = None,
        first_coupon_date: date | None = None,
        penultimate_coupon_date: date | None = None,
    ) -> FixedRateBond:
        """Build a bond from fully explicit conventions.

        Every convention is a required keyword argument. This is the constructor the
        named presets below delegate to, and the one to use for an instrument whose
        terms do not match a preset.

        Parameters
        ----------
        coupon_rate
            A single rate for a bullet or amortizer, or a tuple of per-period rates for
            a step-up. A tuple must have one entry per schedule period.
        notionals
            Per-period outstanding notional for an amortizer, in units of ``face``.
            ``None`` means a constant notional of ``face`` (a bullet).
        first_coupon_date, penultimate_coupon_date
            Coupon date overrides producing front and back stubs respectively.

        Raises
        ------
        ValueError
            If a per-period vector does not match the generated schedule length.
        """
        schedule = Schedule.generate(
            effective_date=issue_date,
            maturity_date=maturity_date,
            frequency=frequency,
            calendar=calendar,
            business_day_convention=business_day_convention,
            termination_business_day_convention=termination_business_day_convention,
            date_generation=date_generation,
            end_of_month=end_of_month,
            first_coupon_date=first_coupon_date,
            penultimate_coupon_date=penultimate_coupon_date,
        )
        n = len(schedule.periods)
        rates = tuple(coupon_rate) if isinstance(coupon_rate, tuple) else tuple([coupon_rate] * n)
        outstanding = notionals if notionals is not None else tuple([face] * n)
        return cls(
            schedule=schedule,
            day_count=day_count,
            coupon_rates=rates,
            notionals=outstanding,
            redemption=redemption,
            face=face,
            settlement_days=settlement_days,
            ex_dividend_days=ex_dividend_days,
            calendar=calendar,
        )

    @classmethod
    def us_treasury(
        cls,
        *,
        issue_date: date,
        maturity_date: date,
        coupon_rate: float,
        first_coupon_date: date | None = None,
    ) -> FixedRateBond:
        """Build a US Treasury note or bond.

        Conventions filled in, stated here so they are visible rather than defaulted:

        =========================  ==========================================
        Frequency                  Semiannual
        Accrual day count          ACT/ACT (ICMA)
        Calendar                   SIFMA US bond market (includes Good Friday)
        Payment adjustment         Following; accrual dates unadjusted
        Redemption adjustment      Unadjusted
        Date generation            Backward from maturity, EOM roll on
        Settlement                 T+1
        Ex-dividend period         None
        Redemption                 Par
        =========================  ==========================================

        References
        ----------
        .. [1] US Treasury, *Uniform Offering Circular*, 31 CFR Part 356, Appendix B.
        .. [2] SIFMA, *US Holiday Schedule*.
        """
        return cls.create(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            frequency=Frequency.SEMIANNUAL,
            day_count=ActActICMA(),
            calendar=UnitedStates(),
            business_day_convention=BusinessDayConvention.FOLLOWING,
            termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
            date_generation=DateGeneration.BACKWARD,
            end_of_month=True,
            settlement_days=1,
            ex_dividend_days=0,
            face=100.0,
            redemption=100.0,
            first_coupon_date=first_coupon_date,
        )

    @classmethod
    def gilt(
        cls,
        *,
        issue_date: date,
        maturity_date: date,
        coupon_rate: float,
        first_coupon_date: date | None = None,
    ) -> FixedRateBond:
        """Build a UK conventional gilt.

        Semiannual, ACT/ACT (ICMA), London calendar, T+1, and a **seven business day
        ex-dividend period** — the distinguishing feature, which makes accrued interest
        negative for a week before each coupon.

        References
        ----------
        .. [1] UK Debt Management Office, *Formulae for Calculating Gilt Prices from
           Yields*, Section 1.
        """
        return cls.create(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            frequency=Frequency.SEMIANNUAL,
            day_count=ActActICMA(),
            calendar=UnitedKingdom(),
            business_day_convention=BusinessDayConvention.FOLLOWING,
            termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
            date_generation=DateGeneration.BACKWARD,
            end_of_month=False,
            settlement_days=1,
            ex_dividend_days=7,
            face=100.0,
            redemption=100.0,
            first_coupon_date=first_coupon_date,
        )

    @classmethod
    def bund(
        cls,
        *,
        issue_date: date,
        maturity_date: date,
        coupon_rate: float,
        first_coupon_date: date | None = None,
    ) -> FixedRateBond:
        """Build a German federal bond (Bund).

        Annual coupon, ACT/ACT (ICMA), TARGET calendar, T+2, no ex-dividend period.

        References
        ----------
        .. [1] Deutsche Finanzagentur, *Federal securities: terms and conditions*.
        """
        return cls.create(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            frequency=Frequency.ANNUAL,
            day_count=ActActICMA(),
            calendar=Target(),
            business_day_convention=BusinessDayConvention.FOLLOWING,
            termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
            date_generation=DateGeneration.BACKWARD,
            end_of_month=False,
            settlement_days=2,
            ex_dividend_days=0,
            face=100.0,
            redemption=100.0,
            first_coupon_date=first_coupon_date,
        )
