"""Coupon schedule generation.

A schedule is the list of accrual periods and payment dates implied by an instrument's
terms. Generating it is where stubs, the end-of-month roll, and business day adjustment
all interact, and where a one-day error becomes a permanent mispricing.

Two dates are kept distinct throughout and must not be conflated:

* the **accrual** dates, which are unadjusted and drive the day count;
* the **payment** date, which is the accrual end rolled by the business day convention.

Conflating them overstates or understates accrued interest whenever a coupon date falls
at a weekend.

References
----------
.. [1] ISDA, *2006 ISDA Definitions*, Sections 4.12 and 4.13.
.. [2] ICMA, *Rule 251*, treatment of irregular first and last coupon periods.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from itertools import pairwise

from bondlab.time.calendars import HolidayCalendar
from bondlab.time.conventions import BusinessDayConvention, adjust
from bondlab.time.daycount import CouponPeriod
from bondlab.time.frequency import Frequency, add_months, is_end_of_month

__all__ = ["DateGeneration", "Schedule", "SchedulePeriod"]

_MAX_PERIODS = 4000


class DateGeneration(Enum):
    """Direction in which regular coupon dates are rolled out.

    Attributes
    ----------
    BACKWARD
        Step back from maturity. Any residual period lands at the **front**, producing a
        front stub. This is the market default for bonds: the maturity date and the
        coupon dates preceding it are the contractual anchors.
    FORWARD
        Step forward from the effective date. Any residual period lands at the **back**,
        producing a back stub.
    """

    BACKWARD = "backward"
    FORWARD = "forward"


@dataclass(frozen=True, slots=True)
class SchedulePeriod:
    """One accrual period and the payment it gives rise to.

    Attributes
    ----------
    accrual_start, accrual_end
        Unadjusted period boundaries; these drive the day count.
    payment_date
        ``accrual_end`` rolled under the business day convention.
    is_stub
        Whether this period is irregular (shorter or longer than ``1/frequency``).
    is_final
        Whether this period ends at the instrument's termination date.
    reference_start, reference_end
        Notional (quasi-)coupon period boundaries for ACT/ACT (ICMA). Equal to the
        accrual boundaries for regular periods; for stubs they span whole notional
        periods, which is what Rule 251 divides by.
    """

    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool
    is_final: bool
    reference_start: date
    reference_end: date

    def coupon_period(self, frequency: Frequency) -> CouponPeriod:
        """Return the :class:`~bondlab.time.daycount.CouponPeriod` view of this period."""
        return CouponPeriod(
            accrual_start=self.accrual_start,
            accrual_end=self.accrual_end,
            payment_date=self.payment_date,
            frequency=frequency,
            reference_start=self.reference_start,
            reference_end=self.reference_end,
            is_final=self.is_final,
        )


@dataclass(frozen=True, slots=True)
class Schedule:
    """An ordered, contiguous set of accrual periods running to maturity.

    Construct with :meth:`generate`; the constructor itself performs no rolling, so a
    caller holding a bespoke set of dates (a restructured bond, say) can build one
    directly.
    """

    periods: tuple[SchedulePeriod, ...]
    frequency: Frequency
    calendar: HolidayCalendar
    business_day_convention: BusinessDayConvention

    def __post_init__(self) -> None:
        """Validate that periods are non-empty and contiguous."""
        if not self.periods:
            msg = "Schedule requires at least one period; received none"
            raise ValueError(msg)
        for earlier, later in zip(self.periods[:-1], self.periods[1:], strict=True):
            if earlier.accrual_end != later.accrual_start:
                msg = (
                    f"schedule is not contiguous: period ending {earlier.accrual_end} "
                    f"is followed by a period starting {later.accrual_start}"
                )
                raise ValueError(msg)

    @property
    def effective_date(self) -> date:
        """Return the first accrual start (the dated date)."""
        return self.periods[0].accrual_start

    @property
    def maturity_date(self) -> date:
        """Return the final accrual end (the termination date)."""
        return self.periods[-1].accrual_end

    @property
    def accrual_dates(self) -> tuple[date, ...]:
        """Return every accrual boundary, earliest first."""
        return (self.periods[0].accrual_start, *(p.accrual_end for p in self.periods))

    @property
    def payment_dates(self) -> tuple[date, ...]:
        """Return the adjusted payment date of every period."""
        return tuple(p.payment_date for p in self.periods)

    def period_containing(self, d: date) -> SchedulePeriod | None:
        """Return the period whose accrual span contains ``d``, or ``None``.

        The span is half-open, ``[accrual_start, accrual_end)``, so a date falling on a
        coupon date belongs to the period that is starting, not the one that just ended.
        The maturity date itself belongs to the final period.
        """
        for period in self.periods:
            if period.accrual_start <= d < period.accrual_end:
                return period
        if d == self.maturity_date:
            return self.periods[-1]
        return None

    @classmethod
    def generate(
        cls,
        *,
        effective_date: date,
        maturity_date: date,
        frequency: Frequency,
        calendar: HolidayCalendar,
        business_day_convention: BusinessDayConvention,
        termination_business_day_convention: BusinessDayConvention,
        date_generation: DateGeneration,
        end_of_month: bool,
        first_coupon_date: date | None,
        penultimate_coupon_date: date | None,
    ) -> Schedule:
        """Roll out a coupon schedule.

        Every parameter is keyword-only and required (Invariant 3): there is no
        market-neutral default for any of them. Use the presets on the instrument
        classes — ``FixedRateBond.us_treasury(...)`` — to fill them in visibly.

        Parameters
        ----------
        effective_date
            Dated date; interest begins accruing here.
        maturity_date
            Termination date; must be strictly after ``effective_date``.
        frequency
            Coupon frequency. ``Frequency.ONCE`` yields a single period.
        calendar
            Calendar used for payment date adjustment.
        business_day_convention
            Applied to intermediate coupon payment dates.
        termination_business_day_convention
            Applied to the final payment date. Frequently ``UNADJUSTED`` even where
            intermediate coupons are adjusted, because redemption is contractual.
        date_generation
            ``BACKWARD`` rolls from maturity (stub at the front), ``FORWARD`` rolls from
            the effective date (stub at the back).
        end_of_month
            Whether to apply the EOM roll rule when the anchor date is a month end.
        first_coupon_date
            Explicit first coupon date, forcing a front stub. Pass a date more than one
            period after ``effective_date`` to obtain a **long** front stub.
        penultimate_coupon_date
            Explicit last regular coupon date, forcing a back stub. Pass a date more
            than one period before ``maturity_date`` to obtain a **long** back stub.

        Returns
        -------
        Schedule
            The generated schedule.

        Raises
        ------
        ValueError
            If the dates are inconsistent, or if a coupon override falls outside
            ``(effective_date, maturity_date)``.

        References
        ----------
        .. [1] ISDA, *2006 ISDA Definitions*, Section 4.13.
        """
        _validate_generate_inputs(
            effective_date=effective_date,
            maturity_date=maturity_date,
            first_coupon_date=first_coupon_date,
            penultimate_coupon_date=penultimate_coupon_date,
        )

        if frequency is Frequency.ONCE:
            unadjusted = [effective_date, maturity_date]
        else:
            unadjusted = _regular_dates(
                effective_date=effective_date,
                maturity_date=maturity_date,
                frequency=frequency,
                date_generation=date_generation,
                end_of_month=end_of_month,
                first_coupon_date=first_coupon_date,
                penultimate_coupon_date=penultimate_coupon_date,
            )

        periods = _build_periods(
            unadjusted=unadjusted,
            frequency=frequency,
            calendar=calendar,
            business_day_convention=business_day_convention,
            termination_business_day_convention=termination_business_day_convention,
            end_of_month=end_of_month,
        )
        return cls(
            periods=tuple(periods),
            frequency=frequency,
            calendar=calendar,
            business_day_convention=business_day_convention,
        )


def _validate_generate_inputs(
    *,
    effective_date: date,
    maturity_date: date,
    first_coupon_date: date | None,
    penultimate_coupon_date: date | None,
) -> None:
    if maturity_date <= effective_date:
        msg = f"maturity {maturity_date} does not follow effective date {effective_date}"
        raise ValueError(msg)
    if first_coupon_date is not None and not (effective_date < first_coupon_date <= maturity_date):
        msg = (
            f"first_coupon_date {first_coupon_date} must lie in ({effective_date}, {maturity_date}]"
        )
        raise ValueError(msg)
    if penultimate_coupon_date is not None and not (
        effective_date <= penultimate_coupon_date < maturity_date
    ):
        msg = (
            f"penultimate_coupon_date {penultimate_coupon_date} must lie in "
            f"[{effective_date}, {maturity_date})"
        )
        raise ValueError(msg)
    if (
        first_coupon_date is not None
        and penultimate_coupon_date is not None
        and penultimate_coupon_date < first_coupon_date
    ):
        msg = (
            f"penultimate_coupon_date {penultimate_coupon_date} precedes "
            f"first_coupon_date {first_coupon_date}"
        )
        raise ValueError(msg)


def _regular_dates(
    *,
    effective_date: date,
    maturity_date: date,
    frequency: Frequency,
    date_generation: DateGeneration,
    end_of_month: bool,
    first_coupon_date: date | None,
    penultimate_coupon_date: date | None,
) -> list[date]:
    """Return the unadjusted accrual boundaries, earliest first."""
    months = frequency.months
    start_anchor = first_coupon_date if first_coupon_date is not None else effective_date
    end_anchor = penultimate_coupon_date if penultimate_coupon_date is not None else maturity_date

    if end_anchor <= start_anchor:
        interior: list[date] = [start_anchor]
    elif date_generation is DateGeneration.BACKWARD:
        interior = _roll_backward(start_anchor, end_anchor, months, end_of_month=end_of_month)
    else:
        interior = _roll_forward(start_anchor, end_anchor, months, end_of_month=end_of_month)

    dates = list(interior)
    if dates[0] > effective_date:
        dates.insert(0, effective_date)
    if dates[-1] < maturity_date:
        dates.append(maturity_date)
    return dates


def _roll_backward(start: date, end: date, months: int, *, end_of_month: bool) -> list[date]:
    eom = end_of_month and is_end_of_month(end)
    dates = [end]
    for step in range(1, _MAX_PERIODS):
        cursor = add_months(end, -months * step, preserve_end_of_month=eom)
        if cursor <= start:
            if cursor == start:
                dates.append(cursor)
            break
        dates.append(cursor)
    else:  # pragma: no cover - defensive
        msg = f"schedule from {start} to {end} exceeded {_MAX_PERIODS} periods"
        raise ValueError(msg)
    dates.reverse()
    if dates[0] > start:
        dates.insert(0, start)
    return dates


def _roll_forward(start: date, end: date, months: int, *, end_of_month: bool) -> list[date]:
    eom = end_of_month and is_end_of_month(start)
    dates = [start]
    for step in range(1, _MAX_PERIODS):
        cursor = add_months(start, months * step, preserve_end_of_month=eom)
        if cursor >= end:
            if cursor == end:
                dates.append(cursor)
            break
        dates.append(cursor)
    else:  # pragma: no cover - defensive
        msg = f"schedule from {start} to {end} exceeded {_MAX_PERIODS} periods"
        raise ValueError(msg)
    if dates[-1] < end:
        dates.append(end)
    return dates


def _build_periods(
    *,
    unadjusted: list[date],
    frequency: Frequency,
    calendar: HolidayCalendar,
    business_day_convention: BusinessDayConvention,
    termination_business_day_convention: BusinessDayConvention,
    end_of_month: bool,
) -> list[SchedulePeriod]:
    periods: list[SchedulePeriod] = []
    last_index = len(unadjusted) - 2
    for index, (accrual_start, accrual_end) in enumerate(pairwise(unadjusted)):
        is_final = index == last_index
        convention = termination_business_day_convention if is_final else business_day_convention
        is_stub = frequency is not Frequency.ONCE and not _is_regular(
            accrual_start, accrual_end, frequency, end_of_month=end_of_month
        )
        reference_start, reference_end = _reference_bounds(
            accrual_start,
            accrual_end,
            frequency,
            is_stub=is_stub,
            is_front=index == 0,
            end_of_month=end_of_month,
        )
        periods.append(
            SchedulePeriod(
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=adjust(accrual_end, convention, calendar),
                is_stub=is_stub,
                is_final=is_final,
                reference_start=reference_start,
                reference_end=reference_end,
            )
        )
    return periods


def _is_regular(start: date, end: date, frequency: Frequency, *, end_of_month: bool) -> bool:
    eom = end_of_month and is_end_of_month(end)
    return add_months(end, -frequency.months, preserve_end_of_month=eom) == start


def _reference_bounds(
    accrual_start: date,
    accrual_end: date,
    frequency: Frequency,
    *,
    is_stub: bool,
    is_front: bool,
    end_of_month: bool,
) -> tuple[date, date]:
    """Return the notional coupon period bounds used by ACT/ACT (ICMA).

    A front stub's notional period is anchored on its (regular) end date and extends
    backwards in whole periods until it covers the accrual start. A back stub's is
    anchored on its (regular) start date and extends forwards. Regular periods are their
    own notional period.
    """
    if not is_stub or frequency is Frequency.ONCE:
        return accrual_start, accrual_end
    if is_front:
        return accrual_start, accrual_end
    eom = end_of_month and is_end_of_month(accrual_start)
    reference_end = accrual_start
    for step in range(1, _MAX_PERIODS):
        reference_end = add_months(
            accrual_start, frequency.months * step, preserve_end_of_month=eom
        )
        if reference_end >= accrual_end:
            break
    return accrual_start, reference_end
