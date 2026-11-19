r"""Uzbek government securities (UMFS).

Government treasury bonds are issued on behalf of the Republic of Uzbekistan by the
Ministry of Economy and Finance, with the Central Bank acting as fiscal agent and
placement running through the Uzbek Republican Currency Exchange (UZCE). Two instrument
families trade: **discount bills** and **fixed-coupon bonds**, both under codes of the
form ``28044UMFS``.

Why this market needs its own module
------------------------------------

Everything else in :mod:`bondlab` rolls coupon schedules in **whole calendar months**,
because that is what ISDA 4.13 describes and what almost every market does. Uzbek
coupon bonds do not. Their coupon dates step forward in **fixed 182-day increments**
from the value date, with the residual absorbed by the final period — so the dates drift
backwards through the calendar rather than landing on an anniversary.

The published schedule for **28044UMFS** (ISIN UZA000005951, auctioned 2 June 2026)
settles the question:

===========================  ===========  ==============
Coupon                       Published    Days from value
===========================  ===========  ==============
value date                   2026-06-04   --
1                            2026-12-03   182
2                            2027-06-03   364
3                            2027-12-02   546
4                            2028-06-01   728
5                            2028-11-30   910
6 (redemption)               2029-06-03   1095
===========================  ===========  ==============

Five 182-day periods and a 185-day stub. A calendar-month roll would put coupon 3 on
2027-12-03, coupon 5 on 2028-12-03 and redemption on 2029-06-03 — wrong by up to four
days from the third coupon onwards, which misstates accrued interest on every trade
after the second coupon. That is the whole reason this module exists.

The choice of 182 is not arbitrary: it is exactly 26 weeks, so every regular coupon
inherits the weekday of the value date. All five regular coupons of 28044UMFS fall on a
Thursday, as does its 2026-06-04 value date. A value date on a business day therefore
guarantees that no regular coupon can land on a weekend, and business day adjustment is
a no-op except in the final period — where 28044UMFS duly lands on Sunday 3 June 2029.

What is sourced and what is not
-------------------------------

Taken from the Central Bank's published auction announcements and confirmed against
28044UMFS:

* nominal value of **1,000,000 sum** per security;
* **T+2** settlement;
* tenors quoted in **days** (364-day bills, 1,095-day bonds), not in years;
* the 182-day coupon roll and the residual final period;
* auction results rounded to two decimal places.

**Not** published anywhere the author could find, and therefore a required, visible
parameter rather than a silent assumption: the **accrued interest day count**. The
presets below fill in ACT/365F, which is the basis consistent with a 182-day roll and
with local money-market practice, and they say so in their own bodies. Check it against
the term sheet before trading off these numbers — under Invariant 3 a preset is a
statement of what was assumed, not a claim that the assumption is right.

References
----------
.. [1] Central Bank of the Republic of Uzbekistan, *Securities issued by the Ministry of
   Economy and Finance of the Republic of Uzbekistan* (fiscal agent operations),
   https://cbu.uz/en/monetary-policy/operations/fiscal-agent/
.. [2] Central Bank of the Republic of Uzbekistan, government securities auction
   announcement for 28044UMFS, 2 June 2026,
   https://cbu.uz/en/monetary-policy/operations/advertisement/3916231/
.. [3] JSC Uzbek Republican Currency Exchange, *Government bonds market*,
   https://www.uzrvb.uz/en/rynki-i-torgi/government-bonds-market/
"""

from __future__ import annotations

from datetime import date, timedelta
from itertools import pairwise

from bondlab.conventions.quoting import Compounding, YieldConvention
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.time.calendars import Uzbekistan
from bondlab.time.conventions import BusinessDayConvention, adjust
from bondlab.time.daycount import Act365Fixed, DayCount
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import Schedule, SchedulePeriod

__all__ = [
    "UZ_AUCTION_PRICE_DECIMALS",
    "UZ_COUPON_PERIOD_DAYS",
    "UZ_NOMINAL_SUM",
    "UZ_SETTLEMENT_DAYS",
    "uz_bill_price_from_yield",
    "uz_bill_yield_from_price",
    "uz_coupon_schedule",
    "uz_treasury_bill",
    "uz_treasury_bond",
    "uz_yield_convention",
]

#: Nominal value of one security, in sum. Published in every auction announcement.
UZ_NOMINAL_SUM = 1_000_000

#: Settlement lag. Auction announcements state the "T+2 method".
UZ_SETTLEMENT_DAYS = 2

#: Length of a regular coupon period, in days. Confirmed against 28044UMFS.
UZ_COUPON_PERIOD_DAYS = 182

#: Auction results are published "by mathematical rounding method two decimal places".
UZ_AUCTION_PRICE_DECIMALS = 2

_DAYS_PER_YEAR = 365.0


def uz_coupon_schedule(
    *,
    value_date: date,
    redemption_date: date,
    coupon_period_days: int = UZ_COUPON_PERIOD_DAYS,
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING,
) -> Schedule:
    """Build the coupon schedule of an Uzbek treasury bond by a fixed-day roll.

    Coupon dates are ``value_date + k * coupon_period_days`` for as long as a whole
    period fits; the remainder becomes a final, longer period ending on the redemption
    date. This reproduces the Central Bank's published schedules exactly.

    Parameters
    ----------
    value_date
        The date circulation starts and interest begins accruing. This is **not** the
        auction date: for 28044UMFS the auction was 2 June 2026 and the value date
        4 June 2026, two business days later.
    redemption_date
        Final repayment date.
    coupon_period_days
        Regular period length. 182 for every issue observed; exposed because it is an
        observation about current practice, not a law.
    business_day_convention
        Applied to payment dates. Accrual dates are left unadjusted, as everywhere else
        in the library.

    Returns
    -------
    Schedule
        Contiguous accrual periods from ``value_date`` to ``redemption_date``. The final
        period is flagged as a stub whenever it is not exactly ``coupon_period_days``
        long.

    Raises
    ------
    ValueError
        If ``redemption_date`` does not follow ``value_date``, or if
        ``coupon_period_days`` is not positive.

    Examples
    --------
    The published schedule of 28044UMFS:

    >>> from datetime import date
    >>> schedule = uz_coupon_schedule(value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3))
    >>> [str(d) for d in schedule.accrual_dates[1:]]
    ['2026-12-03', '2027-06-03', '2027-12-02', '2028-06-01', '2028-11-30', '2029-06-03']

    References
    ----------
    .. [1] Central Bank of the Republic of Uzbekistan, auction announcement for
       28044UMFS, 2 June 2026.
    """
    if redemption_date <= value_date:
        msg = f"redemption {redemption_date} does not follow the value date {value_date}"
        raise ValueError(msg)
    if coupon_period_days <= 0:
        msg = f"coupon_period_days must be positive; received {coupon_period_days}"
        raise ValueError(msg)

    total_days = (redemption_date - value_date).days
    whole_periods = total_days // coupon_period_days
    # A final period shorter than a whole one is folded into its predecessor, so the
    # residual is always at least coupon_period_days. That is what the published
    # schedules show: 28044UMFS runs five 182-day periods and one of 185, not six of
    # 182 plus a 3-day fragment.
    if total_days % coupon_period_days == 0:
        boundaries = [
            value_date + timedelta(days=coupon_period_days * k) for k in range(whole_periods + 1)
        ]
    else:
        boundaries = [
            value_date + timedelta(days=coupon_period_days * k) for k in range(whole_periods)
        ]
        boundaries.append(redemption_date)

    calendar = Uzbekistan()
    periods: list[SchedulePeriod] = []
    last = len(boundaries) - 2
    for index, (start, end) in enumerate(pairwise(boundaries)):
        periods.append(
            SchedulePeriod(
                accrual_start=start,
                accrual_end=end,
                payment_date=adjust(end, business_day_convention, calendar),
                is_stub=(end - start).days != coupon_period_days,
                is_final=index == last,
                reference_start=start,
                reference_end=end,
            )
        )
    return Schedule(
        periods=tuple(periods),
        frequency=Frequency.SEMIANNUAL,
        calendar=calendar,
        business_day_convention=business_day_convention,
    )


def uz_treasury_bond(
    *,
    value_date: date,
    redemption_date: date,
    coupon_rate: float,
    day_count: DayCount | None = None,
    coupon_period_days: int = UZ_COUPON_PERIOD_DAYS,
    face: float = 100.0,
) -> FixedRateBond:
    """Build an Uzbek fixed-coupon treasury bond (UMFS).

    Conventions filled in, stated here so they are visible rather than defaulted:

    =========================  ==================================================
    Coupon roll                Fixed 182-day steps from the value date
    Final period               Absorbs the residual; longer than a regular period
    Accrual day count          ACT/365F  -- **not published; see module docstring**
    Calendar                   Uzbekistan
    Payment adjustment         Following
    Settlement                 T+2
    Nominal                    1,000,000 sum per security
    Redemption                 Par
    =========================  ==================================================

    Parameters
    ----------
    value_date
        Start of circulation, two business days after the auction.
    redemption_date
        Final repayment date.
    coupon_rate
        Annual coupon as a decimal (``0.13`` for the 13% of 28044UMFS).
    day_count
        Accrual basis. ``None`` selects ACT/365F, which is the module's stated
        assumption rather than a published fact. Pass one explicitly to override.
    coupon_period_days
        Regular coupon period length in days.
    face
        Quotation basis. Defaults to 100 so prices are comparable with the rest of the
        library; pass :data:`UZ_NOMINAL_SUM` to work in sum per security.

    References
    ----------
    .. [1] Central Bank of the Republic of Uzbekistan, auction announcement for
       28044UMFS, 2 June 2026.
    """
    schedule = uz_coupon_schedule(
        value_date=value_date,
        redemption_date=redemption_date,
        coupon_period_days=coupon_period_days,
    )
    count = len(schedule.periods)
    return FixedRateBond(
        schedule=schedule,
        day_count=day_count if day_count is not None else Act365Fixed(),
        coupon_rates=tuple([coupon_rate] * count),
        notionals=tuple([face] * count),
        redemption=100.0,
        face=face,
        settlement_days=UZ_SETTLEMENT_DAYS,
        ex_dividend_days=0,
        calendar=Uzbekistan(),
    )


def uz_treasury_bill(
    *,
    value_date: date,
    redemption_date: date,
    day_count: DayCount | None = None,
    face: float = 100.0,
) -> FixedRateBond:
    """Build an Uzbek discount treasury bill (UMFS).

    Bills carry no coupon and are sold at a discount; the observed tenor is 364 days.
    Conventions filled in: ACT/365F, Uzbekistan calendar, following adjustment, T+2,
    redemption at par.

    Note that the auction quotes a **yield**, not a discount rate in the US Treasury
    bill sense. Use :func:`uz_bill_price_from_yield` to convert.

    References
    ----------
    .. [1] Central Bank of the Republic of Uzbekistan, government securities auction
       announcement, 14 January 2025 (364-day bill, T+2, 1,000,000 sum nominal).
    """
    from bondlab.instruments.zero_coupon import zero_coupon_bond  # noqa: PLC0415

    return zero_coupon_bond(
        issue_date=value_date,
        maturity_date=redemption_date,
        day_count=day_count if day_count is not None else Act365Fixed(),
        calendar=Uzbekistan(),
        business_day_convention=BusinessDayConvention.FOLLOWING,
        settlement_days=UZ_SETTLEMENT_DAYS,
        face=face,
        redemption=100.0,
    )


def uz_bill_price_from_yield(
    *, value_date: date, redemption_date: date, annual_yield: float, face: float = 100.0
) -> float:
    r"""Return the price of a discount bill from its quoted annual yield.

    .. math::
        P = \frac{N}{1 + y \cdot d / 365}

    Simple interest on an ACT/365 basis, which is the money-market convention for an
    instrument maturing inside a year. The result is **not** rounded; auction results
    are published to two decimal places (:data:`UZ_AUCTION_PRICE_DECIMALS`) but rounding
    a price before using it in a yield solve loses precision that cannot be recovered.

    Raises
    ------
    ValueError
        If the dates are out of order, or the yield drives the discount factor
        non-positive.

    References
    ----------
    .. [1] Central Bank of the Republic of Uzbekistan, government securities auction
       announcements (364-day discount bills).
    """
    if redemption_date <= value_date:
        msg = f"redemption {redemption_date} does not follow the value date {value_date}"
        raise ValueError(msg)
    days = (redemption_date - value_date).days
    denominator = 1.0 + annual_yield * days / _DAYS_PER_YEAR
    if denominator <= 0.0:
        msg = (
            f"yield {annual_yield} over {days} days makes the simple-interest factor "
            f"{denominator}, which is not positive; no price exists"
        )
        raise ValueError(msg)
    return face / denominator


def uz_bill_yield_from_price(
    *, value_date: date, redemption_date: date, price: float, face: float = 100.0
) -> float:
    r"""Return the annual yield of a discount bill from its price.

    The exact inverse of :func:`uz_bill_price_from_yield`:

    .. math::
        y = \left(\frac{N}{P} - 1\right)\frac{365}{d}

    Raises
    ------
    ValueError
        If ``price`` is not positive or the dates are out of order.
    """
    if redemption_date <= value_date:
        msg = f"redemption {redemption_date} does not follow the value date {value_date}"
        raise ValueError(msg)
    if price <= 0.0:
        msg = f"price must be positive; received {price}"
        raise ValueError(msg)
    days = (redemption_date - value_date).days
    return (face / price - 1.0) * _DAYS_PER_YEAR / days


def uz_yield_convention() -> YieldConvention:
    """Return the quoting convention used for Uzbek coupon bonds.

    Semiannual compounding, simple interest in the final period — the street convention.
    The Central Bank's own **curve** is quoted on continuous compounding
    (:mod:`bondlab.curves.nelson_siegel`); these are different bases for different
    purposes and converting between them is
    :meth:`~bondlab.curves.discount_curve.DiscountCurve.zero_rate`'s job, not something
    to be assumed away.
    """
    return YieldConvention(
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
        simple_final_period=True,
    )
