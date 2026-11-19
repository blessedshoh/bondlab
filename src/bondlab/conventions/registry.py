"""Per-market convention bundles.

This module holds the library's **only** module-level singletons, and they are permitted
by Invariant 4 on three conditions, all of which hold: they are explicit, they are
documented, and they are read-only after import (:class:`~types.MappingProxyType`, with
frozen values).

A :class:`MarketConventions` bundle is not a default. Nothing in the library reaches for
one implicitly. It is a *named* description of what a market does, which a caller must
ask for by name — and having asked, can print, diff against a term sheet, and override
field by field.

.. warning::
    A bundle describes the **typical** issue in a market. Individual issues deviate: a
    Treasury with an odd first coupon, a corporate on 30/360 rather than ACT/ACT, a gilt
    issued before the 1998 ex-dividend change. Read the term sheet.

.. note::
    Uzbek government securities (UMFS) deliberately have **no bundle here**, and their
    earlier one was removed rather than corrected. A bundle can only express parameter
    values for the generic month-based schedule roll, and Uzbek coupon bonds do not roll
    in months -- they step in fixed 182-day increments. Any bundle would therefore
    generate a schedule that disagrees with the Central Bank's published one from the
    third coupon onward, which is worse than having no preset at all. Use
    :mod:`bondlab.markets.uzbekistan`.

References
----------
.. [1] ISDA, *2006 ISDA Definitions*, Section 4.16.
.. [2] ICMA, *Rule 251*.
.. [3] US Treasury, *Uniform Offering Circular*, 31 CFR Part 356.
.. [4] UK Debt Management Office, *Formulae for Calculating Gilt Prices from Yields*.
.. [5] Deutsche Finanzagentur, *Federal securities: terms and conditions*.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

from bondlab.conventions.quoting import Compounding, YieldConvention
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.time.calendars import (
    HolidayCalendar,
    Target,
    UnitedKingdom,
    UnitedStates,
    Uzbekistan,
    WeekendOnly,
)
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.daycount import (
    Act360,
    Act365Fixed,
    Act365Leap,
    ActActICMA,
    ActActISDA,
    DayCount,
    NoLeap365,
    Thirty360,
    ThirtyE360,
    ThirtyE360ISDA,
)
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration

__all__ = [
    "CALENDARS",
    "DAY_COUNTS",
    "MARKETS",
    "MarketConventions",
]


@dataclass(frozen=True, slots=True)
class MarketConventions:
    """Everything needed to build a bond in one market, stated rather than assumed.

    Attributes
    ----------
    name
        Human-readable market name.
    currency
        ISO 4217 code.
    frequency
        Coupon frequency.
    day_count
        Accrual day count.
    calendar
        Settlement and payment calendar.
    business_day_convention
        Applied to intermediate coupon payment dates.
    termination_business_day_convention
        Applied to the redemption payment date. Often ``UNADJUSTED`` even where coupons
        adjust, because redemption is contractual.
    date_generation
        Roll direction for schedule generation.
    end_of_month
        Whether the EOM roll rule applies.
    settlement_days
        Settlement lag in business days.
    ex_dividend_days
        Ex-dividend period in business days. Zero where the market has none.
    yield_convention
        How yields are quoted in this market.
    """

    name: str
    currency: str
    frequency: Frequency
    day_count: DayCount
    calendar: HolidayCalendar
    business_day_convention: BusinessDayConvention
    termination_business_day_convention: BusinessDayConvention
    date_generation: DateGeneration
    end_of_month: bool
    settlement_days: int
    ex_dividend_days: int
    yield_convention: YieldConvention

    def build(
        self,
        *,
        issue_date: date,
        maturity_date: date,
        coupon_rate: float,
        face: float = 100.0,
        redemption: float = 100.0,
        first_coupon_date: date | None = None,
        penultimate_coupon_date: date | None = None,
    ) -> FixedRateBond:
        """Build a bond in this market's conventions.

        Every convention comes from the bundle, visibly — the bundle is the
        documentation of what was assumed.
        """
        return FixedRateBond.create(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            frequency=self.frequency,
            day_count=self.day_count,
            calendar=self.calendar,
            business_day_convention=self.business_day_convention,
            termination_business_day_convention=self.termination_business_day_convention,
            date_generation=self.date_generation,
            end_of_month=self.end_of_month,
            settlement_days=self.settlement_days,
            ex_dividend_days=self.ex_dividend_days,
            face=face,
            redemption=redemption,
            first_coupon_date=first_coupon_date,
            penultimate_coupon_date=penultimate_coupon_date,
        )

    def describe(self) -> tuple[tuple[str, str], ...]:
        """Return the bundle as label/value pairs, for printing next to a term sheet."""
        return (
            ("Market", self.name),
            ("Currency", self.currency),
            ("Frequency", self.frequency.name.title()),
            ("Day count", self.day_count.name),
            ("Calendar", self.calendar.name),
            ("Payment adjustment", self.business_day_convention.value.replace("_", " ")),
            (
                "Redemption adjustment",
                self.termination_business_day_convention.value.replace("_", " "),
            ),
            ("Date generation", self.date_generation.value),
            ("End-of-month roll", "yes" if self.end_of_month else "no"),
            ("Settlement", f"T+{self.settlement_days}"),
            (
                "Ex-dividend",
                f"{self.ex_dividend_days} business days" if self.ex_dividend_days else "none",
            ),
            ("Yield quoted", self.yield_convention.description),
        )


_US_TREASURY = MarketConventions(
    name="US Treasury",
    currency="USD",
    frequency=Frequency.SEMIANNUAL,
    day_count=ActActICMA(),
    calendar=UnitedStates(),
    business_day_convention=BusinessDayConvention.FOLLOWING,
    termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
    date_generation=DateGeneration.BACKWARD,
    end_of_month=True,
    settlement_days=1,
    ex_dividend_days=0,
    yield_convention=YieldConvention.street(Frequency.SEMIANNUAL),
)

_UK_GILT = MarketConventions(
    name="UK Gilt",
    currency="GBP",
    frequency=Frequency.SEMIANNUAL,
    day_count=ActActICMA(),
    calendar=UnitedKingdom(),
    business_day_convention=BusinessDayConvention.FOLLOWING,
    termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
    date_generation=DateGeneration.BACKWARD,
    end_of_month=False,
    settlement_days=1,
    ex_dividend_days=7,
    yield_convention=YieldConvention.street(Frequency.SEMIANNUAL),
)

_GERMAN_BUND = MarketConventions(
    name="German Bund",
    currency="EUR",
    frequency=Frequency.ANNUAL,
    day_count=ActActICMA(),
    calendar=Target(),
    business_day_convention=BusinessDayConvention.FOLLOWING,
    termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
    date_generation=DateGeneration.BACKWARD,
    end_of_month=False,
    settlement_days=2,
    ex_dividend_days=0,
    yield_convention=YieldConvention.street(Frequency.ANNUAL),
)

_JGB = MarketConventions(
    name="Japanese Government Bond",
    currency="JPY",
    frequency=Frequency.SEMIANNUAL,
    day_count=Act365Fixed(),
    calendar=WeekendOnly(),
    business_day_convention=BusinessDayConvention.FOLLOWING,
    termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
    date_generation=DateGeneration.BACKWARD,
    end_of_month=False,
    settlement_days=2,
    ex_dividend_days=0,
    yield_convention=YieldConvention.street(Frequency.SEMIANNUAL),
)

_EUR_CORPORATE = MarketConventions(
    name="EUR Corporate (Eurobond)",
    currency="EUR",
    frequency=Frequency.ANNUAL,
    day_count=ThirtyE360(),
    calendar=Target(),
    business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    termination_business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    date_generation=DateGeneration.BACKWARD,
    end_of_month=False,
    settlement_days=2,
    ex_dividend_days=0,
    yield_convention=YieldConvention.street(Frequency.ANNUAL),
)

_USD_CORPORATE = MarketConventions(
    name="USD Corporate",
    currency="USD",
    frequency=Frequency.SEMIANNUAL,
    day_count=Thirty360(),
    calendar=UnitedStates(),
    business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    termination_business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    date_generation=DateGeneration.BACKWARD,
    end_of_month=False,
    settlement_days=2,
    ex_dividend_days=0,
    yield_convention=YieldConvention.street(Frequency.SEMIANNUAL),
)

#: Read-only registry of market convention bundles, keyed by short code.
MARKETS: Mapping[str, MarketConventions] = MappingProxyType(
    {
        "UST": _US_TREASURY,
        "GILT": _UK_GILT,
        "BUND": _GERMAN_BUND,
        "JGB": _JGB,
        "EUR_CORP": _EUR_CORPORATE,
        "USD_CORP": _USD_CORPORATE,
    }
)

#: Read-only registry of day count conventions, keyed by market name.
DAY_COUNTS: Mapping[str, DayCount] = MappingProxyType(
    {
        "30/360": Thirty360(),
        "30E/360": ThirtyE360(),
        "30E/360 ISDA": ThirtyE360ISDA(),
        "ACT/360": Act360(),
        "ACT/365F": Act365Fixed(),
        "ACT/365L": Act365Leap(),
        "ACT/ACT ISDA": ActActISDA(),
        "ACT/ACT ICMA": ActActICMA(),
        "NL/365": NoLeap365(),
    }
)

#: Read-only registry of holiday calendars, keyed by name.
CALENDARS: Mapping[str, HolidayCalendar] = MappingProxyType(
    {
        "WeekendOnly": WeekendOnly(),
        "UnitedStates": UnitedStates(),
        "TARGET": Target(),
        "UnitedKingdom": UnitedKingdom(),
        "Uzbekistan": Uzbekistan(),
    }
)

_COMPOUNDING_BY_NAME: Mapping[str, Compounding] = MappingProxyType(
    {
        "simple": Compounding.SIMPLE,
        "compounded": Compounding.COMPOUNDED,
        "continuous": Compounding.CONTINUOUS,
    }
)
