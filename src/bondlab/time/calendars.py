"""Holiday calendars.

A calendar answers one question: is this date a business day in this market? Business
day conventions in :mod:`bondlab.time.conventions` and schedule generation in
:mod:`bondlab.time.schedule` both delegate here, so a wrong holiday moves a payment
date and therefore a price.

Calendars are stateless frozen value objects. Per-year holiday sets are memoised in
module-level :func:`functools.lru_cache` caches — a pure-function memo, not mutable
market state, so Invariant 4 is intact.

References
----------
.. [1] SIFMA, *US Holiday Schedule* (bond market recommendations, which include Good
   Friday and therefore differ from the Federal Reserve calendar).
.. [2] European Central Bank, *TARGET2 closing days*.
.. [3] UK Government, *Bank holidays in England and Wales*.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Protocol, runtime_checkable

__all__ = [
    "HolidayCalendar",
    "JointCalendar",
    "Target",
    "UnitedKingdom",
    "UnitedStates",
    "Uzbekistan",
    "WeekendOnly",
    "easter_sunday",
]

_SATURDAY = 5
_SUNDAY = 6
_MLK_FROM_YEAR = 1986
_JUNETEENTH_FROM_YEAR = 2022
_FEBRUARY = 2


@runtime_checkable
class HolidayCalendar(Protocol):
    """Structural contract for a holiday calendar."""

    @property
    def name(self) -> str:
        """Return the market name of the calendar, e.g. ``"UnitedStates"``."""
        ...

    def is_holiday(self, d: date) -> bool:
        """Return whether ``d`` is a public holiday (weekends excluded from this test)."""
        ...

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` is a settlement day: neither a weekend nor a holiday."""
        ...


def easter_sunday(year: int) -> date:
    """Return Gregorian Easter Sunday for ``year`` by the anonymous Gregorian algorithm.

    References
    ----------
    .. [1] Meeus, J., *Astronomical Algorithms*, 2nd ed., Ch. 8 ("Easter").
    """
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    lam = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * lam) // 433
    month = (h + lam - 7 * m + 90) // 25
    day = (h + lam - 7 * m + 33 * month + 19) % 32
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the ``n``-th ``weekday`` (Mon=0) of ``month``; ``n=-1`` means the last."""
    if n > 0:
        first = date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + timedelta(days=offset + 7 * (n - 1))
    next_month = date(year + month // 12, month % 12 + 1, 1)
    last = next_month - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed_us(d: date) -> date:
    """Apply the US federal observance rule: Saturday back to Friday, Sunday on to Monday."""
    if d.weekday() == _SATURDAY:
        return d - timedelta(days=1)
    if d.weekday() == _SUNDAY:
        return d + timedelta(days=1)
    return d


def _bumped_forward(d: date, taken: set[date]) -> date:
    """Move ``d`` forward to the first weekday not already in ``taken`` (UK substitute day)."""
    while d.weekday() >= _SATURDAY or d in taken:
        d += timedelta(days=1)
    return d


@lru_cache(maxsize=512)
def _us_holidays(year: int) -> frozenset[date]:
    days = {
        _observed_us(date(year, 1, 1)),
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        easter_sunday(year) - timedelta(days=2),  # Good Friday
        _nth_weekday(year, 5, 0, -1),  # Memorial Day
        _observed_us(date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 10, 0, 2),  # Columbus Day
        _observed_us(date(year, 11, 11)),  # Veterans Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed_us(date(year, 12, 25)),
    }
    if year >= _MLK_FROM_YEAR:
        days.add(_nth_weekday(year, 1, 0, 3))  # Martin Luther King Jr. Day
    if year >= _JUNETEENTH_FROM_YEAR:
        days.add(_observed_us(date(year, 6, 19)))  # Juneteenth
    # New Year's Day falling on a Saturday closes the preceding 31 December.
    if date(year + 1, 1, 1).weekday() == _SATURDAY:
        days.add(date(year, 12, 31))
    return frozenset(days)


@lru_cache(maxsize=512)
def _target_holidays(year: int) -> frozenset[date]:
    easter = easter_sunday(year)
    return frozenset(
        {
            date(year, 1, 1),
            easter - timedelta(days=2),  # Good Friday
            easter + timedelta(days=1),  # Easter Monday
            date(year, 5, 1),  # Labour Day
            date(year, 12, 25),
            date(year, 12, 26),
        }
    )


@lru_cache(maxsize=512)
def _uk_holidays(year: int) -> frozenset[date]:
    easter = easter_sunday(year)
    days: set[date] = {
        easter - timedelta(days=2),  # Good Friday
        easter + timedelta(days=1),  # Easter Monday
        _nth_weekday(year, 5, 0, 1),  # Early May Bank Holiday
        _nth_weekday(year, 5, 0, -1),  # Spring Bank Holiday
        _nth_weekday(year, 8, 0, -1),  # Summer Bank Holiday
    }
    days.add(_bumped_forward(date(year, 1, 1), days))
    days.add(_bumped_forward(date(year, 12, 25), days))
    days.add(_bumped_forward(date(year, 12, 26), days))
    return frozenset(days)


@lru_cache(maxsize=512)
def _uz_holidays(year: int) -> frozenset[date]:
    days = {
        date(year, 1, 1),  # New Year
        date(year, 1, 14),  # Defenders of the Motherland Day
        date(year, 3, 8),  # International Women's Day
        date(year, 3, 21),  # Navruz
        date(year, 5, 9),  # Day of Remembrance and Honour
        date(year, 9, 1),  # Independence Day
        date(year, 10, 1),  # Teachers' and Instructors' Day
        date(year, 12, 8),  # Constitution Day
    }
    days |= _islamic_holidays(year)
    return frozenset(days)


@dataclass(frozen=True, slots=True)
class WeekendOnly:
    """A calendar with no public holidays: Saturday and Sunday only.

    Useful as an explicit statement that a market's holidays are not being modelled,
    rather than as a silent default.
    """

    @property
    def name(self) -> str:
        """Return ``"WeekendOnly"``."""
        return "WeekendOnly"

    def is_holiday(self, d: date) -> bool:
        """Return ``False``; this calendar has no public holidays."""
        del d
        return False

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` falls Monday to Friday."""
        return d.weekday() < _SATURDAY


@dataclass(frozen=True, slots=True)
class UnitedStates:
    """US bond market (SIFMA) calendar.

    Includes Good Friday, which the Federal Reserve calendar does not — the US bond
    market is closed and Treasury settlement does not occur. Federal holidays follow the
    Saturday-to-Friday / Sunday-to-Monday observance rule. Juneteenth is included from
    2022, Martin Luther King Jr. Day from 1986.

    References
    ----------
    .. [1] SIFMA, *US Holiday Schedule*.
    """

    @property
    def name(self) -> str:
        """Return ``"UnitedStates"``."""
        return "UnitedStates"

    def is_holiday(self, d: date) -> bool:
        """Return whether ``d`` is a US bond market holiday."""
        return d in _us_holidays(d.year)

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` is a US bond market settlement day."""
        return d.weekday() < _SATURDAY and d not in _us_holidays(d.year)


@dataclass(frozen=True, slots=True)
class Target:
    """TARGET2 calendar for euro-denominated settlement.

    Six closing days, none of which shift for weekends: TARGET does not observe
    substitute days.

    References
    ----------
    .. [1] European Central Bank, *TARGET2 closing days*.
    """

    @property
    def name(self) -> str:
        """Return ``"TARGET"``."""
        return "TARGET"

    def is_holiday(self, d: date) -> bool:
        """Return whether ``d`` is a TARGET2 closing day."""
        return d in _target_holidays(d.year)

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` is a TARGET2 operating day."""
        return d.weekday() < _SATURDAY and d not in _target_holidays(d.year)


@dataclass(frozen=True, slots=True)
class UnitedKingdom:
    """England and Wales bank holidays, as used for gilt settlement.

    Christmas Day and Boxing Day falling at a weekend generate substitute weekdays, and
    the substitutes cannot collide — a Christmas Day on Saturday pushes Boxing Day's
    substitute to Tuesday.

    References
    ----------
    .. [1] UK Government, *Bank holidays in England and Wales*.
    """

    @property
    def name(self) -> str:
        """Return ``"UnitedKingdom"``."""
        return "UnitedKingdom"

    def is_holiday(self, d: date) -> bool:
        """Return whether ``d`` is an England and Wales bank holiday."""
        return d in _uk_holidays(d.year)

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` is a London settlement day."""
        return d.weekday() < _SATURDAY and d not in _uk_holidays(d.year)


@dataclass(frozen=True, slots=True)
class Uzbekistan:
    """Republic of Uzbekistan public holidays, for UZS government bond settlement.

    Fixed-date holidays are exact. The two Islamic holidays — Ramadan Hayit
    (1 Shawwal) and Qurbon Hayit (10 Dhu al-Hijjah) — are derived from the *tabular*
    Islamic calendar, which can differ from the officially announced date by one day
    because the official date follows observation. Announced dates are used where known
    and computed otherwise.

    Decree-based transfer days (the Cabinet of Ministers routinely moves a holiday
    falling mid-week to create a long weekend) are **not** modelled: they are announced
    annually and cannot be derived. For settlement-critical UZS work, supply your own
    :class:`HolidayCalendar` carrying the published schedule.

    References
    ----------
    .. [1] Labour Code of the Republic of Uzbekistan, Article 133 ("Non-working
       holidays").
    """

    @property
    def name(self) -> str:
        """Return ``"Uzbekistan"``."""
        return "Uzbekistan"

    def is_holiday(self, d: date) -> bool:
        """Return whether ``d`` is an Uzbek public holiday."""
        return d in _uz_holidays(d.year)

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` is an Uzbek settlement day."""
        return d.weekday() < _SATURDAY and d not in _uz_holidays(d.year)


@dataclass(frozen=True, slots=True)
class JointCalendar:
    """The union of several calendars: a business day in all of them, or it is a holiday.

    Used where settlement requires two centres to be open, e.g. a EUR/USD cross-currency
    trade requiring both TARGET and New York.
    """

    calendars: tuple[HolidayCalendar, ...]

    def __post_init__(self) -> None:
        """Reject an empty calendar set."""
        if not self.calendars:
            msg = "JointCalendar requires at least one calendar; received an empty tuple"
            raise ValueError(msg)

    @property
    def name(self) -> str:
        """Return the joined names, e.g. ``"TARGET+UnitedStates"``."""
        return "+".join(c.name for c in self.calendars)

    def is_holiday(self, d: date) -> bool:
        """Return whether ``d`` is a holiday in any constituent calendar."""
        return any(c.is_holiday(d) for c in self.calendars)

    def is_business_day(self, d: date) -> bool:
        """Return whether ``d`` is a business day in every constituent calendar."""
        return all(c.is_business_day(d) for c in self.calendars)


# ---------------------------------------------------------------------------
# Tabular Islamic calendar
# ---------------------------------------------------------------------------

_JD_TO_ORDINAL = 1721425
_ISLAMIC_EPOCH_JD = 1948439

#: Officially announced Gregorian dates, where they are known. Keyed by Gregorian year;
#: values are (Ramadan Hayit, Qurbon Hayit).
_UZ_ISLAMIC_OVERRIDES: dict[int, tuple[date, date]] = {
    2022: (date(2022, 5, 2), date(2022, 7, 9)),
    2023: (date(2023, 4, 21), date(2023, 6, 28)),
    2024: (date(2024, 4, 10), date(2024, 6, 16)),
    2025: (date(2025, 3, 30), date(2025, 6, 6)),
    2026: (date(2026, 3, 20), date(2026, 5, 27)),
}


def _islamic_to_gregorian(islamic_year: int, islamic_month: int, islamic_day: int) -> date:
    """Convert a tabular Islamic date to Gregorian.

    Uses the arithmetic ("tabular") Islamic calendar with the 30-year intercalation
    cycle, which is deterministic and therefore reproducible, unlike observation-based
    announcement.

    References
    ----------
    .. [1] Reingold, E. M. and Dershowitz, N., *Calendrical Calculations*, 4th ed.,
       Ch. 7 ("The Islamic Calendar").
    """
    jd = (
        islamic_day
        + -(-59 * (islamic_month - 1) // 2)  # ceil(29.5 * (month - 1))
        + (islamic_year - 1) * 354
        + (3 + 11 * islamic_year) // 30
        + _ISLAMIC_EPOCH_JD
    )
    return date.fromordinal(jd - _JD_TO_ORDINAL)


def _islamic_holidays(gregorian_year: int) -> set[date]:
    """Return Ramadan Hayit and Qurbon Hayit falling in ``gregorian_year``."""
    override = _UZ_ISLAMIC_OVERRIDES.get(gregorian_year)
    if override is not None:
        return set(override)
    days: set[date] = set()
    # An Islamic year is ~354 days, so a single Gregorian year can contain two
    # occurrences of the same feast (or none). The 33/32 ratio only locates the Hijri
    # year approximately, so scan a band around it and keep whatever lands in range.
    base = int((gregorian_year - 622) * 33 / 32) + 1
    for hijri_year in range(base - 3, base + 3):
        for month, day in ((10, 1), (12, 10)):  # 1 Shawwal, 10 Dhu al-Hijjah
            candidate = _islamic_to_gregorian(hijri_year, month, day)
            if candidate.year == gregorian_year:
                days.add(candidate)
    return days
