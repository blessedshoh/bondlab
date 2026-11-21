r"""The U.S. Treasury's daily par yield curve: parsing and curve construction.

The Treasury publishes, for each business day, par yields at fixed maturities ("CMT"
yields), read from its own fitted curve of recently auctioned securities. Each yearly
CSV file has a ``Date`` column and one column per maturity; the set of maturities has
changed over the years (no one-month bill before 2001, no 30-year bond from 2002 to
early 2006, the two-month bill from 2018, the four-month from 2022, the six-week bill
from 2025), so columns are read by their header and a day may lack some maturities.

This module parses that format and builds a discount curve from one day. It does no
network access: fetching the files is the caller's job.

Assumptions, stated rather than defaulted:

* Maturities of six months or less are treated as bills: a single payment at maturity,
  with the published bond-equivalent yield read as a simple ACT/365 rate, which is how
  the Treasury quotes bills of up to half a year.
* Longer maturities are par bonds: a semiannual US Treasury note or bond issued on the
  curve date with a coupon equal to the published yield, priced at 100.

References
----------
.. [1] U.S. Department of the Treasury, *Treasury Yield Curve Methodology* (Interest
   Rate Statistics, Daily Treasury Par Yield Curve Rates): yields are on a
   bond-equivalent basis and read from a monotone convex fit to on-the-run securities.
.. [2] U.S. Department of the Treasury, *Uniform Offering Circular*, 31 CFR Part 356,
   Appendix B, Section I.B (bill yields of a half-year or less: simple interest on an
   actual/365 basis).
"""

from __future__ import annotations

import calendar
import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta

from bondlab.curves.bootstrap import BondQuote, BootstrapInstrument, DepositQuote, bootstrap
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.curves.interpolation import InterpolationScheme
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import dirty_price_from_curve
from bondlab.time.daycount import Act365Fixed

_BILL_MONTHS = 6


@dataclass(frozen=True, slots=True)
class Tenor:
    """A published maturity: its CSV header and its length in whole months or weeks.

    Exactly one of ``months`` and ``weeks`` is non-zero.
    """

    label: str
    months: int
    weeks: int

    def __post_init__(self) -> None:
        """Reject a tenor with both or neither of months and weeks."""
        if (self.months > 0) == (self.weeks > 0) or self.months < 0 or self.weeks < 0:
            msg = (
                f"tenor {self.label!r} needs exactly one positive length; "
                f"received {self.months}m {self.weeks}w"
            )
            raise ValueError(msg)

    @property
    def is_bill(self) -> bool:
        """Whether the Treasury quotes this maturity as a bill (six months or less)."""
        return self.weeks > 0 or self.months <= _BILL_MONTHS

    @property
    def sort_key(self) -> int:
        """Approximate length in days, for ordering only."""
        return self.months * 31 + self.weeks * 7

    def maturity_from(self, day: date) -> date:
        """Return ``day`` moved forward by this tenor, keeping to the month's last day if needed."""
        if self.weeks:
            return day + timedelta(weeks=self.weeks)
        total = day.month - 1 + self.months
        year, month = day.year + total // 12, total % 12 + 1
        return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


TENORS: Mapping[str, Tenor] = {
    t.label: t
    for t in (
        Tenor("1 Mo", 1, 0),
        Tenor("1.5 Month", 0, 6),
        Tenor("2 Mo", 2, 0),
        Tenor("3 Mo", 3, 0),
        Tenor("4 Mo", 4, 0),
        Tenor("6 Mo", 6, 0),
        Tenor("1 Yr", 12, 0),
        Tenor("2 Yr", 24, 0),
        Tenor("3 Yr", 36, 0),
        Tenor("5 Yr", 60, 0),
        Tenor("7 Yr", 84, 0),
        Tenor("10 Yr", 120, 0),
        Tenor("20 Yr", 240, 0),
        Tenor("30 Yr", 360, 0),
    )
}


@dataclass(frozen=True, slots=True)
class TreasuryDay:
    """One business day's par yields, as decimals, keyed by tenor. Missing tenors are absent."""

    day: date
    yields: Mapping[Tenor, float]


def _parse_day(text: str, line: int) -> date:
    try:
        month, day, year = (int(part) for part in text.split("/"))
        return date(year, month, day)
    except ValueError as error:
        msg = f"line {line}: {text!r} is not a MM/DD/YYYY date"
        raise ValueError(msg) from error


def parse_treasury_csv(text: str) -> tuple[TreasuryDay, ...]:
    """Parse one yearly Treasury par-yield CSV file, in the order its rows appear.

    Yields are converted from percent to decimals; blank cells are left out.

    Raises
    ------
    ValueError
        If the text has no ``Date`` header (for example an HTML error page), names an
        unknown maturity, or has a row that is not a date and numbers; the message
        names the line.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Daily Treasury Par Yield Curve Rates*
       (CSV download format).
    """
    rows = list(csv.reader(io.StringIO(text.strip())))
    if not rows or not rows[0] or rows[0][0].strip() != "Date":
        first = text.strip()[:40]
        msg = (
            "not a Treasury par-yield CSV: the first column should be 'Date'; "
            f"the text begins {first!r}"
        )
        raise ValueError(msg)
    header = [cell.strip() for cell in rows[0][1:]]
    unknown = [label for label in header if label not in TENORS]
    if unknown:
        msg = f"unknown maturities in the header: {unknown}; known: {list(TENORS)}"
        raise ValueError(msg)
    days = []
    for line, row in enumerate(rows[1:], start=2):
        if not row or not row[0].strip():
            continue
        day = _parse_day(row[0].strip(), line)
        yields: dict[Tenor, float] = {}
        for label, cell in zip(header, row[1:], strict=False):
            if not cell.strip():
                continue
            try:
                yields[TENORS[label]] = float(cell) / 100.0
            except ValueError as error:
                msg = f"line {line}: {label} value {cell!r} is not a number"
                raise ValueError(msg) from error
        days.append(TreasuryDay(day=day, yields=yields))
    return tuple(days)


@dataclass(frozen=True, slots=True)
class TreasuryCurve:
    """A discount curve built from one day, with the tenors it used and those it lacked."""

    curve: DiscountCurve
    used: tuple[Tenor, ...]
    missing: tuple[Tenor, ...]


def treasury_curve(day: TreasuryDay, scheme: InterpolationScheme) -> TreasuryCurve:
    """Bootstrap a discount curve from one day's par yields under ``scheme``.

    See the module notes for how bills and par bonds are represented.

    Raises
    ------
    ValueError
        If the day has no yields.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*.
    .. [2] Hagan, P. S. and West, G., "Interpolation Methods for Curve Construction",
       *Applied Mathematical Finance* 13(2), 2006 (the schemes available here).
    """
    if not day.yields:
        msg = f"{day.day} has no yields to build a curve from"
        raise ValueError(msg)
    used = tuple(sorted(day.yields, key=lambda tenor: tenor.sort_key))
    missing = tuple(
        sorted(
            (t for t in TENORS.values() if t not in day.yields), key=lambda tenor: tenor.sort_key
        )
    )
    instruments: list[BootstrapInstrument] = []
    for tenor in used:
        rate = day.yields[tenor]
        maturity = tenor.maturity_from(day.day)
        if tenor.is_bill:
            instruments.append(
                DepositQuote(maturity_date=maturity, rate=rate, day_count=Act365Fixed())
            )
        else:
            bond = FixedRateBond.us_treasury(
                issue_date=day.day, maturity_date=maturity, coupon_rate=rate
            )
            instruments.append(BondQuote(bond=bond, clean_price=100.0, settlement_date=day.day))
    curve = bootstrap(
        reference_date=day.day, day_count=Act365Fixed(), scheme=scheme, instruments=instruments
    )
    return TreasuryCurve(curve=curve, used=used, missing=missing)


def treasury_par_yield(curve: DiscountCurve, maturity: date) -> float:
    r"""Return the coupon at which a Treasury note issued on the curve date prices at par.

    A bond's price on a curve is linear in its coupon, :math:`P(c) = P_0 + c\,(P_1 - P_0)`,
    where :math:`P_0` and :math:`P_1` are the prices with coupons of 0 and 100%, both
    built with :meth:`FixedRateBond.us_treasury` (so stubs, payment-date adjustment and
    the ACT/ACT accrual are those of a real note). The par yield solves :math:`P(c)=100`.

    Raises
    ------
    ValueError
        If ``maturity`` is not after the curve's reference date.

    References
    ----------
    .. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 2 (par
       rates from discount factors).
    """
    reference = curve.reference_date
    if maturity <= reference:
        msg = f"maturity {maturity} must be after the curve's reference date {reference}"
        raise ValueError(msg)
    zero = FixedRateBond.us_treasury(issue_date=reference, maturity_date=maturity, coupon_rate=0.0)
    unit = FixedRateBond.us_treasury(issue_date=reference, maturity_date=maturity, coupon_rate=1.0)
    p0 = dirty_price_from_curve(zero, curve, reference)
    p1 = dirty_price_from_curve(unit, curve, reference)
    return (100.0 - p0) / (p1 - p0)


def treasury_quote(curve: DiscountCurve, tenor: Tenor) -> float:
    r"""Return the yield the Treasury would publish at ``tenor`` if ``curve`` were its curve.

    The inverse of how :func:`treasury_curve` reads each quote (see the module notes):

    * a bill (six months or less) gives its simple ACT/365 rate,
      :math:`r = (1/P(T) - 1)/\tau`, with :math:`\tau` the ACT/365 year fraction from the
      curve date to the bill's maturity;
    * a longer tenor gives the par yield of a note issued on the curve date,
      :func:`treasury_par_yield`.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Uniform Offering Circular*, 31 CFR Part 356,
       Appendix B, Section I.B (bill yields of a half-year or less: simple interest on an
       actual/365 basis).
    .. [2] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 2 (par
       rates from discount factors).
    """
    maturity = tenor.maturity_from(curve.reference_date)
    if not tenor.is_bill:
        return treasury_par_yield(curve, maturity)
    tau = Act365Fixed().year_fraction(curve.reference_date, maturity, None)
    return (1.0 / curve.df(maturity) - 1.0) / tau


__all__ = [
    "TENORS",
    "Tenor",
    "TreasuryCurve",
    "TreasuryDay",
    "parse_treasury_csv",
    "treasury_curve",
    "treasury_par_yield",
    "treasury_quote",
]
