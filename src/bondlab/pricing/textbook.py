"""The coursework models: textbook bonds priced, risked, shocked and bootstrapped.

Each function here is a thin composition of the library's own pricing, risk and curve
functions applied to :func:`~bondlab.instruments.textbook.textbook_bond`. None of them
carries a pricing formula of its own; the formulas live in
:mod:`bondlab.pricing.yield_pricing`, :mod:`bondlab.risk.analytic` and
:mod:`bondlab.curves.bootstrap`.

Prices are in units of the bond's ``face``, as the library's pricing functions return them.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5 (pricing),
   Ch. 9 (duration and convexity), Ch. 39 (term structure and bootstrapping).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bondlab.conventions.quoting import Compounding, YieldConvention
from bondlab.curves.bootstrap import BondQuote, BootstrapInstrument, bootstrap
from bondlab.curves.interpolation import LinearOnLogDiscount
from bondlab.instruments.textbook import TEXTBOOK_ISSUE_DATE, textbook_bond, textbook_bond_periods
from bondlab.pricing.yield_pricing import clean_price_from_yield
from bondlab.risk.analytic import AnalyticRisk, analytic_risk
from bondlab.time.daycount import Thirty360
from bondlab.time.frequency import Frequency


def textbook_convention(frequency: Frequency) -> YieldConvention:
    """Return the street yield convention for a textbook bond paying ``frequency`` coupons.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    """
    return YieldConvention.street(frequency)


def textbook_price(
    *, face: float, coupon_rate: float, years: int, frequency: Frequency, ytm: float
) -> float:
    r"""Return the price of a textbook bond at yield ``ytm``, per ``face``.

    .. math:: P = \sum_{k=1}^{nf} \frac{F c / f}{(1 + y/f)^k} + \frac{F}{(1 + y/f)^{nf}}

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5, eq. 5-1.
    """
    bond = textbook_bond(
        face=face,
        coupon_rate=coupon_rate,
        years=years,
        frequency=frequency,
        issue_date=TEXTBOOK_ISSUE_DATE,
    )
    return clean_price_from_yield(bond, TEXTBOOK_ISSUE_DATE, ytm, textbook_convention(frequency))


def textbook_risk(
    *, face: float, coupon_rate: float, years: int, frequency: Frequency, ytm: float
) -> AnalyticRisk:
    """Return Macaulay and modified duration, convexity and DV01 of a textbook bond.

    Durations and convexity do not depend on ``face``; ``dirty_price`` and ``dv01`` are
    per 100 face, as :func:`bondlab.risk.analytic.analytic_risk` reports them.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 9.
    """
    bond = textbook_bond(
        face=face,
        coupon_rate=coupon_rate,
        years=years,
        frequency=frequency,
        issue_date=TEXTBOOK_ISSUE_DATE,
    )
    return analytic_risk(bond, TEXTBOOK_ISSUE_DATE, ytm, textbook_convention(frequency))


def price_path(
    *,
    face: float,
    coupon_rate: float,
    years: int,
    frequency: Frequency,
    ytm_by_year: Sequence[float],
) -> tuple[float, ...]:
    """Return the price at the start of each year of a bond's life, per ``face``.

    Element ``k`` is the price of the bond with ``years - k`` years left, at the yield
    in force at that time, ``ytm_by_year[k]``. With one yield throughout this is the
    pull to par; with a yield that changes it is the sudden-yield-change path.

    Raises
    ------
    ValueError
        If ``ytm_by_year`` does not hold exactly ``years`` yields.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5 (price
       behaviour over time).
    """
    if years < 1:
        msg = f"years must be at least 1; received {years}"
        raise ValueError(msg)
    if len(ytm_by_year) != years:
        msg = (
            f"ytm_by_year must hold one yield per year of life ({years}); "
            f"received {len(ytm_by_year)}"
        )
        raise ValueError(msg)
    return tuple(
        textbook_price(
            face=face, coupon_rate=coupon_rate, years=years - k, frequency=frequency, ytm=ytm
        )
        for k, ytm in enumerate(ytm_by_year)
    )


@dataclass(frozen=True, slots=True)
class TangentEstimate:
    """Price change predicted by duration, and by duration plus convexity, against the truth.

    Prices are per ``face``. The errors are each estimate divided by the true new price,
    minus one.
    """

    price: float
    modified_duration: float
    convexity: float
    duration_estimate: float
    duration_convexity_estimate: float
    true_price: float
    error_duration: float
    error_duration_convexity: float


def tangent_estimates(
    *, face: float, coupon_rate: float, years: int, frequency: Frequency, ytm: float, shift: float
) -> TangentEstimate:
    r"""Compare the duration and convexity approximations with full repricing.

    .. math::
        P_D = P\,(1 - D\,\Delta y), \qquad
        P_{D+C} = P\,(1 - D\,\Delta y + \tfrac12 C\,\Delta y^2)

    ``shift`` is the yield change :math:`\Delta y` as a decimal (``-0.04`` is 400bp down).

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 9 (the
       tangent-line interpretation of duration and the convexity adjustment).
    """
    price = textbook_price(
        face=face, coupon_rate=coupon_rate, years=years, frequency=frequency, ytm=ytm
    )
    risk = textbook_risk(
        face=face, coupon_rate=coupon_rate, years=years, frequency=frequency, ytm=ytm
    )
    true_price = textbook_price(
        face=face, coupon_rate=coupon_rate, years=years, frequency=frequency, ytm=ytm + shift
    )
    duration_only = price * (1.0 - risk.modified_duration * shift)
    with_convexity = duration_only + price * 0.5 * risk.convexity * shift * shift
    return TangentEstimate(
        price=price,
        modified_duration=risk.modified_duration,
        convexity=risk.convexity,
        duration_estimate=duration_only,
        duration_convexity_estimate=with_convexity,
        true_price=true_price,
        error_duration=duration_only / true_price - 1.0,
        error_duration_convexity=with_convexity / true_price - 1.0,
    )


def bootstrap_textbook(
    par_yields: Sequence[float], frequency: Frequency, *, bill_periods: int
) -> tuple[float, ...]:
    """Return spot rates, compounded at ``frequency``, from par yields one period apart.

    ``par_yields[k]`` is the yield of a textbook instrument with ``k + 1`` periods to
    run. The first ``bill_periods`` of them are zero-coupon bills, whose yields already
    are spot rates (in the US market, maturities of a year or less are bills); the rest
    are par coupon bonds. Each later spot rate is the one that makes that par bond
    price at 100 given the spot
    rates already found: the curve is built by the library's own bootstrap, so the
    result is the same no-arbitrage curve a desk would build from these quotes.

    Raises
    ------
    ValueError
        If ``par_yields`` is empty or ``bill_periods`` is negative or longer than it.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 39
       (bootstrapping the spot curve from par yields).
    """
    if not par_yields:
        msg = "par_yields must hold at least one yield"
        raise ValueError(msg)
    if not 0 <= bill_periods <= len(par_yields):
        msg = f"bill_periods must be between 0 and {len(par_yields)}; received {bill_periods}"
        raise ValueError(msg)
    instruments: list[BootstrapInstrument] = []
    maturities = []
    for k, par in enumerate(par_yields):
        is_bill = k < bill_periods
        bond = textbook_bond_periods(
            face=100.0,
            coupon_rate=0.0 if is_bill else par,
            periods=k + 1,
            frequency=frequency,
            issue_date=TEXTBOOK_ISSUE_DATE,
        )
        # A bill's price is its face discounted at its own yield, compounded per period.
        price = 100.0 / (1.0 + par / int(frequency)) ** (k + 1) if is_bill else 100.0
        instruments.append(
            BondQuote(bond=bond, clean_price=price, settlement_date=TEXTBOOK_ISSUE_DATE)
        )
        maturities.append(bond.schedule.periods[-1].payment_date)
    curve = bootstrap(
        reference_date=TEXTBOOK_ISSUE_DATE,
        day_count=Thirty360(),
        scheme=LinearOnLogDiscount(),
        instruments=instruments,
    )
    return tuple(
        curve.zero_rate(d, compounding=Compounding.COMPOUNDED, frequency=frequency)
        for d in maturities
    )
