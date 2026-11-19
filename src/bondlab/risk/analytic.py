"""Closed-form yield-based risk measures.

These are free functions taking ``(instrument, market)`` rather than methods on the
instrument: an instrument describes its cashflows, and risk is a property of the
cashflows *and* the quoting convention they are viewed through, which is not the
instrument's to own.

Every quantity here is derived from the exact analytic derivatives in
:func:`~bondlab.pricing.yield_pricing.price_derivatives`, not from a finite difference.
The property test suite checks them against a central difference of the price function.

Sign conventions, stated once:

* Duration and convexity are **positive** for an ordinary bond.
* DV01 is **positive** and expressed as the price fall per one basis point rise in
  yield, per 100 face.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4
   ("Bond price volatility").
.. [2] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from bondlab.conventions.quoting import YieldConvention
from bondlab.instruments.base import Bond
from bondlab.pricing.yield_pricing import (
    discount_factors,
    discount_terms,
    price_derivatives,
)

__all__ = [
    "AnalyticRisk",
    "analytic_risk",
    "convexity",
    "dv01",
    "macaulay_duration",
    "modified_duration",
    "pv01",
    "yield_value_of_a_price_change",
]

_BASIS_POINT = 1e-4


@dataclass(frozen=True, slots=True)
class AnalyticRisk:
    """The full set of yield-based risk measures for one bond at one yield.

    Computing them together costs one pass over the cashflows instead of five.

    Attributes
    ----------
    dirty_price
        Price including accrued interest, per 100 face.
    macaulay_duration
        Cashflow-weighted average time to receipt, in years.
    modified_duration
        Percentage price sensitivity per unit yield, in years.
    dv01
        Price change per basis point, per 100 face. Positive.
    convexity
        Second-order price sensitivity, in years squared.
    """

    dirty_price: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float


def analytic_risk(
    bond: Bond, settlement: date, ytm: float, convention: YieldConvention
) -> AnalyticRisk:
    r"""Return every closed-form risk measure for ``bond`` at yield ``ytm``.

    .. math::
        D_{\text{mac}} = \frac{1}{P}\sum_k t_k \, \mathrm{PV}_k,
        \qquad
        D_{\text{mod}} = -\frac{1}{P}\frac{\partial P}{\partial y},
        \qquad
        C = \frac{1}{P}\frac{\partial^2 P}{\partial y^2}

    Modified duration is defined directly from the price derivative rather than as
    :math:`D_{\text{mac}}/(1+y/f)`. The two agree exactly for the compounded
    convention, and the derivative definition remains correct for the continuous and
    simple conventions, where the division would not.

    Parameters
    ----------
    bond
        The instrument.
    settlement
        Settlement date.
    ytm
        Yield to maturity, as a decimal, in ``convention``.
    convention
        How ``ytm`` is to be read. Required — a yield without its convention is not a
        number (Invariant 3).

    Returns
    -------
    AnalyticRisk
        All measures, computed from one cashflow pass.

    Raises
    ------
    ValueError
        If the resulting dirty price is not positive, which makes every ratio
        meaningless.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4.
    """
    derivatives = price_derivatives(bond, settlement, ytm, convention)
    price = derivatives.dirty_price
    if price <= 0.0:
        msg = (
            f"dirty price at yield {ytm} is {price}, which is not positive; duration "
            f"and convexity are undefined"
        )
        raise ValueError(msg)

    terms = discount_terms(bond, settlement)
    present_values = terms.amounts * discount_factors(terms, ytm, convention)
    macaulay = float(np.dot(terms.years, present_values)) / price

    return AnalyticRisk(
        dirty_price=price,
        macaulay_duration=macaulay,
        modified_duration=-derivatives.first / price,
        dv01=-derivatives.first * _BASIS_POINT,
        convexity=derivatives.second / price,
    )


def macaulay_duration(
    bond: Bond, settlement: date, ytm: float, convention: YieldConvention
) -> float:
    r"""Return Macaulay duration in years: the PV-weighted average time to receipt.

    .. math::
        D_{\text{mac}} = \frac{\sum_k t_k A_k v(t_k)}{\sum_k A_k v(t_k)}

    References
    ----------
    .. [1] Macaulay, F. R. (1938), via Fabozzi, *Handbook of Fixed Income Securities*,
       8th ed., Ch. 4.
    """
    return analytic_risk(bond, settlement, ytm, convention).macaulay_duration


def modified_duration(
    bond: Bond, settlement: date, ytm: float, convention: YieldConvention
) -> float:
    r"""Return modified duration in years.

    .. math::
        D_{\text{mod}} = -\frac{1}{P}\frac{\partial P}{\partial y}
                        = \frac{D_{\text{mac}}}{1 + y/f}

    the second equality holding for the compounded convention.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4.
    """
    return analytic_risk(bond, settlement, ytm, convention).modified_duration


def dv01(bond: Bond, settlement: date, ytm: float, convention: YieldConvention) -> float:
    r"""Return the dollar value of one basis point, per 100 face, as a positive number.

    .. math::
        \mathrm{DV01} = -\frac{\partial P}{\partial y} \times 10^{-4}

    This is the first-order price fall for a one basis point rise in yield. It is the
    exact derivative scaled to a basis point, not a re-priced bump; for the bumped
    version see :func:`~bondlab.risk.bump.effective_dv01`.

    References
    ----------
    .. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 4.
    """
    return analytic_risk(bond, settlement, ytm, convention).dv01


def pv01(bond: Bond, settlement: date, ytm: float, convention: YieldConvention) -> float:
    r"""Return PV01, the present value of one basis point of annuity, per 100 face.

    Distinct from DV01: PV01 values a one basis point change in the **coupon**, whereas
    DV01 values a one basis point change in the **yield**. They coincide only for a par
    bond, and conflating them misstates the hedge on a discount or premium bond.

    .. math::
        \mathrm{PV01} = 10^{-4} \sum_k \tau_k N_k \, v(t_k)

    References
    ----------
    .. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 4.
    """
    terms = discount_terms(bond, settlement)
    factors = discount_factors(terms, ytm, convention)
    index_of: dict[date, int] = {}
    for position, payment_date in enumerate(terms.payment_dates):
        index_of.setdefault(payment_date, position)

    schedule = bond.schedule
    annuity = 0.0
    for flow in bond.cashflows().flows:
        if flow.accrual_start is None or flow.accrual_end is None:
            continue
        found = index_of.get(flow.payment_date)
        if found is None:
            continue
        position = found
        period = schedule.period_containing(flow.accrual_start)
        if period is None:  # pragma: no cover - defensive
            continue
        tau = bond.day_count.year_fraction(
            flow.accrual_start,
            flow.accrual_end,
            period.coupon_period(schedule.frequency),
        )
        annuity += tau * flow.notional * float(factors[position])
    return annuity * _BASIS_POINT


def convexity(bond: Bond, settlement: date, ytm: float, convention: YieldConvention) -> float:
    r"""Return convexity in years squared.

    .. math::
        C = \frac{1}{P}\frac{\partial^2 P}{\partial y^2}

    The second-order term in the price/yield Taylor expansion:

    .. math::
        \frac{\Delta P}{P} \approx -D_{\text{mod}}\Delta y
            + \tfrac{1}{2} C (\Delta y)^2

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4.
    """
    return analytic_risk(bond, settlement, ytm, convention).convexity


def yield_value_of_a_price_change(
    bond: Bond,
    settlement: date,
    ytm: float,
    convention: YieldConvention,
    price_change: float,
) -> float:
    r"""Return the yield change corresponding to a given price change, to first order.

    .. math::
        \Delta y \approx \frac{\Delta P}{\partial P / \partial y}

    Used to convert a bid-offer spread quoted in price into one quoted in yield.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4
       ("Yield value of a price change").
    """
    derivatives = price_derivatives(bond, settlement, ytm, convention)
    if derivatives.first == 0.0:
        msg = (
            f"price is insensitive to yield at y={ytm} (dP/dy = 0); the yield value of "
            f"a price change is undefined"
        )
        raise ValueError(msg)
    return price_change / derivatives.first
