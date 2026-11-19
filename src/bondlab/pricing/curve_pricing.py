"""Present value off a discount curve.

The curve-based counterpart to :mod:`bondlab.pricing.yield_pricing`. Where a yield
collapses the whole term structure into one number, a curve discounts each cashflow at
its own rate — which is why a bond's curve price and its yield price differ whenever
the curve is not flat, and why that difference is the Z-spread.

References
----------
.. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 2.
.. [2] Andersen, L. and Piterbarg, V., *Interest Rate Modeling*, Vol. 1, Ch. 6.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from bondlab.cashflows import CashflowLeg
from bondlab.conventions.quoting import Compounding
from bondlab.curves.discount_curve import DiscountCurve, discount_from_rate
from bondlab.instruments.base import Bond, entitled_cashflows
from bondlab.time.frequency import Frequency

__all__ = [
    "clean_price_from_curve",
    "dirty_price_from_curve",
    "leg_present_value",
    "leg_present_value_with_spread",
    "remaining_leg",
]


def remaining_leg(bond: Bond, settlement: date) -> CashflowLeg:
    """Return the cashflows a buyer settling on ``settlement`` actually receives.

    A thin alias for :func:`~bondlab.instruments.base.entitled_cashflows`, kept because
    "remaining leg" is what the pricing code calls it.
    """
    return entitled_cashflows(bond, settlement)


def leg_present_value(leg: CashflowLeg, curve: DiscountCurve, settlement: date) -> float:
    r"""Return the present value of ``leg`` as of ``settlement``, discounted on ``curve``.

    .. math::
        \mathrm{PV} = \frac{\sum_k A_k P(0, t_k)}{P(0, t_{\text{settle}})}

    The division by the discount factor to settlement forwards the value from the curve
    reference date to the settlement date, which is what makes the result comparable to
    a traded invoice price rather than to a spot value.

    References
    ----------
    .. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 2.
    """
    amounts = np.asarray(leg.amounts, dtype=np.float64)
    factors = curve.discount_factors(leg.payment_dates)
    settlement_factor = curve.df(settlement)
    if settlement_factor <= 0.0:  # pragma: no cover - defensive
        msg = f"curve discount factor to settlement {settlement} is {settlement_factor}"
        raise ValueError(msg)
    return float(np.dot(amounts, factors)) / settlement_factor


def leg_present_value_with_spread(
    leg: CashflowLeg,
    curve: DiscountCurve,
    settlement: date,
    spread: float,
    *,
    compounding: Compounding,
    frequency: Frequency,
) -> float:
    """Return the present value with ``spread`` added to every zero rate.

    The spread is added to the curve's **zero rate** expressed in ``(compounding,
    frequency)``, then re-discounted — not multiplied onto the discount factor. Those
    two definitions agree only for continuous compounding, and the zero-rate definition
    is the market's: a 50bp Z-spread on a semiannual USD curve means 50bp on the
    semiannually compounded zero.

    Parameters
    ----------
    leg
        The cashflows to value.
    curve
        The base discount curve.
    settlement
        Value date.
    spread
        Spread on the zero rate, as a decimal (``0.005`` for 50bp).
    compounding, frequency
        The convention the spread is quoted in. Required (Invariant 3).

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 6
       ("Zero-volatility spread").
    """
    settlement_factor = _spread_discount(curve, settlement, spread, compounding, frequency)
    total = 0.0
    for flow in leg.flows:
        factor = _spread_discount(curve, flow.payment_date, spread, compounding, frequency)
        total += flow.amount * factor
    return total / settlement_factor


def _spread_discount(
    curve: DiscountCurve,
    d: date,
    spread: float,
    compounding: Compounding,
    frequency: Frequency,
) -> float:
    t = curve.time_to(d)
    if t <= 0.0:
        return 1.0
    zero = curve.zero_rate(d, compounding=compounding, frequency=frequency)
    return discount_from_rate(zero + spread, t, compounding, frequency)


def dirty_price_from_curve(bond: Bond, curve: DiscountCurve, settlement: date) -> float:
    """Return the dirty price per 100 face implied by discounting on ``curve``."""
    return leg_present_value(remaining_leg(bond, settlement), curve, settlement)


def clean_price_from_curve(bond: Bond, curve: DiscountCurve, settlement: date) -> float:
    """Return the clean price per 100 face implied by discounting on ``curve``."""
    return dirty_price_from_curve(bond, curve, settlement) - bond.accrued_interest(settlement)
