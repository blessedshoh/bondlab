"""Exercise 1: bond maths.

Fill in each function below, then check your work against bondlab:

    pytest exercises/test_bond_maths.py

Rules of the game
-----------------
- Work from walkthroughs/01_bond_maths.ipynb, not from bondlab's source
  (src/bondlab/pricing/textbook.py and risk/analytic.py). Look there only after
  your version passes.
- These are textbook bonds, as in the coursework: priced on a coupon date, so there
  is no accrued interest and payment k falls exactly k/m years from today.
- Rates are decimals (0.05 is 5%). `frequency` is payments a year: 1, 2, 4 or 12.

Symbols
-------
F    face             c    annual coupon rate      y    yield to maturity
m    payments a year  N    number of payments = years x m
C    coupon per payment = F c / m                  t_k = k / m years
"""

from __future__ import annotations


def price(face: float, coupon_rate: float, years: int, frequency: int, ytm: float) -> float:
    """Return the price: every payment discounted at the yield.

    P = sum_{k=1..N} C / (1 + y/m)^k  +  F / (1 + y/m)^N
    """
    raise NotImplementedError("your turn")


def macaulay_duration(
    face: float, coupon_rate: float, years: int, frequency: int, ytm: float
) -> float:
    """Return Macaulay duration in years: the present-value-weighted average time.

    D = (1/P) sum_k t_k PV_k        with PV_k the present value of payment k
    """
    raise NotImplementedError("your turn")


def modified_duration(
    face: float, coupon_rate: float, years: int, frequency: int, ytm: float
) -> float:
    """Return modified duration: the price's percentage sensitivity to the yield.

    D* = -(1/P) dP/dy = D / (1 + y/m)
    """
    raise NotImplementedError("your turn")


def convexity(face: float, coupon_rate: float, years: int, frequency: int, ytm: float) -> float:
    """Return convexity, the second derivative of the price over the price.

    C = (1/P) d^2P/dy^2 = (1/P) sum_k PV_k t_k (t_k + 1/m) / (1 + y/m)^2
    """
    raise NotImplementedError("your turn")


def tangent_estimates(
    face: float, coupon_rate: float, years: int, frequency: int, ytm: float, shift: float
) -> tuple[float, float, float]:
    """Return (duration estimate, duration + convexity estimate, true price) after a shift.

    duration:        P (1 - D* dy)
    with convexity:  P (1 - D* dy + C dy^2 / 2)
    true price:      the price at y + dy

    `shift` is dy as a decimal: -0.04 is a fall of 400 bp.
    """
    raise NotImplementedError("your turn")
