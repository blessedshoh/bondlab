r"""Convertible bonds on a Cox-Ross-Rubinstein stock tree.

A convertible bond lets its holder swap the bond for ``conversion_ratio`` shares. With
annual steps the stock moves up by :math:`u = e^{\sigma}` or down by :math:`d = 1/u`,
with risk-neutral probability

.. math:: p = \frac{e^{(r - q)} - d}{u - d}

and the bond is valued backwards from maturity. At each node the holder compares

* holding: the discounted average of next year's values, plus the coupon paid now, and
* converting: ``conversion_ratio`` times the stock price, plus the coupon if the terms
  pay it on conversion,

and takes the larger. At maturity holding is worth the face plus the last coupon.
Today's node carries no coupon (it was not paid today).

This is the coursework's teaching model: no credit risk (the bond part is discounted
at the risk-free rate), no issuer call, no put. Desk models split the value into an
equity part discounted at the risk-free rate and a debt part discounted at a
credit-adjusted rate (Tsiveriotis and Fernandes, 1998).

References
----------
.. [1] Hull, J. C., *Options, Futures and Other Derivatives*, 11th ed., Ch. 27
   (convertible bonds valued on a binomial tree).
.. [2] Cox, J. C., Ross, S. A. and Rubinstein, M., "Option Pricing: A Simplified
   Approach", *Journal of Financial Economics* 7(3), 1979, pp. 229-263.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ConvertibleTerms:
    """The bond's contract: face, annual coupon, shares per bond, life, and the coupon rule."""

    face: float
    coupon_rate: float
    conversion_ratio: float
    years: int
    coupon_on_conversion: bool

    def __post_init__(self) -> None:
        """Reject a non-positive face or ratio, or a life shorter than one year."""
        if self.face <= 0.0:
            msg = f"face must be positive; received {self.face}"
            raise ValueError(msg)
        if self.conversion_ratio <= 0.0:
            msg = f"conversion_ratio must be positive; received {self.conversion_ratio}"
            raise ValueError(msg)
        if self.years < 1:
            msg = f"years must be at least 1; received {self.years}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ConvertibleMarket:
    """The stock and rates the bond is valued against (annual decimals)."""

    stock_price: float
    volatility: float
    rate: float
    dividend_yield: float

    def __post_init__(self) -> None:
        """Reject a non-positive stock price or a negative volatility."""
        if self.stock_price <= 0.0:
            msg = f"stock_price must be positive; received {self.stock_price}"
            raise ValueError(msg)
        if self.volatility < 0.0:
            msg = f"volatility cannot be negative; received {self.volatility}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ConvertibleNode:
    """One node: the stock price, both choices, the value, and whether the holder converts."""

    stock: float
    hold: float
    convert: float
    value: float
    converts: bool


@dataclass(frozen=True, slots=True)
class ConvertibleValuation:
    """The bond's value today, the tree's up probability, and every node, today first."""

    value: float
    up_probability: float
    nodes: tuple[tuple[ConvertibleNode, ...], ...]


def value_convertible(terms: ConvertibleTerms, market: ConvertibleMarket) -> ConvertibleValuation:
    r"""Value a convertible bond on an annual CRR stock tree.

    .. math::
        V_{i,j} = \max\Big(
            e^{-r}\big[p V_{i+1,j+1} + (1-p) V_{i+1,j}\big] + C,\;
            n S_{i,j} + C\,\mathbb{1}_{\text{coupon on conversion}}\Big)

    with :math:`C = 0` at today's node and :math:`V = \max(F + C, n S + C\,\mathbb 1)` at
    maturity.

    Raises
    ------
    ValueError
        If the risk-neutral probability falls outside (0, 1), which happens when the
        volatility is too small for the carry :math:`r - q` (the tree would allow
        arbitrage).

    References
    ----------
    .. [1] Hull, J. C., *Options, Futures and Other Derivatives*, 11th ed., Ch. 27.
    """
    up = math.exp(market.volatility)
    down = 1.0 / up
    probability = (
        (math.exp(market.rate - market.dividend_yield) - down) / (up - down)
        if up != down
        else math.nan
    )
    if not 0.0 < probability < 1.0:
        msg = (
            f"the risk-neutral probability {probability} is outside (0, 1): volatility "
            f"{market.volatility} is too small for a carry of {market.rate - market.dividend_yield}"
        )
        raise ValueError(msg)
    coupon = terms.face * terms.coupon_rate
    coupon_if_converted = coupon if terms.coupon_on_conversion else 0.0
    discount = math.exp(-market.rate)

    levels: list[tuple[ConvertibleNode, ...]] = []
    later: list[float] = []
    for level in range(terms.years, -1, -1):
        nodes = []
        paid = 0.0 if level == 0 else coupon
        paid_if_converted = 0.0 if level == 0 else coupon_if_converted
        for j in range(level + 1):
            stock = market.stock_price * up**j * down ** (level - j)
            if level == terms.years:
                hold = terms.face + coupon
            else:
                hold = (
                    discount * (probability * later[j + 1] + (1.0 - probability) * later[j]) + paid
                )
            convert = terms.conversion_ratio * stock + paid_if_converted
            value = max(hold, convert)
            nodes.append(
                ConvertibleNode(
                    stock=stock, hold=hold, convert=convert, value=value, converts=convert > hold
                )
            )
        levels.append(tuple(nodes))
        later = [node.value for node in nodes]
    ordered = tuple(reversed(levels))
    return ConvertibleValuation(
        value=ordered[0][0].value, up_probability=probability, nodes=ordered
    )


__all__ = [
    "ConvertibleMarket",
    "ConvertibleNode",
    "ConvertibleTerms",
    "ConvertibleValuation",
    "value_convertible",
]
