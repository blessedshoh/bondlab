r"""The Kalotay-Williams-Fabozzi binomial interest-rate tree.

The tree of an introductory course in bonds with embedded options. Each level is one
year. At level :math:`i` there are :math:`i + 1` one-year rates, lognormally spaced:

.. math:: r_{i,j} = r_{i,0}\, e^{2\sigma j}, \qquad j = 0, \dots, i

so neighbouring rates differ by :math:`e^{2\sigma}`, the up and down moves being
equally likely. Only the lowest rate of each level is free; it is chosen so the tree
prices today's par bonds at par (:func:`calibrate_rate_tree`), or taken as given
(:class:`RateTree` built directly).

A bond is valued backwards from maturity. At each node the value is the average of the
two values one year later, each with the coupon paid then, discounted at the node's
rate. A call lets the issuer redeem at ``call_price``, so a callable bond's value at a
node is the lower of that and the value of holding on; a put lets the holder sell back
at ``put_price``, so a putable bond's value is the higher. Exercise is allowed at every
node from ``first_exercise_year`` to the year before maturity (never today); a later
first year is call (or put) protection, as on the coursework's NVIDIA bond.

This is a teaching model: one volatility for every rate, annual steps, the strike
compared with the value excluding the coupon just paid. For a desk-grade callable see
:mod:`bondlab.models.oas` (Hull-White, fitted to a discount curve).

References
----------
.. [1] Kalotay, A. J., Williams, G. O. and Fabozzi, F. J., "A Model for Valuing Bonds
   and Embedded Options", *Financial Analysts Journal* 49(3), 1993, pp. 35-46.
.. [2] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 37 (valuation
   of bonds with embedded options: the binomial model).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from scipy.optimize import brentq


@dataclass(frozen=True, slots=True)
class RateTree:
    """One-year rates on an annual binomial lattice.

    Attributes
    ----------
    volatility
        Annual volatility of the one-year rate, as a decimal.
    lowest_rates
        The lowest one-year rate at each level, level 0 (today) first.
    """

    volatility: float
    lowest_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        """Reject a negative volatility, an empty tree, or any node rate at or below -100%."""
        if not self.volatility >= 0.0:
            msg = f"volatility cannot be negative; received {self.volatility}"
            raise ValueError(msg)
        if not self.lowest_rates:
            msg = "a rate tree needs at least one level"
            raise ValueError(msg)
        step = math.exp(2.0 * self.volatility)
        for level, rate in enumerate(self.lowest_rates):
            # A negative lowest rate is scaled *down* the level by e^(2 sigma j), so the top
            # node is the most negative one; every node must stay above -100%.
            top = rate * step**level if rate < 0.0 else rate
            if not top > -1.0:
                msg = (
                    f"every rate at level {level} must exceed -100%; its lowest rate {rate} "
                    f"gives {top} at the top node"
                )
                raise ValueError(msg)

    @property
    def levels(self) -> int:
        """Number of levels, today's included."""
        return len(self.lowest_rates)

    def level_rates(self, level: int) -> tuple[float, ...]:
        """Return the ``level + 1`` rates at ``level``, lowest first."""
        if not 0 <= level < self.levels:
            msg = f"level must be between 0 and {self.levels - 1}; received {level}"
            raise ValueError(msg)
        step = math.exp(2.0 * self.volatility)
        return tuple(self.lowest_rates[level] * step**j for j in range(level + 1))


@dataclass(frozen=True, slots=True)
class TreeNode:
    """One node of a valuation: its rate, the bond's value there, and whether it was exercised."""

    rate: float
    value: float
    exercised: bool


@dataclass(frozen=True, slots=True)
class TreeValuation:
    """A bond valued on a rate tree.

    ``value`` includes any option; ``straight_value`` is the same bond without it;
    ``option_value`` is what the option is worth to its owner (issuer for a call,
    holder for a put), so it is never negative. ``nodes[i]`` lists level ``i``'s nodes,
    lowest rate first, with the bond's value at each.
    """

    value: float
    straight_value: float
    option_value: float
    nodes: tuple[tuple[TreeNode, ...], ...]


def _backward(
    tree: RateTree,
    *,
    face: float,
    coupon_rate: float,
    years: int,
    call_price: float | None,
    put_price: float | None,
    first_exercise_year: int,
) -> tuple[float, tuple[tuple[TreeNode, ...], ...]]:
    coupon = face * coupon_rate
    later = [face] * (years + 1)  # values at maturity, one per node
    levels: list[tuple[TreeNode, ...]] = []
    for level in range(years - 1, -1, -1):
        rates = tree.level_rates(level)
        nodes = []
        values = []
        for j, rate in enumerate(rates):
            hold = 0.5 * ((later[j] + coupon) + (later[j + 1] + coupon)) / (1.0 + rate)
            value, exercised = hold, False
            can_exercise = level >= first_exercise_year
            if can_exercise and call_price is not None and hold > call_price:
                value, exercised = call_price, True
            if can_exercise and put_price is not None and hold < put_price:
                value, exercised = put_price, True
            values.append(value)
            nodes.append(TreeNode(rate=rate, value=value, exercised=exercised))
        levels.append(tuple(nodes))
        later = values
    return later[0], tuple(reversed(levels))


def value_on_tree(
    tree: RateTree,
    *,
    face: float,
    coupon_rate: float,
    years: int,
    call_price: float | None,
    put_price: float | None,
    first_exercise_year: int,
) -> TreeValuation:
    r"""Value an annual-pay bond, optionally callable or putable, on ``tree``.

    .. math::
        V_{i,j} = \frac{\tfrac12\left(V_{i+1,j+1} + C\right) + \tfrac12\left(V_{i+1,j} + C\right)}
                       {1 + r_{i,j}},
        \qquad
        V^{\text{call}}_{i,j} = \min\!\left(V_{i,j}, K\right),\;
        V^{\text{put}}_{i,j} = \max\!\left(V_{i,j}, K\right) \text{ for } 1 \le i < n

    ``call_price`` and ``put_price`` are strikes in the same units as ``face``; pass
    ``None`` for no option. At most one may be given. ``first_exercise_year`` is the
    first year (1 or later) at which the option may be exercised.

    Raises
    ------
    ValueError
        If ``face`` is not positive, ``years`` is below 1 or exceeds the tree's levels,
        both a call and a put are given, or ``first_exercise_year`` is below 1.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 37.
    .. [2] Kalotay, Williams and Fabozzi (1993), *Financial Analysts Journal* 49(3).
    """
    if face <= 0.0:
        msg = f"face must be positive; received {face}"
        raise ValueError(msg)
    if not 1 <= years <= tree.levels:
        msg = f"years must be between 1 and the tree's {tree.levels} levels; received {years}"
        raise ValueError(msg)
    if call_price is not None and put_price is not None:
        msg = (
            "give a call price or a put price, not both; "
            f"received call {call_price} and put {put_price}"
        )
        raise ValueError(msg)
    if first_exercise_year < 1:
        msg = (
            "first_exercise_year must be 1 or later (an option is never exercised today); "
            f"received {first_exercise_year}"
        )
        raise ValueError(msg)
    value, nodes = _backward(
        tree,
        face=face,
        coupon_rate=coupon_rate,
        years=years,
        call_price=call_price,
        put_price=put_price,
        first_exercise_year=first_exercise_year,
    )
    straight, _ = _backward(
        tree,
        face=face,
        coupon_rate=coupon_rate,
        years=years,
        call_price=None,
        put_price=None,
        first_exercise_year=first_exercise_year,
    )
    option = straight - value if call_price is not None else value - straight
    return TreeValuation(value=value, straight_value=straight, option_value=option, nodes=nodes)


_LOWEST_SEARCH = 1e-10  # the smallest lowest rate a level may be fitted with


def calibrate_rate_tree(par_yields: Sequence[float], *, volatility: float) -> RateTree:
    """Fit a tree so it prices annual-pay par bonds at 100, one maturity per level.

    ``par_yields[k]`` is the par yield of the ``k + 1``-year bond. Level 0's rate is the
    one-year par yield itself; each later level's lowest rate is solved with Brent's
    method so that the next par bond prices at par on the levels already fitted.

    Raises
    ------
    ValueError
        If ``par_yields`` is empty or holds a yield that is not positive, or a level cannot
        be fitted with a lowest rate in (0, 100%].

    Notes
    -----
    The search is over positive lowest rates only. There a level's par bond value falls
    strictly as its lowest rate rises, so the root is unique. With negative rates the
    lognormal spacing sends upper nodes below -100%, where the value function has poles
    and spurious roots that still reprice the par bond.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 37
       (constructing the binomial interest rate tree).
    """
    if not par_yields:
        msg = "par_yields must hold at least one yield"
        raise ValueError(msg)
    for k, value in enumerate(par_yields):
        if not value > 0.0:
            msg = f"par yields must be positive to fit this tree; the {k + 1}-year is {value}"
            raise ValueError(msg)
    lowest = [float(par_yields[0])]
    for k in range(1, len(par_yields)):
        coupon = float(par_yields[k])

        def mispricing(rate: float, coupon: float = coupon, k: int = k) -> float:
            trial = RateTree(volatility=volatility, lowest_rates=(*lowest, rate))
            value, _ = _backward(
                trial,
                face=100.0,
                coupon_rate=coupon,
                years=k + 1,
                call_price=None,
                put_price=None,
                first_exercise_year=1,
            )
            return value - 100.0

        try:
            root = brentq(mispricing, _LOWEST_SEARCH, 1.0, xtol=1e-15, rtol=1e-14)
        except ValueError as error:
            msg = f"cannot fit level {k} to the {k + 1}-year par yield {coupon}: {error}"
            raise ValueError(msg) from error
        lowest.append(float(root))
    return RateTree(volatility=volatility, lowest_rates=tuple(lowest))


__all__ = ["RateTree", "TreeNode", "TreeValuation", "calibrate_rate_tree", "value_on_tree"]
