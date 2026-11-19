"""Quoting conventions: how a yield number is to be read.

A yield is not a number, it is a number plus a convention. 4.25% semiannually
compounded and 4.25% continuously compounded describe different bonds. Every function
in the library that consumes or produces a yield therefore takes a
:class:`YieldConvention` explicitly — there is no default (Invariant 3).

The curve deliberately does *not* store a compounding convention: a discount factor is
convention-free, and :meth:`~bondlab.curves.discount_curve.DiscountCurve.zero_rate`
requires the convention at the point of the query instead.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5,
   "Conventional yield measures".
.. [2] ICMA, *Rule 251*.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from bondlab.time.frequency import Frequency

__all__ = ["Compounding", "YieldConvention"]


class Compounding(Enum):
    r"""How a rate accumulates over time.

    Attributes
    ----------
    SIMPLE
        :math:`DF = 1/(1 + y\,t)`. Money-market instruments and short-dated bills.
    COMPOUNDED
        :math:`DF = (1 + y/f)^{-n}` where :math:`n` is measured in coupon periods.
        The bond market standard.
    CONTINUOUS
        :math:`DF = e^{-y t}`. The natural convention for curves and short-rate models.
    """

    SIMPLE = "simple"
    COMPOUNDED = "compounded"
    CONTINUOUS = "continuous"


@dataclass(frozen=True, slots=True)
class YieldConvention:
    """The complete specification needed to interpret a yield number.

    Attributes
    ----------
    compounding
        How the rate accumulates.
    frequency
        Compounding frequency. Required for ``COMPOUNDED``; ignored for ``SIMPLE`` and
        ``CONTINUOUS``, where it is carried only so that a convention can be compared
        and displayed without losing information.
    simple_final_period
        Whether to price the final coupon period on simple interest. This is the
        distinction between **street yield** (``True``) and **true yield** (``False``)
        for US Treasuries and most domestic markets: once a single payment date
        remains, the street convention discounts it simply rather than compounding a
        fractional period.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5:
       yield on a bond in its final coupon period is quoted on a simple-interest basis.
    """

    compounding: Compounding
    frequency: Frequency
    simple_final_period: bool

    def __post_init__(self) -> None:
        """Reject a compounded convention that cannot state its frequency."""
        if self.compounding is Compounding.COMPOUNDED and self.frequency is Frequency.ONCE:
            msg = (
                "Compounding.COMPOUNDED with Frequency.ONCE is undefined; state an "
                "explicit compounding frequency, or use Compounding.SIMPLE for a "
                "single-payment instrument"
            )
            raise ValueError(msg)

    @property
    def description(self) -> str:
        """Return a human-readable one-line description of the convention."""
        if self.compounding is Compounding.CONTINUOUS:
            return "continuously compounded"
        if self.compounding is Compounding.SIMPLE:
            return "simple interest"
        basis = {
            Frequency.ANNUAL: "annual",
            Frequency.SEMIANNUAL: "semiannual",
            Frequency.QUARTERLY: "quarterly",
            Frequency.MONTHLY: "monthly",
        }[self.frequency]
        suffix = ", simple in final period" if self.simple_final_period else ""
        return f"{basis} compounding{suffix}"

    @classmethod
    def street(cls, frequency: Frequency) -> YieldConvention:
        """Return the street convention: compounded, simple in the final coupon period.

        This is what a Bloomberg YAS screen quotes for a US Treasury and what most
        domestic bond markets mean by "yield".
        """
        return cls(
            compounding=Compounding.COMPOUNDED,
            frequency=frequency,
            simple_final_period=True,
        )

    @classmethod
    def true_yield(cls, frequency: Frequency) -> YieldConvention:
        """Return the true (compound) convention: compounded throughout, including the stub.

        Differs from :meth:`street` only within the final coupon period, where it is
        marginally lower for a bond trading below par.
        """
        return cls(
            compounding=Compounding.COMPOUNDED,
            frequency=frequency,
            simple_final_period=False,
        )

    @classmethod
    def continuous(cls) -> YieldConvention:
        """Return the continuously compounded convention."""
        return cls(
            compounding=Compounding.CONTINUOUS,
            frequency=Frequency.ANNUAL,
            simple_final_period=False,
        )
