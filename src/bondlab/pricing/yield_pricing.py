r"""Price and yield: the two directions of the same relationship.

The pricing kernel is built once per ``(bond, settlement)`` pair by
:func:`discount_terms`, which resolves the two things a yield calculation actually
needs: the remaining cashflow amounts, and the time to each one measured in the
convention the market quotes in.

That time measure is the subtle part. Street convention does **not** measure time with
the accrual day count directly. It measures it in *coupon periods*: the fraction of the
current period still to run, plus a whole count of periods thereafter. A full period is
exactly :math:`1/f` of a year no matter how many days it contains. Using an ACT/365
year fraction here instead would reprice every bond by a few basis points, which is
precisely the class of error this library exists to avoid.

.. math::
    P_{\text{dirty}} = \sum_k A_k \left(1 + \frac{y}{f}\right)^{-f t_k},
    \qquad t_k = \frac{w + k}{f_{\text{bond}}}

where :math:`w` is the unexpired fraction of the current coupon period.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
.. [2] ICMA, *Rule 251*.
.. [3] US Treasury, *Uniform Offering Circular*, 31 CFR Part 356, Appendix B, which
   gives the one-period-remaining simple-interest formula.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from bondlab.cashflows import CashflowKind
from bondlab.conventions.quoting import Compounding, YieldConvention
from bondlab.instruments.base import Bond, entitled_cashflows
from bondlab.pricing.solvers import bracket_root, newton_safeguarded
from bondlab.time.frequency import Frequency

__all__ = [
    "DiscountTerms",
    "PriceDerivatives",
    "clean_price_from_yield",
    "current_yield",
    "dirty_price_from_yield",
    "discount_factors",
    "discount_terms",
    "price_derivatives",
    "simple_yield",
    "yield_from_clean_price",
    "yield_from_dirty_price",
]

_YIELD_LOWER_BOUND = -0.99
_YIELD_UPPER_BOUND = 10.0
_YIELD_XTOL = 1e-15


@dataclass(frozen=True, slots=True)
class DiscountTerms:
    r"""The remaining cashflows of a bond as seen from a settlement date.

    Attributes
    ----------
    amounts
        Cashflow amounts, in payment-date order, per unit of the bond's face.
    years
        Time to each cashflow in years, measured in the street convention: whole coupon
        periods plus the unexpired fraction of the current one, divided by the coupon
        frequency. For ``Frequency.ONCE`` instruments there is no period structure and
        the accrual day count is used directly.
    payment_dates
        The payment date of each retained cashflow, aligned with ``amounts``. Kept so
        that callers needing per-flow present values -- PV01, key rate durations -- can
        map a flow back to its date without re-deriving the settlement filter.
    in_final_period
        Whether every remaining cashflow falls on one date **and** that date lies no
        more than one coupon period away. This, not merely "one payment remains", is
        what activates the street convention's simple-interest rule.

        The distinction is not pedantic. Simple discounting :math:`1/(1+yt)` has a pole
        at :math:`y = -1/t` and turns negative beyond it. Inside a coupon period
        :math:`t \le 1/f \le 1`, so the pole sits outside any admissible yield and the
        formula is well behaved. Applied to a thirty-year zero -- which also has exactly
        one remaining payment -- the pole lands at -3.3%, inside the range of yields
        that have actually traded, and the price function stops being monotone.
    """

    amounts: NDArray[np.float64]
    years: NDArray[np.float64]
    payment_dates: tuple[date, ...]
    in_final_period: bool

    def __post_init__(self) -> None:
        """Validate that the arrays line up and times are positive."""
        if len(self.payment_dates) != self.amounts.size:
            msg = (
                f"payment_dates has {len(self.payment_dates)} entries but amounts has "
                f"{self.amounts.size}"
            )
            raise ValueError(msg)
        if self.amounts.shape != self.years.shape:
            msg = f"amounts has shape {self.amounts.shape} but years has shape {self.years.shape}"
            raise ValueError(msg)
        if self.amounts.size == 0:
            msg = "no cashflows remain; the instrument has already matured"
            raise ValueError(msg)
        if bool(np.any(self.years <= 0.0)):
            msg = f"every remaining cashflow must lie in the future; got years={self.years!r}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class PriceDerivatives:
    r"""A dirty price and its first two derivatives with respect to yield.

    Attributes
    ----------
    dirty_price
        :math:`P(y)`.
    first
        :math:`\partial P/\partial y`, per unit yield (not per basis point).
    second
        :math:`\partial^2 P/\partial y^2`.
    """

    dirty_price: float
    first: float
    second: float


def discount_terms(bond: Bond, settlement: date) -> DiscountTerms:
    """Reduce ``bond`` to the cashflows and street-convention times seen at settlement.

    Entitlement is resolved by :func:`~bondlab.instruments.base.entitled_cashflows`, so a
    coupon whose accrual has ended belongs to the seller even if its payment was rolled
    past settlement.

    Parameters
    ----------
    bond
        Any instrument satisfying the :class:`~bondlab.instruments.base.Bond` protocol.
    settlement
        Settlement date. Must precede maturity.

    Raises
    ------
    ValueError
        If ``settlement`` is on or after the maturity date, naming both dates.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    """
    schedule = bond.schedule
    if settlement >= schedule.maturity_date:
        msg = (
            f"settlement {settlement} is on or after maturity "
            f"{schedule.maturity_date}; the instrument has no remaining cashflows"
        )
        raise ValueError(msg)

    leg = entitled_cashflows(bond, settlement)
    periods = schedule.periods

    if schedule.frequency is Frequency.ONCE:
        # No coupon period exists, so "within the final period" degenerates to the
        # money-market horizon of one year.
        final_period = periods[-1].coupon_period(schedule.frequency)
        years = [
            bond.day_count.year_fraction(settlement, flow.payment_date, final_period)
            for flow in leg.flows
        ]
    else:
        current_index, unexpired = _current_period_fraction(bond, settlement)
        index_of_payment = {p.payment_date: i for i, p in enumerate(periods)}
        periods_per_year = float(schedule.frequency.periods_per_year)
        years = [
            (unexpired + index_of_payment[flow.payment_date] - current_index) / periods_per_year
            for flow in leg.flows
        ]

    # One coupon period, or one year where there is no coupon structure.
    period_length = (
        1.0
        if schedule.frequency is Frequency.ONCE
        else 1.0 / float(schedule.frequency.periods_per_year)
    )
    return DiscountTerms(
        amounts=np.asarray(leg.amounts, dtype=np.float64),
        years=np.asarray(years, dtype=np.float64),
        payment_dates=leg.payment_dates,
        in_final_period=(
            len(set(leg.payment_dates)) == 1 and max(years) <= period_length * (1.0 + 1e-9)
        ),
    )


def _current_period_fraction(bond: Bond, settlement: date) -> tuple[int, float]:
    r"""Return the index of the coupon period containing settlement and its unexpired part.

    The unexpired fraction :math:`w` satisfies :math:`w = 1` at the period start and
    :math:`w \to 0` at the period end. Settlement before the dated date gives
    :math:`w > 1`, which correctly prices a when-issued trade.
    """
    schedule = bond.schedule
    day_count = bond.day_count
    periods = schedule.periods

    if settlement < schedule.effective_date:
        period = periods[0]
        coupon_period = period.coupon_period(schedule.frequency)
        full = day_count.year_fraction(period.accrual_start, period.accrual_end, coupon_period)
        _reject_degenerate_period(full, period.accrual_start, period.accrual_end)
        ahead = day_count.year_fraction(settlement, period.accrual_start, coupon_period)
        return 0, 1.0 + ahead / full

    containing = schedule.period_containing(settlement)
    if containing is None:  # pragma: no cover - defensive; settlement < maturity is checked
        msg = f"settlement {settlement} falls outside the schedule of the instrument"
        raise ValueError(msg)
    period = containing
    index = periods.index(period)
    coupon_period = period.coupon_period(schedule.frequency)
    full = day_count.year_fraction(period.accrual_start, period.accrual_end, coupon_period)
    _reject_degenerate_period(full, period.accrual_start, period.accrual_end)
    earned = day_count.year_fraction(period.accrual_start, settlement, coupon_period)
    return index, (full - earned) / full


def _reject_degenerate_period(full: float, start: date, end: date) -> None:
    if full <= 0.0:
        msg = (
            f"coupon period {start} to {end} has a zero-length accrual factor under the "
            f"instrument's day count; the schedule is degenerate"
        )
        raise ValueError(msg)


def discount_factors(
    terms: DiscountTerms, ytm: float, convention: YieldConvention
) -> NDArray[np.float64]:
    """Return the discount factor applied to each remaining cashflow at yield ``ytm``.

    Exposed because the risk layer needs the individual present values, not only their
    sum, to form the PV-weighted average time that is Macaulay duration.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    """
    if convention.simple_final_period and terms.in_final_period:
        return 1.0 / (1.0 + ytm * terms.years)
    if convention.compounding is Compounding.CONTINUOUS:
        return np.exp(-ytm * terms.years)
    if convention.compounding is Compounding.SIMPLE:
        return 1.0 / _simple_denominator(ytm, terms.years)
    f = float(convention.frequency.periods_per_year)
    base = 1.0 + ytm / f
    if base <= 0.0:
        msg = (
            f"yield {ytm} is at or below -{f * 100:.0f}% and makes the compounding "
            f"factor (1 + y/f) = {base} non-positive; no price exists"
        )
        raise ValueError(msg)
    return base ** (-f * terms.years)


def _simple_denominator(ytm: float, years: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return :math:`1 + y t`, refusing the pole where simple discounting flips sign.

    Simple interest is only meaningful while :math:`1 + yt > 0`. Past that point the
    discount factor is negative and the price function is neither monotone nor
    invertible, so a solver handed it will either fail to bracket or converge on a root
    that is not a yield.
    """
    denominator = 1.0 + ytm * years
    if bool(np.any(denominator <= 0.0)):
        worst = float(np.min(denominator))
        msg = (
            f"yield {ytm} makes the simple-interest factor (1 + y*t) equal {worst}, "
            f"which is not positive; no price exists at that yield on a simple basis"
        )
        raise ValueError(msg)
    return denominator


def dirty_price_from_yield(
    bond: Bond, settlement: date, ytm: float, convention: YieldConvention
) -> float:
    r"""Return the dirty (full, invoice) price per 100 face.

    .. math::
        P_{\text{dirty}} = \sum_k A_k \left(1 + \frac{y}{f}\right)^{-f t_k}

    with the final coupon period discounted on simple interest when
    ``convention.simple_final_period`` is set and one payment date remains.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    .. [2] US Treasury, *Uniform Offering Circular*, 31 CFR Part 356, Appendix B.
    """
    terms = discount_terms(bond, settlement)
    return float(np.dot(terms.amounts, discount_factors(terms, ytm, convention)))


def clean_price_from_yield(
    bond: Bond, settlement: date, ytm: float, convention: YieldConvention
) -> float:
    """Return the clean (quoted) price per 100 face: dirty price less accrued interest.

    During an ex-dividend period accrued interest is negative, so the clean price
    exceeds the dirty price.

    References
    ----------
    .. [1] ICMA, *Rule 251*.
    """
    return dirty_price_from_yield(bond, settlement, ytm, convention) - bond.accrued_interest(
        settlement
    )


def price_derivatives(
    bond: Bond, settlement: date, ytm: float, convention: YieldConvention
) -> PriceDerivatives:
    r"""Return the dirty price and its first two exact derivatives with respect to yield.

    For the compounded convention,

    .. math::
        \frac{\partial P}{\partial y} = -\sum_k A_k t_k
            \left(1+\frac{y}{f}\right)^{-f t_k - 1},
        \qquad
        \frac{\partial^2 P}{\partial y^2} = \sum_k A_k t_k
            \left(t_k + \frac{1}{f}\right)
            \left(1+\frac{y}{f}\right)^{-f t_k - 2}

    These are the closed forms behind :mod:`bondlab.risk.analytic`; they are exact, not
    finite differences, and the test suite checks them against a central difference.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4
       ("Bond price volatility").
    """
    terms = discount_terms(bond, settlement)
    t = terms.years
    a = terms.amounts

    if convention.simple_final_period and terms.in_final_period:
        denominator = 1.0 + ytm * t
        price = float(np.dot(a, 1.0 / denominator))
        first = float(-np.dot(a, t / denominator**2))
        second = float(2.0 * np.dot(a, t**2 / denominator**3))
        return PriceDerivatives(dirty_price=price, first=first, second=second)

    if convention.compounding is Compounding.CONTINUOUS:
        df = np.exp(-ytm * t)
        return PriceDerivatives(
            dirty_price=float(np.dot(a, df)),
            first=float(-np.dot(a, t * df)),
            second=float(np.dot(a, t**2 * df)),
        )

    if convention.compounding is Compounding.SIMPLE:
        denominator = _simple_denominator(ytm, t)
        return PriceDerivatives(
            dirty_price=float(np.dot(a, 1.0 / denominator)),
            first=float(-np.dot(a, t / denominator**2)),
            second=float(2.0 * np.dot(a, t**2 / denominator**3)),
        )

    f = float(convention.frequency.periods_per_year)
    base = 1.0 + ytm / f
    if base <= 0.0:
        msg = (
            f"yield {ytm} is at or below -{f * 100:.0f}% and makes the compounding "
            f"factor (1 + y/f) = {base} non-positive; no price exists"
        )
        raise ValueError(msg)
    df = base ** (-f * t)
    return PriceDerivatives(
        dirty_price=float(np.dot(a, df)),
        first=float(-np.dot(a, t * df / base)),
        second=float(np.dot(a, t * (t + 1.0 / f) * df / base**2)),
    )


def _initial_yield_guess(bond: Bond, settlement: date, dirty_price: float) -> float:
    r"""Return a crude current-yield-plus-pull-to-par approximation, used to warm start.

    .. math::
        y_0 \approx \frac{C + (R - P)/n}{(R + P)/2}

    Accuracy is irrelevant beyond getting Newton into the right basin; the solve is
    bracketed regardless.
    """
    terms = discount_terms(bond, settlement)
    years_to_maturity = float(terms.years[-1])
    redemption = float(terms.amounts[-1])
    annual_coupon = float(terms.amounts[:-1].sum()) / max(years_to_maturity, 1e-9)
    average = 0.5 * (redemption + dirty_price)
    if average <= 0.0:  # pragma: no cover - defensive
        return 0.05
    return (annual_coupon + (redemption - dirty_price) / max(years_to_maturity, 1e-9)) / average


def yield_from_dirty_price(
    bond: Bond, settlement: date, dirty_price: float, convention: YieldConvention
) -> float:
    """Solve for the yield that reproduces ``dirty_price``.

    Uses a safeguarded Newton iteration warm started from an analytic approximation, with
    an expanding bracket that guarantees the solve is bounded even for deeply distressed
    or negative-yielding paper.

    Raises
    ------
    ValueError
        If ``dirty_price`` is not positive.
    ~bondlab.pricing.solvers.SolverFailure
        If no yield in ``[-99%, 1000%]`` reproduces the price.

    References
    ----------
    .. [1] Press, W. H. et al., *Numerical Recipes*, 3rd ed., Section 9.4.
    """
    if dirty_price <= 0.0:
        msg = f"dirty price must be positive; received {dirty_price}"
        raise ValueError(msg)

    def objective(y: float) -> float:
        return dirty_price - dirty_price_from_yield(bond, settlement, y, convention)

    def objective_prime(y: float) -> float:
        return -price_derivatives(bond, settlement, y, convention).first

    guess = _initial_yield_guess(bond, settlement, dirty_price)
    lower, upper = bracket_root(
        objective,
        guess,
        lower_bound=_YIELD_LOWER_BOUND,
        upper_bound=_YIELD_UPPER_BOUND,
        initial_width=0.02,
        max_expansions=60,
    )
    if lower == upper:
        return lower
    return newton_safeguarded(objective, objective_prime, guess, lower, upper, xtol=_YIELD_XTOL)


def yield_from_clean_price(
    bond: Bond, settlement: date, clean_price: float, convention: YieldConvention
) -> float:
    """Solve for the yield that reproduces ``clean_price``.

    Converts to a dirty price by adding accrued interest and delegates to
    :func:`yield_from_dirty_price`.
    """
    dirty = clean_price + bond.accrued_interest(settlement)
    return yield_from_dirty_price(bond, settlement, dirty, convention)


def current_yield(bond: Bond, settlement: date, clean_price: float) -> float:
    r"""Return the current yield: annual coupon income over clean price.

    .. math::
        y_{\text{current}} = \frac{\text{annual coupon}}{P_{\text{clean}}}

    Ignores the pull to par entirely, and is quoted mainly for income comparison.

    Raises
    ------
    ValueError
        If ``clean_price`` is not positive.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 5.
    """
    if clean_price <= 0.0:
        msg = f"clean price must be positive; received {clean_price}"
        raise ValueError(msg)
    schedule = bond.schedule
    if schedule.frequency is Frequency.ONCE:
        return 0.0
    period = schedule.period_containing(settlement) or schedule.periods[0]
    coupon = next(
        (
            f.amount
            for f in bond.cashflows().flows
            if f.kind is CashflowKind.COUPON and f.payment_date == period.payment_date
        ),
        0.0,
    )
    return coupon * schedule.frequency.periods_per_year / clean_price


def simple_yield(bond: Bond, settlement: date, clean_price: float) -> float:
    r"""Return the Japanese simple yield, used for short-dated and discount instruments.

    .. math::
        y_{\text{simple}} = \frac{C + (R - P_{\text{clean}})/n}{P_{\text{clean}}}

    where :math:`n` is the time to maturity in years under the bond's accrual day count.
    Unlike the compounded yield this has a closed form, which is why bill and short-dated
    JGB markets quote it.

    Raises
    ------
    ValueError
        If ``clean_price`` is not positive.

    References
    ----------
    .. [1] Japan Securities Dealers Association, *Standards for bond trading*
       (simple yield to maturity).
    """
    if clean_price <= 0.0:
        msg = f"clean price must be positive; received {clean_price}"
        raise ValueError(msg)
    terms = discount_terms(bond, settlement)
    years = float(terms.years[-1])
    redemption = float(terms.amounts[-1])
    coupon_income = float(terms.amounts[:-1].sum())
    annual_coupon = coupon_income / years if years > 0.0 else 0.0
    return (annual_coupon + (redemption - clean_price) / years) / clean_price
