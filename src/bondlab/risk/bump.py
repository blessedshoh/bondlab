"""Bumped (numerical) risk: effective duration, key rate durations, scenario shocks.

Where :mod:`bondlab.risk.analytic` differentiates a yield formula in closed form, this
module reprices. That is the right tool when the instrument's cashflows are not fixed —
a callable bond, an FRN — or when the shock is not a parallel move in a single yield.

Two rules are enforced throughout because breaking either silently corrupts the answer:

1. **Central differences, always.** A one-sided difference carries a first-order
   truncation error proportional to the bump, which for a 1bp bump is the same order as
   the convexity term being ignored.
2. **The bumped curve is re-fitted under the base curve's own interpolation scheme.**
   :meth:`~bondlab.curves.discount_curve.DiscountCurve.shifted` guarantees this. Fitting
   the bumped curve under a different scheme leaves an interpolation difference in the
   numerator that does not cancel, and it can swamp the true second difference entirely.

References
----------
.. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 5
   ("Key rate and bucket exposures").
.. [2] Ho, T. S. Y. (1992), "Key Rate Durations: Measures of Interest Rate Risks",
   *Journal of Fixed Income* 2(2), 29-44.
.. [3] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4 and Ch. 39.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from bondlab.curves.discount_curve import DiscountCurve
from bondlab.instruments.base import Bond
from bondlab.pricing.curve_pricing import dirty_price_from_curve

__all__ = [
    "KeyRateDuration",
    "bond_curve_pricer",
    "curve_convexity",
    "curve_duration",
    "curve_dv01",
    "key_rate_durations",
    "scenario_price_change",
]

_BASIS_POINT = 1e-4
_DEFAULT_BUMP = 1e-4
# Key-rate shocks default to a hundredth of a basis point. With a non-local scheme such as
# monotone convex, a full 1 bp single-pillar shift can trip the scheme's limiter, so the
# key-rate DV01s stop adding up to the all-pillar DV01 (about 0.4% on a 10-year note off a
# real Treasury curve). At 0.01 bp they add up to 1e-6, and price changes stay far above
# rounding noise. Parallel duration and convexity keep 1 bp: convexity is a second
# difference, which a 0.01 bp step would drown in rounding.
_KEY_RATE_BUMP = 1e-6

CurvePricer = Callable[[DiscountCurve], float]


@dataclass(frozen=True, slots=True)
class KeyRateDuration:
    r"""Sensitivity to a shock at one curve pillar, with the rest of the curve held.

    Attributes
    ----------
    pillar_date
        The pillar that was shocked.
    duration
        :math:`-(1/P)\,\partial P/\partial z_i`, in years.
    dv01
        Price change per basis point at that pillar, per 100 face. Positive.
    """

    pillar_date: date
    duration: float
    dv01: float


def _central(pricer: CurvePricer, curve: DiscountCurve, bump: float) -> tuple[float, float, float]:
    """Return (base, up, down) prices for a parallel shift of the continuous zero rate."""
    if bump <= 0.0:
        msg = f"bump must be positive; received {bump}"
        raise ValueError(msg)
    return (
        pricer(curve.shifted(0.0)),
        pricer(curve.shifted(bump)),
        pricer(curve.shifted(-bump)),
    )


def curve_duration(
    pricer: CurvePricer, curve: DiscountCurve, *, bump: float = _DEFAULT_BUMP
) -> float:
    r"""Return effective duration against a parallel shift of the continuous zero curve.

    .. math::
        D_{\text{eff}} = \frac{P_- - P_+}{2 P_0 \, \Delta y}

    ``pricer`` is any function from a curve to a price, which is what makes this work
    unchanged for an option-free bond, an FRN, and a callable bond: the caller supplies
    the valuation, this supplies the differentiation.

    Raises
    ------
    ValueError
        If the base price is not positive, or ``bump`` is not positive.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 4.
    """
    base, up, down = _central(pricer, curve, bump)
    _reject_non_positive(base)
    return (down - up) / (2.0 * base * bump)


def curve_dv01(pricer: CurvePricer, curve: DiscountCurve, *, bump: float = _DEFAULT_BUMP) -> float:
    r"""Return the price change per basis point of parallel curve shift, per 100 face.

    .. math::
        \mathrm{DV01} = \frac{P_- - P_+}{2\,\Delta y} \times 10^{-4}

    Positive for an ordinary bond.
    """
    _, up, down = _central(pricer, curve, bump)
    return (down - up) / (2.0 * bump) * _BASIS_POINT


def curve_convexity(
    pricer: CurvePricer, curve: DiscountCurve, *, bump: float = _DEFAULT_BUMP
) -> float:
    r"""Return effective convexity against a parallel shift of the continuous zero curve.

    .. math::
        C_{\text{eff}} = \frac{P_+ + P_- - 2P_0}{P_0 (\Delta y)^2}

    Negative for a callable bond trading near its strike, which is the whole reason to
    compute it numerically rather than analytically.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 39.
    """
    base, up, down = _central(pricer, curve, bump)
    _reject_non_positive(base)
    return (up + down - 2.0 * base) / (base * bump * bump)


def key_rate_durations(
    pricer: CurvePricer, curve: DiscountCurve, *, bump: float = _KEY_RATE_BUMP
) -> tuple[KeyRateDuration, ...]:
    r"""Return the sensitivity to a shock at each curve pillar in turn.

    .. math::
        D_i = \frac{P(z_i - h) - P(z_i + h)}{2 P_0 h}, \qquad
        \mathrm{DV01}_i = \frac{P(z_i - h) - P(z_i + h)}{2h} \times 10^{-4}

    The DV01 is always quoted per basis point, whatever the step ``h``. The default step
    is 0.01 bp, not 1 bp: the key-rate DV01s are the partial derivatives of the price, so
    they must add up to the DV01 of shifting every pillar at once, and with a non-local
    scheme such as monotone convex a 1 bp single-pillar shift is large enough to trip the
    scheme's limiter and break that sum (see the note on ``_KEY_RATE_BUMP``).

    Each pillar's zero rate is shocked in isolation and the curve is re-fitted, so the
    shock's shape between pillars is whatever the interpolation scheme implies rather
    than an imposed triangle. That is a deliberate difference from Ho's original
    triangular key rate shifts: with a **local** scheme (linear on log discount) the
    two coincide, and with a non-local scheme the interpolation-implied shape is the one
    the curve would actually take if that quote moved.

    The key rate durations sum to the duration for shifting every pillar's zero rate by
    the same amount. That is close to, but not the same as, :func:`curve_duration`, which
    shifts the whole continuous zero curve: between pillars the two shocks differ by
    whatever the interpolation scheme implies.

    References
    ----------
    .. [1] Ho, T. S. Y. (1992), *Journal of Fixed Income* 2(2), 29-44.
    .. [2] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 5.
    """
    if bump <= 0.0:
        msg = f"bump must be positive; received {bump}"
        raise ValueError(msg)
    zeros = [0.0] * len(curve.pillar_dates)
    base = pricer(curve.with_pillar_shifts(zeros))
    _reject_non_positive(base)

    results: list[KeyRateDuration] = []
    for index, pillar in enumerate(curve.pillar_dates):
        up_shifts = list(zeros)
        down_shifts = list(zeros)
        up_shifts[index] = bump
        down_shifts[index] = -bump
        up = pricer(curve.with_pillar_shifts(up_shifts))
        down = pricer(curve.with_pillar_shifts(down_shifts))
        results.append(
            KeyRateDuration(
                pillar_date=pillar,
                duration=(down - up) / (2.0 * base * bump),
                dv01=(down - up) / (2.0 * bump) * _BASIS_POINT,
            )
        )
    return tuple(results)


def scenario_price_change(
    pricer: CurvePricer, curve: DiscountCurve, shifts: Sequence[float]
) -> float:
    """Return the price change under an arbitrary per-pillar shock.

    A full revaluation, not a duration approximation: steepeners, flatteners, and
    twists are exactly the scenarios where a duration-and-convexity approximation of a
    non-parallel move is least trustworthy.

    Parameters
    ----------
    pricer
        Curve-to-price function.
    curve
        Base curve.
    shifts
        One shift per pillar, in decimal on the continuous zero rate.

    Raises
    ------
    ValueError
        If ``shifts`` does not have one entry per pillar.
    """
    base = pricer(curve.with_pillar_shifts([0.0] * len(curve.pillar_dates)))
    shocked = pricer(curve.with_pillar_shifts(shifts))
    return shocked - base


def bond_curve_pricer(bond: Bond, settlement: date) -> CurvePricer:
    """Return a curve-to-dirty-price function for an option-free bond.

    The adapter that lets an ordinary bond be fed to the generic machinery above.
    """

    def pricer(curve: DiscountCurve) -> float:
        return dirty_price_from_curve(bond, curve, settlement)

    return pricer


def _reject_non_positive(price: float) -> None:
    if price <= 0.0:
        msg = f"base price is {price}, which is not positive; every ratio would be meaningless"
        raise ValueError(msg)
