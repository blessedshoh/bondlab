r"""Curve interpolation schemes.

Every scheme here is expressed against the same canonical quantity: the **log discount
factor** :math:`\ell(t) = \ln P(0,t)`. That is what the curve stores, because it is
convention-free, has no singularity at :math:`t \to 0`, and makes the instantaneous
forward exactly :math:`f(t) = -\ell'(t)` rather than approximately so.

A scheme is free to work in whatever space it is defined in — zero rates, discrete
forwards — and converts on :meth:`InterpolationScheme.fit`. Every scheme reproduces its
pillar values exactly, which is what makes the bootstrap's "reprices its own inputs"
test achievable.

Extrapolation is uniform across schemes and is stated rather than inferred:

* **Before the first pillar**: constant zero rate, i.e. :math:`\ell(t) = t\,\ell_1/t_1`.
* **After the last pillar**: flat instantaneous forward equal to the last discrete
  forward. Flat-forward extrapolation is the only common choice that cannot manufacture
  a negative forward at the long end.

References
----------
.. [1] Hagan, P. S. and West, G. (2006), "Interpolation Methods for Curve
   Construction", *Applied Mathematical Finance* 13(2), 89-129.
.. [2] Hagan, P. S. and West, G. (2008), "Methods for Constructing a Yield Curve",
   *Wilmott Magazine*, May 2008, 70-81.
.. [3] Fritsch, F. N. and Carlson, R. E. (1980), "Monotone Piecewise Cubic
   Interpolation", *SIAM Journal on Numerical Analysis* 17(2), 238-246.
.. [4] Andersen, L. and Piterbarg, V., *Interest Rate Modeling*, Vol. 1, Ch. 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded

__all__ = [
    "ForwardCurve",
    "Interpolation",
    "InterpolationScheme",
    "LinearOnLogDiscount",
    "LinearOnZeroRate",
    "MonotoneConvex",
    "MonotoneCubicSpline",
    "NaturalCubicSpline",
]


@runtime_checkable
class Interpolation(Protocol):
    """A fitted interpolation, evaluable at any positive time."""

    @property
    def name(self) -> str:
        """Return the scheme name."""
        ...

    def log_discount(self, t: float) -> float:
        r"""Return :math:`\ln P(0,t)`."""
        ...

    def log_discounts(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""Return :math:`\ln P(0,t)` for an array of times."""
        ...


@runtime_checkable
class ForwardCurve(Protocol):
    """An interpolation that can report its instantaneous forward rate.

    Narrower than :class:`Interpolation` and satisfied only by schemes built on the
    forward curve. It exists because "forwards stay positive" is a claim
    :class:`MonotoneConvex` makes, and a claim about a function the caller cannot reach
    is a claim that cannot be tested.
    """

    def instantaneous_forward(self, t: float) -> float:
        r"""Return :math:`f(t) = -\ell'(t)`."""
        ...


@runtime_checkable
class InterpolationScheme(Protocol):
    """A stateless factory that fits itself to a set of pillars.

    Split into scheme and fitted interpolation so that the fitted object can be a frozen
    value object holding its coefficients (Invariant 4), while the scheme itself is a
    reusable, comparable description of a choice.
    """

    @property
    def name(self) -> str:
        """Return the scheme name."""
        ...

    def fit(self, times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> Interpolation:
        """Fit to pillar times (strictly increasing, positive) and log discount factors."""
        ...


def _validate_pillars(times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> None:
    if times.shape != log_discounts.shape:
        msg = f"times has shape {times.shape} but log_discounts has shape {log_discounts.shape}"
        raise ValueError(msg)
    if times.size < 1:
        msg = "at least one pillar is required to fit an interpolation; received none"
        raise ValueError(msg)
    if bool(np.any(times <= 0.0)):
        msg = f"every pillar time must be strictly positive; received {times.tolist()}"
        raise ValueError(msg)
    if times.size > 1 and bool(np.any(np.diff(times) <= 0.0)):
        msg = f"pillar times must be strictly increasing; received {times.tolist()}"
        raise ValueError(msg)


def _extended_grid(
    times: NDArray[np.float64], log_discounts: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Prepend the trivial pillar :math:`(0, \ln P(0,0)) = (0, 0)`."""
    return (
        np.concatenate(([0.0], times)),
        np.concatenate(([0.0], log_discounts)),
    )


def _flat_forward_tail(
    t: NDArray[np.float64],
    last_time: float,
    last_log_discount: float,
    tail_forward: float,
) -> NDArray[np.float64]:
    return last_log_discount - tail_forward * (t - last_time)


# ---------------------------------------------------------------------------
# Linear on log discount factor  ==  piecewise constant forwards
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _FittedLinearOnLogDiscount:
    times: NDArray[np.float64]
    pillar_log_discounts: NDArray[np.float64]
    tail_forward: float

    @property
    def name(self) -> str:
        """Return ``"LinearOnLogDiscount"``."""
        return "LinearOnLogDiscount"

    def log_discount(self, t: float) -> float:
        """Return the interpolated log discount factor at ``t``."""
        return float(self.log_discounts(np.asarray([t], dtype=np.float64))[0])

    def log_discounts(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate by straight-line interpolation in log discount space."""
        t = np.asarray(times, dtype=np.float64)
        inside = np.interp(t, self.times, self.pillar_log_discounts)
        tail = _flat_forward_tail(
            t, float(self.times[-1]), float(self.pillar_log_discounts[-1]), self.tail_forward
        )
        return np.where(t > self.times[-1], tail, inside)


@dataclass(frozen=True, slots=True)
class LinearOnLogDiscount:
    r"""Linear interpolation of :math:`\ln P(0,t)`, giving piecewise constant forwards.

    The workhorse scheme. Forwards are constant within each pillar interval and jump at
    the pillars, which is unrealistic but perfectly local: moving one pillar cannot
    change the curve anywhere outside its two neighbouring intervals. Forwards are
    guaranteed positive whenever the input discount factors are decreasing.

    References
    ----------
    .. [1] Hagan, P. S. and West, G. (2006), Section 2, "Linear on the log of discount
       factors".
    """

    @property
    def name(self) -> str:
        """Return ``"LinearOnLogDiscount"``."""
        return "LinearOnLogDiscount"

    def fit(self, times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> Interpolation:
        """Fit to the pillars. Exact at every pillar by construction."""
        _validate_pillars(times, log_discounts)
        grid_t, grid_l = _extended_grid(times, log_discounts)
        tail = -(grid_l[-1] - grid_l[-2]) / (grid_t[-1] - grid_t[-2])
        return _FittedLinearOnLogDiscount(
            times=grid_t, pillar_log_discounts=grid_l, tail_forward=float(tail)
        )


# ---------------------------------------------------------------------------
# Schemes defined on zero rates
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _FittedZeroRateCurve:
    """Common evaluation for any scheme whose working space is the zero rate."""

    times: NDArray[np.float64]
    zero_rates: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    scheme_name: str
    tail_forward: float
    cubic: bool

    @property
    def name(self) -> str:
        """Return the scheme name."""
        return self.scheme_name

    def log_discount(self, t: float) -> float:
        """Return the interpolated log discount factor at ``t``."""
        return float(self.log_discounts(np.asarray([t], dtype=np.float64))[0])

    def log_discounts(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""Return :math:`-z(t)\,t`, with flat-forward extrapolation past the last pillar."""
        t = np.asarray(times, dtype=np.float64)
        clipped = np.clip(t, self.times[0], self.times[-1])
        zeros = (
            _hermite_evaluate(self.times, self.zero_rates, self.coefficients, clipped)
            if self.cubic
            else np.interp(clipped, self.times, self.zero_rates)
        )
        inside = -zeros * t
        last_log_discount = -float(self.zero_rates[-1]) * float(self.times[-1])
        tail = _flat_forward_tail(t, float(self.times[-1]), last_log_discount, self.tail_forward)
        return np.where(t > self.times[-1], tail, inside)


def _zero_rates_from_log_discounts(
    times: NDArray[np.float64], log_discounts: NDArray[np.float64]
) -> NDArray[np.float64]:
    return -log_discounts / times


def _tail_forward(times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> float:
    if times.size == 1:
        return float(-log_discounts[0] / times[0])
    return float(-(log_discounts[-1] - log_discounts[-2]) / (times[-1] - times[-2]))


@dataclass(frozen=True, slots=True)
class LinearOnZeroRate:
    """Linear interpolation of the continuously compounded zero rate.

    Simple and widely quoted, but it does **not** guarantee positive forwards: a curve
    that is steeply inverted between two pillars can imply a negative instantaneous
    forward even from strictly decreasing discount factors. Use it when a counterparty
    quotes on this basis, not because it is well behaved.

    References
    ----------
    .. [1] Hagan, P. S. and West, G. (2006), Section 2, "Linear on rates".
    """

    @property
    def name(self) -> str:
        """Return ``"LinearOnZeroRate"``."""
        return "LinearOnZeroRate"

    def fit(self, times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> Interpolation:
        """Fit to the pillars, converting to zero-rate space."""
        _validate_pillars(times, log_discounts)
        return _FittedZeroRateCurve(
            times=times,
            zero_rates=_zero_rates_from_log_discounts(times, log_discounts),
            coefficients=np.zeros_like(times),
            scheme_name=self.name,
            tail_forward=_tail_forward(times, log_discounts),
            cubic=False,
        )


@dataclass(frozen=True, slots=True)
class NaturalCubicSpline:
    """Natural cubic spline through the zero rates: :math:`z''` vanishes at both ends.

    Smooth (:math:`C^2`) but non-local and not monotonicity-preserving: perturbing one
    pillar ripples across the whole curve, and the spline will overshoot between
    closely-spaced pillars. Included because it is what many published curves use, not
    because it is recommended for a trading book.

    References
    ----------
    .. [1] Press, W. H. et al., *Numerical Recipes*, 3rd ed., Section 3.3.
    .. [2] Hagan, P. S. and West, G. (2006), Section 3, on spline overshoot.
    """

    @property
    def name(self) -> str:
        """Return ``"NaturalCubicSpline"``."""
        return "NaturalCubicSpline"

    def fit(self, times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> Interpolation:
        """Fit a natural cubic spline to the zero rates."""
        _validate_pillars(times, log_discounts)
        zeros = _zero_rates_from_log_discounts(times, log_discounts)
        return _FittedZeroRateCurve(
            times=times,
            zero_rates=zeros,
            coefficients=_natural_spline_tangents(times, zeros),
            scheme_name=self.name,
            tail_forward=_tail_forward(times, log_discounts),
            cubic=True,
        )


@dataclass(frozen=True, slots=True)
class MonotoneCubicSpline:
    """Fritsch-Carlson monotone cubic Hermite spline through the zero rates.

    :math:`C^1` rather than :math:`C^2`, but it cannot overshoot: where the input zero
    rates are monotone, the interpolant is monotone. That is usually the property that
    matters on a desk.

    References
    ----------
    .. [1] Fritsch, F. N. and Carlson, R. E. (1980), *SIAM J. Numer. Anal.* 17(2),
       238-246.
    """

    @property
    def name(self) -> str:
        """Return ``"MonotoneCubicSpline"``."""
        return "MonotoneCubicSpline"

    def fit(self, times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> Interpolation:
        """Fit a monotonicity-preserving cubic Hermite spline to the zero rates."""
        _validate_pillars(times, log_discounts)
        zeros = _zero_rates_from_log_discounts(times, log_discounts)
        return _FittedZeroRateCurve(
            times=times,
            zero_rates=zeros,
            coefficients=_fritsch_carlson_tangents(times, zeros),
            scheme_name=self.name,
            tail_forward=_tail_forward(times, log_discounts),
            cubic=True,
        )


def _natural_spline_tangents(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return first derivatives at the knots of the natural cubic spline through ``y``."""
    n = x.size
    if n < 3:  # noqa: PLR2004
        return _fritsch_carlson_tangents(x, y)
    h = np.diff(x)
    delta = np.diff(y) / h
    # Tridiagonal system for the interior second derivatives, natural at the ends.
    ab = np.zeros((3, n - 2), dtype=np.float64)
    rhs = 6.0 * (delta[1:] - delta[:-1])
    ab[0, 1:] = h[1:-1]
    ab[1, :] = 2.0 * (h[:-1] + h[1:])
    ab[2, :-1] = h[1:-1]
    interior = solve_banded((1, 1), ab, rhs)
    second = np.concatenate(([0.0], np.asarray(interior, dtype=np.float64), [0.0]))
    tangents = np.empty(n, dtype=np.float64)
    tangents[:-1] = delta - h * (2.0 * second[:-1] + second[1:]) / 6.0
    tangents[-1] = delta[-1] + h[-1] * (2.0 * second[-1] + second[-2]) / 6.0
    return tangents


def _fritsch_carlson_tangents(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return monotonicity-preserving Hermite tangents (Fritsch-Carlson limiter)."""
    n = x.size
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    h = np.diff(x)
    delta = np.diff(y) / h
    m = np.empty(n, dtype=np.float64)
    m[0] = delta[0]
    m[-1] = delta[-1]
    if n > 2:  # noqa: PLR2004
        m[1:-1] = 0.5 * (delta[:-1] + delta[1:])
    for i in range(n - 1):
        if delta[i] == 0.0:
            m[i] = 0.0
            m[i + 1] = 0.0
            continue
        alpha = m[i] / delta[i]
        beta = m[i + 1] / delta[i]
        if alpha < 0.0:
            m[i] = 0.0
            alpha = 0.0
        if beta < 0.0:
            m[i + 1] = 0.0
            beta = 0.0
        norm = alpha * alpha + beta * beta
        if norm > 9.0:  # noqa: PLR2004
            tau = 3.0 / np.sqrt(norm)
            m[i] = tau * alpha * delta[i]
            m[i + 1] = tau * beta * delta[i]
    return m


def _hermite_evaluate(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    tangents: NDArray[np.float64],
    query: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate a cubic Hermite interpolant with the given knot tangents."""
    if x.size == 1:
        return np.full_like(query, y[0])
    index = np.clip(np.searchsorted(x, query, side="right") - 1, 0, x.size - 2)
    h = x[index + 1] - x[index]
    s = (query - x[index]) / h
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    return (
        h00 * y[index]
        + h10 * h * tangents[index]
        + h01 * y[index + 1]
        + h11 * h * tangents[index + 1]
    )


# ---------------------------------------------------------------------------
# Hagan-West monotone convex
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _FittedMonotoneConvex:
    times: NDArray[np.float64]
    pillar_log_discounts: NDArray[np.float64]
    discrete_forwards: NDArray[np.float64]
    node_forwards: NDArray[np.float64]

    @property
    def name(self) -> str:
        """Return ``"MonotoneConvex"``."""
        return "MonotoneConvex"

    def log_discount(self, t: float) -> float:
        """Return the interpolated log discount factor at ``t``."""
        return float(self.log_discounts_at(np.asarray([t], dtype=np.float64))[0])

    def log_discounts(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the interpolated log discount factors at ``times``."""
        return self.log_discounts_at(np.asarray(times, dtype=np.float64))

    def log_discounts_at(self, query: NDArray[np.float64]) -> NDArray[np.float64]:
        """Integrate the piecewise forward curve from the enclosing pillar."""
        out = np.empty_like(query)
        last_time = float(self.times[-1])
        last_log = float(self.pillar_log_discounts[-1])
        tail_forward = float(self.discrete_forwards[-1])
        for position, t in enumerate(query):
            if t > last_time:
                out[position] = last_log - tail_forward * (t - last_time)
                continue
            i = int(np.clip(np.searchsorted(self.times, t, side="left"), 1, self.times.size - 1))
            left, right = float(self.times[i - 1]), float(self.times[i])
            width = right - left
            x = (t - left) / width
            fd = float(self.discrete_forwards[i - 1])
            g0 = float(self.node_forwards[i - 1]) - fd
            g1 = float(self.node_forwards[i]) - fd
            out[position] = (
                float(self.pillar_log_discounts[i - 1])
                - fd * (t - left)
                - width * _monotone_convex_integral(g0, g1, x)
            )
        return out

    def instantaneous_forward(self, t: float) -> float:
        """Return the instantaneous forward rate at ``t``.

        Exposed because the positivity guarantee this scheme claims is a statement about
        this function, and the test suite has to be able to check it.
        """
        last_time = float(self.times[-1])
        if t >= last_time:
            return float(self.discrete_forwards[-1])
        i = int(np.clip(np.searchsorted(self.times, t, side="left"), 1, self.times.size - 1))
        left, right = float(self.times[i - 1]), float(self.times[i])
        x = (t - left) / (right - left)
        fd = float(self.discrete_forwards[i - 1])
        g0 = float(self.node_forwards[i - 1]) - fd
        g1 = float(self.node_forwards[i]) - fd
        return fd + _monotone_convex_g(g0, g1, x)


@dataclass(frozen=True, slots=True)
class MonotoneConvex:
    r"""Hagan-West monotone convex interpolation on discrete forward rates.

    The scheme that actually does what a curve interpolator should. It fits a piecewise
    quadratic instantaneous forward curve whose integral reproduces every input discrete
    forward exactly, so the curve reprices its inputs; and it applies the Hagan-West
    region analysis so that the forward curve is **monotone where the inputs are
    monotone** and **never negative** when the inputs are positive.

    The construction, in three steps:

    1. Discrete forwards :math:`f^d_i` over each pillar interval, from the log discount
       factors.
    2. Instantaneous forwards at the nodes by the length-weighted average
       :math:`f_i = \frac{t_i - t_{i-1}}{t_{i+1}-t_{i-1}}f^d_{i+1}
       + \frac{t_{i+1}-t_i}{t_{i+1}-t_{i-1}}f^d_i`, with the end values reflected, then
       collared into :math:`[0, 2\min(f^d_i, f^d_{i+1})]` to enforce positivity.
    3. On each interval, a quadratic in :math:`g = f - f^d` chosen from four regions so
       that :math:`\int_0^1 g\,dx = 0` — which is what makes the interpolation exact at
       the pillars — while keeping :math:`f \geq 0`.

    References
    ----------
    .. [1] Hagan, P. S. and West, G. (2006), "Interpolation Methods for Curve
       Construction", *Applied Mathematical Finance* 13(2), 89-129, Section 4.
    .. [2] Hagan, P. S. and West, G. (2008), *Wilmott Magazine*, May 2008, 70-81.
    """

    @property
    def name(self) -> str:
        """Return ``"MonotoneConvex"``."""
        return "MonotoneConvex"

    def fit(self, times: NDArray[np.float64], log_discounts: NDArray[np.float64]) -> Interpolation:
        """Fit the monotone convex forward curve to the pillars."""
        _validate_pillars(times, log_discounts)
        grid_t, grid_l = _extended_grid(times, log_discounts)
        widths = np.diff(grid_t)
        discrete = -np.diff(grid_l) / widths
        nodes = _monotone_convex_node_forwards(grid_t, discrete)
        return _FittedMonotoneConvex(
            times=grid_t,
            pillar_log_discounts=grid_l,
            discrete_forwards=discrete,
            node_forwards=nodes,
        )


def _monotone_convex_node_forwards(
    times: NDArray[np.float64], discrete: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return collared instantaneous forwards at each node (Hagan-West step 2)."""
    n = discrete.size
    nodes = np.empty(n + 1, dtype=np.float64)
    if n == 1:
        nodes[0] = nodes[1] = float(discrete[0])
        return nodes
    for i in range(1, n):
        left_width = times[i] - times[i - 1]
        right_width = times[i + 1] - times[i]
        span = left_width + right_width
        nodes[i] = (left_width * discrete[i] + right_width * discrete[i - 1]) / span
    nodes[0] = discrete[0] - 0.5 * (nodes[1] - discrete[0])
    nodes[n] = discrete[-1] - 0.5 * (nodes[n - 1] - discrete[-1])
    # Collar for positivity of the instantaneous forward.
    nodes[0] = min(max(nodes[0], 0.0), 2.0 * discrete[0])
    nodes[n] = min(max(nodes[n], 0.0), 2.0 * discrete[-1])
    for i in range(1, n):
        nodes[i] = min(max(nodes[i], 0.0), 2.0 * min(discrete[i - 1], discrete[i]))
    return nodes


def _monotone_convex_region(g0: float, g1: float) -> int:
    """Classify ``(g0, g1)`` into a Hagan-West region: 0 flat, 1 to 4 as in the paper."""
    if g0 == 0.0 and g1 == 0.0:
        return 0
    if g0 * g1 > 0.0:
        return 4
    if g0 == 0.0 or g1 == 0.0:
        return 1
    if (g0 < 0.0 and -0.5 * g0 <= g1 <= -2.0 * g0) or (g0 > 0.0 and -2.0 * g0 <= g1 <= -0.5 * g0):
        return 1
    if (g0 < 0.0 and g1 > -2.0 * g0) or (g0 > 0.0 and g1 < -2.0 * g0):
        return 2
    return 3


def _monotone_convex_g(g0: float, g1: float, x: float) -> float:  # noqa: PLR0911
    """Return the Hagan-West correction :math:`g(x)` on a single interval."""
    region = _monotone_convex_region(g0, g1)
    if region == 0:
        return 0.0
    if region == 1:
        return g0 * (1.0 - 4.0 * x + 3.0 * x * x) + g1 * (-2.0 * x + 3.0 * x * x)
    if region == 2:  # noqa: PLR2004
        eta = (g1 + 2.0 * g0) / (g1 - g0)
        if x <= eta:
            return g0
        return g0 + (g1 - g0) * ((x - eta) / (1.0 - eta)) ** 2
    if region == 3:  # noqa: PLR2004
        eta = 3.0 * g1 / (g1 - g0)
        if x < eta:
            return g1 + (g0 - g1) * ((eta - x) / eta) ** 2
        return g1
    eta = g1 / (g1 + g0)
    a = -g0 * g1 / (g0 + g1)
    if x < eta:
        return a + (g0 - a) * ((eta - x) / eta) ** 2
    return a + (g1 - a) * ((x - eta) / (1.0 - eta)) ** 2


def _monotone_convex_integral(g0: float, g1: float, x: float) -> float:  # noqa: PLR0911
    r"""Return :math:`G(x) = \int_0^x g(u)\,du`, which satisfies :math:`G(1) = 0`.

    :math:`G(1) = 0` in every region is exactly the condition that makes the scheme
    reproduce the input discrete forwards, and hence the pillar discount factors.
    """
    region = _monotone_convex_region(g0, g1)
    if region == 0:
        return 0.0
    if region == 1:
        x2 = x * x
        x3 = x2 * x
        return g0 * (x - 2.0 * x2 + x3) + g1 * (x3 - x2)
    if region == 2:  # noqa: PLR2004
        eta = (g1 + 2.0 * g0) / (g1 - g0)
        if x <= eta:
            return g0 * x
        return g0 * x + (g1 - g0) * (x - eta) ** 3 / (3.0 * (1.0 - eta) ** 2)
    if region == 3:  # noqa: PLR2004
        eta = 3.0 * g1 / (g1 - g0)
        if x < eta:
            return g1 * x + (g0 - g1) * (eta**3 - (eta - x) ** 3) / (3.0 * eta**2)
        at_eta = g1 * eta + (g0 - g1) * eta / 3.0
        return at_eta + g1 * (x - eta)
    eta = g1 / (g1 + g0)
    a = -g0 * g1 / (g0 + g1)
    if x < eta:
        return a * x + (g0 - a) * (eta**3 - (eta - x) ** 3) / (3.0 * eta**2)
    at_eta = a * eta + (g0 - a) * eta / 3.0
    return at_eta + a * (x - eta) + (g1 - a) * (x - eta) ** 3 / (3.0 * (1.0 - eta) ** 2)
