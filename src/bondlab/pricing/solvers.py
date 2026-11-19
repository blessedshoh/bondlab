"""Root finders for yield, spread, and margin solves.

Every inverse problem in the library — yield from price, Z-spread, OAS, discount
margin — reduces to finding the root of a smooth, monotone scalar function. The
strategy throughout is the same: take a Newton step when the derivative is available
and the step stays inside the bracket, and fall back to bisection when it does not.
That is Press et al.'s ``rtsafe``, and it inherits Newton's quadratic convergence near
the root without Newton's ability to diverge from a poor starting guess.

A pure Brent implementation is provided for the derivative-free cases (OAS, where each
evaluation is a lattice rollback and no analytic derivative exists).

References
----------
.. [1] Press, W. H. et al., *Numerical Recipes*, 3rd ed., Section 9.4 ("Newton-Raphson
   Method Using Derivatives", ``rtsafe``).
.. [2] Brent, R. P., *Algorithms for Minimization without Derivatives*, Ch. 4.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["SolverFailure", "bracket_root", "brent", "newton_safeguarded"]

_GOLDEN_EXPANSION = 1.6
_DEFAULT_XTOL = 1e-14
_DEFAULT_MAX_ITER = 200


class SolverFailure(RuntimeError):  # noqa: N818 - reads as `except SolverFailure`
    """Raised when a root finder cannot converge, naming the interval it searched."""


@dataclass(frozen=True, slots=True)
class _Bracket:
    lower: float
    upper: float
    f_lower: float
    f_upper: float


def bracket_root(
    f: Callable[[float], float],
    guess: float,
    *,
    lower_bound: float,
    upper_bound: float,
    initial_width: float,
    max_expansions: int,
) -> tuple[float, float]:
    """Expand an interval around ``guess`` until it brackets a sign change.

    The interval grows geometrically by the golden ratio in whichever direction still
    shares a sign with ``guess``, and is clipped to ``[lower_bound, upper_bound]``.

    Parameters
    ----------
    f
        The function whose root is sought.
    guess
        Starting point, typically an analytic approximation.
    lower_bound, upper_bound
        Hard limits beyond which the search will not go. For a yield solve these encode
        what is economically meaningful, e.g. ``-0.5`` to ``5.0``.
    initial_width
        Half-width of the first trial interval.
    max_expansions
        Maximum number of geometric expansions before giving up.

    Returns
    -------
    tuple[float, float]
        A pair ``(a, b)`` with ``f(a)`` and ``f(b)`` of opposite sign.

    Raises
    ------
    SolverFailure
        If no sign change is found within the bounds.

    References
    ----------
    .. [1] Press, W. H. et al., *Numerical Recipes*, 3rd ed., Section 9.1 (``zbrac``).
    """
    if not lower_bound < upper_bound:
        msg = f"invalid search bounds: lower_bound {lower_bound} >= upper_bound {upper_bound}"
        raise ValueError(msg)
    a = max(lower_bound, guess - initial_width)
    b = min(upper_bound, guess + initial_width)
    fa, fb = f(a), f(b)
    for _ in range(max_expansions):
        if fa == 0.0:
            return a, a
        if fb == 0.0:
            return b, b
        if fa * fb < 0.0:
            return a, b
        width = (b - a) * _GOLDEN_EXPANSION
        if abs(fa) < abs(fb) and a > lower_bound:
            a = max(lower_bound, b - width)
            fa = f(a)
        elif b < upper_bound:
            b = min(upper_bound, a + width)
            fb = f(b)
        else:
            a = max(lower_bound, b - width)
            fa = f(a)
        if a <= lower_bound and b >= upper_bound:
            break
    msg = (
        f"no sign change for the objective on [{lower_bound}, {upper_bound}] "
        f"(f({a}) = {fa}, f({b}) = {fb}); the target is unattainable for any value in "
        f"that range"
    )
    raise SolverFailure(msg)


def brent(  # noqa: C901, PLR0912 - Brent's method is one algorithm; splitting
    # its interpolation/bisection branches across helpers would obscure the invariant
    # that the root stays bracketed at every step.
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    xtol: float = _DEFAULT_XTOL,
    max_iter: int = _DEFAULT_MAX_ITER,
) -> float:
    """Find a root of ``f`` in ``[a, b]`` by Brent's method.

    Combines inverse quadratic interpolation, the secant method, and bisection, keeping
    the root bracketed at all times. Superlinear on smooth functions and never worse
    than bisection.

    Parameters
    ----------
    f
        Continuous function with ``f(a)`` and ``f(b)`` of opposite sign.
    a, b
        Bracket endpoints.
    xtol
        Absolute tolerance on the root.
    max_iter
        Iteration cap.

    Raises
    ------
    ValueError
        If ``[a, b]`` does not bracket a sign change.
    SolverFailure
        If the iteration cap is reached.

    References
    ----------
    .. [1] Brent, R. P., *Algorithms for Minimization without Derivatives*, Ch. 4.
    """
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        msg = f"interval [{a}, {b}] does not bracket a root: f(a) = {fa}, f(b) = {fb}"
        raise ValueError(msg)
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc = a, fa
    d = e = b - a
    for _ in range(max_iter):
        if fb * fc > 0.0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * _DEFAULT_XTOL * abs(b) + 0.5 * xtol
        midpoint = 0.5 * (c - b)
        if abs(midpoint) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * midpoint * s
                q = 1.0 - s
            else:
                q0 = fa / fc
                r = fb / fc
                p = s * (2.0 * midpoint * q0 * (q0 - r) - (b - a) * (r - 1.0))
                q = (q0 - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * midpoint * q - abs(tol * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = e = midpoint
        else:
            d = e = midpoint
        a, fa = b, fb
        b += d if abs(d) > tol else (tol if midpoint > 0.0 else -tol)
        fb = f(b)
    msg = f"Brent did not converge in {max_iter} iterations on [{a}, {b}]"
    raise SolverFailure(msg)


def newton_safeguarded(
    f: Callable[[float], float],
    fprime: Callable[[float], float],
    guess: float,
    a: float,
    b: float,
    *,
    xtol: float = _DEFAULT_XTOL,
    max_iter: int = _DEFAULT_MAX_ITER,
) -> float:
    """Find a root of ``f`` in ``[a, b]``, taking Newton steps where they stay bracketed.

    This is the warm-started path used for price-to-yield: the analytic approximation
    supplies ``guess``, the analytic derivative supplies ``fprime``, and the bracket
    guarantees the solve cannot run away on a deeply discounted or negative-yielding
    bond. A Newton step that leaves the bracket or fails to halve the step size is
    replaced by a bisection step.

    Parameters
    ----------
    f, fprime
        The objective and its exact first derivative.
    guess
        Starting point; clipped into the bracket if outside.
    a, b
        Bracket endpoints, which must straddle the root.
    xtol
        Absolute tolerance on the root.
    max_iter
        Iteration cap.

    Raises
    ------
    ValueError
        If ``[a, b]`` does not bracket a sign change.
    SolverFailure
        If the iteration cap is reached.

    References
    ----------
    .. [1] Press, W. H. et al., *Numerical Recipes*, 3rd ed., Section 9.4 (``rtsafe``).
    """
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        msg = f"interval [{a}, {b}] does not bracket a root: f(a) = {fa}, f(b) = {fb}"
        raise ValueError(msg)
    low, high = (a, b) if fa < 0.0 else (b, a)
    x = min(max(guess, min(a, b)), max(a, b))
    step_previous = abs(b - a)
    step = step_previous
    fx = f(x)
    dfx = fprime(x)
    for _ in range(max_iter):
        newton_out_of_range = ((x - high) * dfx - fx) * ((x - low) * dfx - fx) > 0.0
        too_slow = abs(2.0 * fx) > abs(step_previous * dfx)
        step_previous = step
        if newton_out_of_range or too_slow or dfx == 0.0:
            step = 0.5 * (high - low)
            x = low + step
        else:
            step = fx / dfx
            x -= step
        if abs(step) < xtol:
            return x
        fx = f(x)
        dfx = fprime(x)
        if fx < 0.0:
            low = x
        else:
            high = x
    msg = f"safeguarded Newton did not converge in {max_iter} iterations on [{a}, {b}]"
    raise SolverFailure(msg)
