r"""The Nelson-Siegel parametric curve, as published by the Central Bank of Uzbekistan.

Most of this library builds curves by **bootstrapping**: one instrument, one pillar, an
exact refit. The CBU does not. It publishes a four-parameter *smoothed* curve fitted to
whatever traded recently, and publishes the parameters themselves "for enhancing the
transparency and replicability of the estimation". This module is that curve, so a UZS
position can be valued on the official published parameters rather than on a private
refit of the same auctions.

The functional form, from Resolution No. 26/1 of 25 July 2024, paragraph 5:

.. math::
    f(\tau) = \beta_0 + \beta_1 e^{-\lambda\tau} + \beta_2\,\lambda\tau\,e^{-\lambda\tau}

    y(\tau) = \beta_0
        + \beta_1\frac{1 - e^{-\lambda\tau}}{\lambda\tau}
        + \beta_2\left(\frac{1 - e^{-\lambda\tau}}{\lambda\tau} - e^{-\lambda\tau}\right)

    D(\tau) = \exp\left(-\tau\, y(\tau)\right)

with :math:`\beta_0` the long-run level, :math:`\beta_1` the slope, :math:`\beta_2` the
curvature and :math:`\lambda` the decay factor. The zero curve is the average of the
instantaneous forward over :math:`[0, \tau]`, and the two forms above are exactly
consistent: integrating :math:`f` and dividing by :math:`\tau` reproduces :math:`y`
term by term.

Two things about the published document are worth stating plainly rather than
quietly working around.

**The decay parameter is written two different ways.** Paragraph 5(a) writes the forward
with :math:`e^{-\tau/\lambda}` — :math:`\lambda` as a time scale in years — while 5(c)
writes the zero curve with :math:`e^{-\lambda\tau}` — :math:`\lambda` as a decay rate
per year. These are reciprocals of each other and cannot both be right for the same
published number. This module implements the **Diebold-Li** form of 5(c), because that
is the paper the methodology cites and the form in which its dynamic model is stated.
:meth:`NelsonSiegel.with_time_scale` builds the same curve from the reciprocal
convention if the published parameters turn out to follow 5(a).

**The forward-rate identity in paragraph 4(a) is a typo.** It prints
:math:`F(\tau) = -y'(\tau)/y(\tau)`, which is not dimensionally a rate and does not
follow from :math:`D(\tau) = e^{-\tau y(\tau)}`. The relation that does follow, and the
one implemented here, is

.. math::
    f(\tau) = -\frac{\partial \ln D(\tau)}{\partial \tau} = y(\tau) + \tau\,y'(\tau)

which the analytic forward above satisfies identically. The test suite checks that.

References
----------
.. [1] Central Bank of the Republic of Uzbekistan, *The methodology for estimating and
   publishing the yield curve of government securities*, Annex to Resolution No. 26/1
   of 25 July 2024, paragraphs 4-5.
.. [2] Nelson, C. R. and Siegel, A. F. (1987), "Parsimonious Modeling of Yield Curves",
   *Journal of Business* 60(4), 473-489.
.. [3] Diebold, F. X. and Li, C. (2006), "Forecasting the term structure of government
   bond yields", *Journal of Econometrics* 130(2), 337-364.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from bondlab.conventions.quoting import Compounding
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.curves.interpolation import InterpolationScheme, MonotoneConvex
from bondlab.time.daycount import Act365Fixed, DayCount

__all__ = ["NelsonSiegel"]

_MIN_TIME = 1e-10
_QUADRATURE_NODES = 512


@dataclass(frozen=True, slots=True)
class NelsonSiegel:
    r"""A Nelson-Siegel curve in the Diebold-Li parameterisation.

    Attributes
    ----------
    beta0
        Long-run level of interest rates. The curve tends to this as
        :math:`\tau \to \infty`.
    beta1
        Slope. The short end is :math:`\beta_0 + \beta_1`, so a negative
        :math:`\beta_1` gives an upward-sloping curve.
    beta2
        Curvature; loads on medium maturities and vanishes at both ends.
    decay
        :math:`\lambda`, the decay factor **as a rate per year**. The curvature loading
        peaks near :math:`\tau \approx 1.79/\lambda`.

    Notes
    -----
    Rates are **continuously compounded**, matching the methodology's
    :math:`D(\tau) = \exp(-\tau y(\tau))`. Converting them to a semiannual bond basis is
    :meth:`~bondlab.curves.discount_curve.DiscountCurve.zero_rate`'s job — the two are
    different numbers for the same curve and this library never silently conflates them.
    """

    beta0: float
    beta1: float
    beta2: float
    decay: float

    def __post_init__(self) -> None:
        """Reject a non-positive decay factor, for which the loadings are undefined."""
        if self.decay <= 0.0:
            msg = (
                f"decay (lambda) must be positive; received {self.decay}. If the "
                f"published parameter is a time scale in years rather than a rate, use "
                f"NelsonSiegel.with_time_scale to convert it"
            )
            raise ValueError(msg)

    @classmethod
    def with_time_scale(
        cls, *, beta0: float, beta1: float, beta2: float, time_scale: float
    ) -> NelsonSiegel:
        r"""Build from the reciprocal parameterisation, where :math:`\lambda` is in years.

        Paragraph 5(a) of the CBU methodology writes the forward curve with
        :math:`e^{-\tau/\lambda}`. If the published parameter set follows that form, its
        :math:`\lambda` is a time scale and must be inverted to give the decay rate this
        class stores.

        Raises
        ------
        ValueError
            If ``time_scale`` is not positive.
        """
        if time_scale <= 0.0:
            msg = f"time_scale must be positive; received {time_scale}"
            raise ValueError(msg)
        return cls(beta0=beta0, beta1=beta1, beta2=beta2, decay=1.0 / time_scale)

    @property
    def time_scale(self) -> float:
        r"""Return :math:`1/\lambda`, the decay expressed as a time scale in years."""
        return 1.0 / self.decay

    @property
    def short_rate(self) -> float:
        r"""Return the limiting short rate :math:`y(0^+) = \beta_0 + \beta_1`."""
        return self.beta0 + self.beta1

    @property
    def curvature_peak_years(self) -> float:
        r"""Return the maturity at which the curvature loading is largest.

        The loading :math:`(1-e^{-\lambda\tau})/(\lambda\tau) - e^{-\lambda\tau}` peaks
        at :math:`\lambda\tau \approx 1.7935`, so this is where :math:`\beta_2` has most
        of its effect — the natural place to look when a published curve changes shape.
        """
        return 1.7935 / self.decay

    # -- the curve ----------------------------------------------------------

    def zero_rates(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""Return continuously compounded zero rates at ``times`` (in years).

        .. math::
            y(\tau) = \beta_0
                + \beta_1\frac{1 - e^{-\lambda\tau}}{\lambda\tau}
                + \beta_2\left(\frac{1 - e^{-\lambda\tau}}{\lambda\tau}
                               - e^{-\lambda\tau}\right)

        At :math:`\tau \to 0` the slope loading tends to 1 and the curvature loading to
        0, giving :math:`\beta_0 + \beta_1`; the limit is taken explicitly rather than
        left to divide by zero.

        References
        ----------
        .. [1] Diebold, F. X. and Li, C. (2006), *Journal of Econometrics* 130(2).
        """
        t = np.asarray(times, dtype=np.float64)
        scaled = self.decay * np.maximum(t, _MIN_TIME)
        decayed = np.exp(-scaled)
        slope_loading = (1.0 - decayed) / scaled
        curvature_loading = slope_loading - decayed
        rates = self.beta0 + self.beta1 * slope_loading + self.beta2 * curvature_loading
        return np.where(t <= _MIN_TIME, self.short_rate, rates)

    def zero_rate(self, t: float) -> float:
        """Return the continuously compounded zero rate at ``t`` years."""
        return float(self.zero_rates(np.asarray([t], dtype=np.float64))[0])

    def instantaneous_forwards(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""Return instantaneous forward rates at ``times``.

        .. math::
            f(\tau) = \beta_0 + \beta_1 e^{-\lambda\tau}
                    + \beta_2\,\lambda\tau\,e^{-\lambda\tau}

        Exact, not a finite difference: this is the function the zero curve is the
        average of, so :math:`y(\tau) = \frac{1}{\tau}\int_0^\tau f(u)\,du` holds
        identically rather than approximately.
        """
        t = np.asarray(times, dtype=np.float64)
        scaled = self.decay * t
        decayed = np.exp(-scaled)
        return self.beta0 + self.beta1 * decayed + self.beta2 * scaled * decayed

    def instantaneous_forward(self, t: float) -> float:
        """Return the instantaneous forward rate at ``t`` years."""
        return float(self.instantaneous_forwards(np.asarray([t], dtype=np.float64))[0])

    def discount_factors(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""Return :math:`D(\tau) = \exp(-\tau\,y(\tau))`."""
        t = np.asarray(times, dtype=np.float64)
        return np.exp(-t * self.zero_rates(t))

    def discount_factor(self, t: float) -> float:
        """Return the discount factor to ``t`` years."""
        return float(self.discount_factors(np.asarray([t], dtype=np.float64))[0])

    def par_yield(self, t: float) -> float:
        r"""Return the continuously compounded par yield to ``t`` years.

        .. math::
            \mathrm{Par}(\tau) = \frac{1 - D(\tau)}{\int_0^\tau D(u)\,du}

        The denominator is evaluated by Gauss-Legendre quadrature on a fixed node set;
        :math:`D` is smooth and monotone here, so a modest number of nodes is exact to
        machine precision and the result is deterministic — which an adaptive routine
        would not be.

        Raises
        ------
        ValueError
            If ``t`` is not positive, where the ratio is 0/0.

        References
        ----------
        .. [1] CBU methodology, Annex to Resolution No. 26/1, paragraph 4(d).
        """
        if t <= 0.0:
            msg = f"a par yield is undefined at t = {t}; the ratio is 0/0 at zero maturity"
            raise ValueError(msg)
        nodes, weights = np.polynomial.legendre.leggauss(_QUADRATURE_NODES)
        # Map the [-1, 1] Gauss-Legendre nodes onto [0, t].
        midpoint = 0.5 * t
        annuity = midpoint * float(np.dot(weights, self.discount_factors(midpoint * (nodes + 1.0))))
        return float((1.0 - self.discount_factor(t)) / annuity)

    # -- interoperability ---------------------------------------------------

    def to_discount_curve(
        self,
        *,
        reference_date: date,
        pillar_dates: Sequence[date],
        day_count: DayCount | None = None,
        scheme: InterpolationScheme | None = None,
    ) -> DiscountCurve:
        """Sample the parametric curve onto pillars and return a :class:`DiscountCurve`.

        This is the bridge to the rest of the library: once sampled, the curve prices
        bonds, solves Z-spreads and feeds the Hull-White lattice like any other.

        Sampling is lossy by construction — the parametric curve is smooth everywhere,
        the sampled one is only exact at its pillars. Pass enough pillars to cover the
        curvature (the default is one per year to 10 and then wider), and remember that
        :meth:`zero_rate` on the returned curve is an interpolation of this one, not
        this one.

        Parameters
        ----------
        reference_date
            Curve date.
        pillar_dates
            Where to sample. Must be strictly increasing and after ``reference_date``.
        day_count
            Time measure. ACT/365F if omitted, matching the tenor-in-days convention of
            the Uzbek market.
        scheme
            Interpolation between pillars. Monotone convex if omitted, which preserves
            the positivity of the forwards that Nelson-Siegel produces.
        """
        measure = day_count if day_count is not None else Act365Fixed()
        times = np.asarray(
            [measure.year_fraction(reference_date, d, None) for d in pillar_dates],
            dtype=np.float64,
        )
        return DiscountCurve.from_discount_factors(
            reference_date=reference_date,
            pillar_dates=tuple(pillar_dates),
            discount_factors=[float(v) for v in self.discount_factors(times)],
            day_count=measure,
            scheme=scheme if scheme is not None else MonotoneConvex(),
        )

    def describe(self) -> tuple[tuple[str, str], ...]:
        """Return the parameters as label/value pairs, for printing beside a publication."""
        return (
            ("beta0 (long-run level)", f"{self.beta0 * 100:.4f}%"),
            ("beta1 (slope)", f"{self.beta1 * 100:.4f}%"),
            ("beta2 (curvature)", f"{self.beta2 * 100:.4f}%"),
            ("lambda (decay rate)", f"{self.decay:.6f} /year"),
            ("1/lambda (time scale)", f"{self.time_scale:.4f} years"),
            ("short rate b0 + b1", f"{self.short_rate * 100:.4f}%"),
            ("curvature peak", f"{self.curvature_peak_years:.2f} years"),
        )

    # -- fitting ------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        times: Sequence[float],
        zero_rates: Sequence[float],
        *,
        weights: Sequence[float] | None = None,
        decay: float | None = None,
    ) -> NelsonSiegel:
        r"""Fit the curve to observed continuously compounded zero rates.

        With ``decay`` supplied the three betas enter linearly and the fit is a weighted
        linear least squares — one solve, no starting values, no local minima. With
        ``decay`` free the problem is nonlinear in that one parameter and is solved by
        Levenberg-Marquardt over all four.

        Fixing :math:`\lambda` is the more common practice for a *published* curve
        precisely because it makes the result reproducible from the data alone; the CBU
        publishes its parameters rather than its objective function, so this module does
        not claim to reproduce their fit — it provides the same functional form.

        Parameters
        ----------
        times
            Maturities in years. Must be positive.
        zero_rates
            Continuously compounded zero rates as decimals, aligned with ``times``.
        weights
            Optional per-observation weights. The methodology mentions "a weighting
            system" without specifying it, so this is exposed rather than guessed.
        decay
            Fix :math:`\lambda` at this value, or ``None`` to estimate it.

        Raises
        ------
        ValueError
            If the inputs are misaligned, empty, or contain a non-positive maturity.

        References
        ----------
        .. [1] Nelson, C. R. and Siegel, A. F. (1987), *Journal of Business* 60(4).
        """
        t = np.asarray(times, dtype=np.float64)
        y = np.asarray(zero_rates, dtype=np.float64)
        if t.shape != y.shape:
            msg = f"times has shape {t.shape} but zero_rates has shape {y.shape}"
            raise ValueError(msg)
        if t.size == 0:
            msg = "at least one observation is required to fit a curve; received none"
            raise ValueError(msg)
        if bool(np.any(t <= 0.0)):
            msg = f"every maturity must be positive; received {t.tolist()}"
            raise ValueError(msg)

        root_weights = (
            np.sqrt(np.asarray(weights, dtype=np.float64))
            if weights is not None
            else np.ones_like(t)
        )
        if root_weights.shape != t.shape:
            msg = f"weights has shape {root_weights.shape} but times has shape {t.shape}"
            raise ValueError(msg)

        if decay is not None:
            betas = cls._solve_betas(t, y, root_weights, decay)
            return cls(beta0=betas[0], beta1=betas[1], beta2=betas[2], decay=decay)

        def residuals(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
            candidate = cls(
                beta0=float(parameters[0]),
                beta1=float(parameters[1]),
                beta2=float(parameters[2]),
                decay=float(parameters[3]),
            )
            return root_weights * (candidate.zero_rates(t) - y)

        # A decay of 0.6 places the curvature peak near three years, which is the middle
        # of the maturities Uzbek auctions actually cover.
        start_decay = 0.6
        start_betas = cls._solve_betas(t, y, root_weights, start_decay)
        solution = least_squares(
            residuals,
            x0=np.array([*start_betas, start_decay], dtype=np.float64),
            bounds=(
                np.array([-1.0, -1.0, -1.0, 1e-3]),
                np.array([1.0, 1.0, 1.0, 10.0]),
            ),
            xtol=1e-14,
            ftol=1e-14,
        )
        fitted = np.asarray(solution.x, dtype=np.float64)
        return cls(
            beta0=float(fitted[0]),
            beta1=float(fitted[1]),
            beta2=float(fitted[2]),
            decay=float(fitted[3]),
        )

    @staticmethod
    def _solve_betas(
        t: NDArray[np.float64],
        y: NDArray[np.float64],
        root_weights: NDArray[np.float64],
        decay: float,
    ) -> tuple[float, float, float]:
        """Return the betas minimising weighted squared error at a fixed decay."""
        scaled = decay * t
        decayed = np.exp(-scaled)
        slope = (1.0 - decayed) / scaled
        design = np.column_stack((np.ones_like(t), slope, slope - decayed))
        weighted_design = design * root_weights[:, None]
        betas, *_ = np.linalg.lstsq(weighted_design, y * root_weights, rcond=None)
        return float(betas[0]), float(betas[1]), float(betas[2])


def uz_curve_compounding() -> Compounding:
    """Return the compounding the CBU quotes its curve on: continuous.

    Stated as a function rather than folded into a call site because the whole point of
    Invariant 3 is that a rate travels with its convention.

    References
    ----------
    .. [1] CBU methodology, Annex to Resolution No. 26/1, paragraph 2: rates "are
       converted into zero coupon continuous compounding".
    """
    return Compounding.CONTINUOUS
