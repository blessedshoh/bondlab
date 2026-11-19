r"""Hull-White one-factor short rate model.

.. math::
    dr(t) = \left(\theta(t) - a\,r(t)\right)dt + \sigma\,dW(t)

The drift term :math:`\theta(t)` is not a free parameter: it is whatever makes the
model reproduce today's discount curve exactly,

.. math::
    \theta(t) = \frac{\partial f(0,t)}{\partial t} + a\,f(0,t)
                + \frac{\sigma^2}{2a}\left(1 - e^{-2at}\right)

where :math:`f(0,t)` is today's instantaneous forward. That closed form is provided
here for inspection, but the lattice in :mod:`bondlab.models.trinomial` does **not** use
it: it fits the displacement numerically from Arrow-Debreu prices, which reproduces the
curve to machine precision on the discretised grid rather than to the accuracy of a
numerical derivative of the forward curve. The two agree in the continuum limit.

Only :math:`a` and :math:`\sigma` are genuinely free, and both must be supplied
explicitly.

References
----------
.. [1] Hull, J. and White, A. (1990), "Pricing Interest-Rate-Derivative Securities",
   *Review of Financial Studies* 3(4), 573-592.
.. [2] Hull, J., *Options, Futures, and Other Derivatives*, 11th ed., Ch. 32.
.. [3] Brigo, D. and Mercurio, F., *Interest Rate Models: Theory and Practice*, 2nd ed.,
   Section 3.3.
.. [4] Andersen, L. and Piterbarg, V., *Interest Rate Modeling*, Vol. 2, Ch. 10.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from bondlab.conventions.quoting import Compounding
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.time.frequency import Frequency

__all__ = ["HullWhite1F"]

_MIN_MEAN_REVERSION = 1e-8


@dataclass(frozen=True, slots=True)
class HullWhite1F:
    r"""Hull-White 1F parameters bound to a discount curve.

    Attributes
    ----------
    curve
        Today's discount curve. The model is calibrated to reproduce it exactly.
    mean_reversion
        :math:`a`, the speed at which the short rate is pulled back. Must be positive;
        the model degenerates to Ho-Lee at :math:`a \to 0` and the formulas below
        divide by :math:`a`.
    volatility
        :math:`\sigma`, the absolute (normal) volatility of the short rate, in decimal
        per :math:`\sqrt{\text{year}}`. A value of ``0.01`` means 100 basis points.
    """

    curve: DiscountCurve
    mean_reversion: float
    volatility: float

    def __post_init__(self) -> None:
        """Reject parameter values for which the model is not defined."""
        if self.mean_reversion <= _MIN_MEAN_REVERSION:
            msg = (
                f"mean_reversion must exceed {_MIN_MEAN_REVERSION}; received "
                f"{self.mean_reversion}. Hull-White formulas divide by a, and the a -> 0 "
                f"limit is the Ho-Lee model, which is not what this class implements"
            )
            raise ValueError(msg)
        if self.volatility < 0.0:
            msg = f"volatility must be non-negative; received {self.volatility}"
            raise ValueError(msg)

    def b(self, t: float, maturity: float) -> float:
        r"""Return :math:`B(t,T) = \left(1 - e^{-a(T-t)}\right)/a`.

        The factor loading of the short rate on the log bond price; also the duration of
        a zero-coupon bond under the model.

        References
        ----------
        .. [1] Hull, J., *Options, Futures, and Other Derivatives*, 11th ed., Ch. 32.
        """
        a = self.mean_reversion
        return float((1.0 - np.exp(-a * (maturity - t))) / a)

    def instantaneous_forward(self, t: float, *, bump: float = 1.0 / 365.0) -> float:
        """Return today's instantaneous forward :math:`f(0,t)`, by a one-day difference.

        Labelled as a finite difference because it is one: the interpolation schemes are
        at most :math:`C^1` in the forward, so no exact instantaneous forward exists
        independent of the scheme.
        """
        reference = self.curve.reference_date
        start = reference + timedelta(days=round(t * 365.0))
        end = start + timedelta(days=max(round(bump * 365.0), 1))
        if start <= reference:
            start = reference + timedelta(days=1)
            end = start + timedelta(days=1)
        return self.curve.forward_rate(
            start, end, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
        )

    def theta(self, t: float, *, bump: float = 1.0 / 365.0) -> float:
        r"""Return the drift function :math:`\theta(t)` fitted to the input curve.

        .. math::
            \theta(t) = \frac{\partial f(0,t)}{\partial t} + a f(0,t)
                        + \frac{\sigma^2}{2a}\left(1 - e^{-2at}\right)

        Provided for inspection and for analytic work. The lattice does not consume it —
        see the module docstring for why.

        References
        ----------
        .. [1] Hull, J. and White, A. (1990), *Review of Financial Studies* 3(4).
        .. [2] Brigo, D. and Mercurio, F., *Interest Rate Models*, 2nd ed., Section 3.3.
        """
        a = self.mean_reversion
        sigma = self.volatility
        f_now = self.instantaneous_forward(t, bump=bump)
        f_next = self.instantaneous_forward(t + bump, bump=bump)
        df_dt = (f_next - f_now) / bump
        return float(df_dt + a * f_now + sigma**2 * (1.0 - np.exp(-2.0 * a * t)) / (2.0 * a))

    def zero_bond_price(self, t: float, maturity: float, short_rate: float) -> float:
        r"""Return the model price at time ``t`` of a zero maturing at ``maturity``.

        .. math::
            P(t,T) = A(t,T)\,e^{-B(t,T)r(t)},
            \qquad
            A(t,T) = \frac{P(0,T)}{P(0,t)}
                \exp\!\left(B(t,T)f(0,t)
                - \frac{\sigma^2}{4a}B(t,T)^2\left(1-e^{-2at}\right)\right)

        Used to cross-check the lattice: at :math:`t = 0` and :math:`r(0) = f(0,0)` this
        must return the curve's own discount factor.

        References
        ----------
        .. [1] Hull, J., *Options, Futures, and Other Derivatives*, 11th ed., Ch. 32.
        .. [2] Brigo, D. and Mercurio, F., *Interest Rate Models*, 2nd ed., Section 3.3.
        """
        if maturity < t:
            msg = f"maturity {maturity} precedes valuation time {t}"
            raise ValueError(msg)
        a = self.mean_reversion
        sigma = self.volatility
        b = self.b(t, maturity)
        p_t = self._curve_discount(t)
        p_maturity = self._curve_discount(maturity)
        f_0t = self.instantaneous_forward(t) if t > 0.0 else self.instantaneous_forward(1e-6)
        log_a = (
            np.log(p_maturity / p_t)
            + b * f_0t
            - sigma**2 / (4.0 * a) * b**2 * (1.0 - np.exp(-2.0 * a * t))
        )
        return float(np.exp(log_a - b * short_rate))

    def _curve_discount(self, t: float) -> float:
        if t <= 0.0:
            return 1.0
        reference = self.curve.reference_date
        return self.curve.df(reference + timedelta(days=round(t * 365.0)))

    def stationary_variance(self, dt: float) -> float:
        r"""Return the conditional variance of the state over a step of length ``dt``.

        .. math::
            V(\Delta t) = \frac{\sigma^2}{2a}\left(1 - e^{-2a\Delta t}\right)

        This is the quantity the trinomial lattice matches exactly at every step, and it
        is why the lattice's space step must vary with the time step.

        References
        ----------
        .. [1] Hull, J., *Options, Futures, and Other Derivatives*, 11th ed., Ch. 32.
        """
        a = self.mean_reversion
        return float(self.volatility**2 * (1.0 - np.exp(-2.0 * a * dt)) / (2.0 * a))
