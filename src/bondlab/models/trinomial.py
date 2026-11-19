r"""Hull-White trinomial lattice.

The lattice is built in the two stages Hull and White describe. Stage one builds a
zero-mean tree for the auxiliary process :math:`x` with :math:`dx = -a x\,dt +
\sigma\,dW`; stage two displaces each time slice by a constant :math:`\alpha_m`
solved from Arrow-Debreu prices so that the tree reproduces today's discount curve.

Two implementation choices differ from the textbook presentation, and both are
deliberate.

**Branching is chosen by rounding, not by a hard-coded switch.** For each node the
descendant's centre index is :math:`k = \mathrm{round}(M/\Delta x)` where :math:`M` is
the conditional mean. With the space step set to :math:`\Delta x = \sqrt{3V}`, that
rounding guarantees :math:`|e| \le \Delta x/2` and hence

.. math::
    p_d = \tfrac12\left[\tfrac13 + u^2 - u\right] \ge \tfrac{1}{24} > 0,
    \qquad u = e/\Delta x \in [-\tfrac12, \tfrac12]

so every probability is positive automatically. Hull's explicit upper and lower
branching switch *emerges* from this rule rather than being imposed: once :math:`j` is
large enough that mean reversion pulls the conditional mean down by more than half a
node, the centre branch moves down on its own. The tree stops widening by itself, with
no ``j_max`` constant to tune.

**The time grid is not uniform.** It is the union of every cashflow and exercise date
with a filler grid, so coupon and call dates land exactly on lattice slices. A uniform
grid would force those dates to be snapped to a neighbouring slice, and a Bermudan call
valued a few days early is simply the wrong option. Varying :math:`\Delta t` requires
:math:`\Delta x` to vary with it, which the rounding construction handles and a
fixed-step construction does not.

The calibration test that matters: for every slice :math:`n`, the sum of the
Arrow-Debreu prices equals the input curve's discount factor to :math:`t_n`. That holds
to machine precision by construction, and the test suite asserts it to 1e-8.

References
----------
.. [1] Hull, J. and White, A. (1994), "Numerical Procedures for Implementing Term
   Structure Models I: Single-Factor Models", *Journal of Derivatives* 2(1), 7-16.
.. [2] Hull, J., *Options, Futures, and Other Derivatives*, 11th ed., Ch. 32.
.. [3] Brigo, D. and Mercurio, F., *Interest Rate Models*, 2nd ed., Section 3.3.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from numpy.typing import NDArray

from bondlab.models.hull_white import HullWhite1F

__all__ = ["TrinomialLattice", "build_time_grid"]


def build_time_grid(
    reference_date: date,
    event_dates: Sequence[date],
    maturity_date: date,
    steps_per_year: int,
) -> tuple[tuple[date, ...], NDArray[np.float64]]:
    """Return lattice dates and times covering every event date exactly.

    The grid is the union of ``event_dates`` (coupon and exercise dates) with a uniform
    filler at ``steps_per_year``, so no event has to be snapped to a neighbouring slice.
    Grid points are whole-day offsets, which makes it impossible for two slices to
    collapse onto the same calendar date. Times are ACT/365F years from
    ``reference_date`` — a model time measure, not a pricing convention.

    Parameters
    ----------
    reference_date
        Lattice root; ``times[0] == 0``.
    event_dates
        Dates that must appear on the grid. Dates on or before ``reference_date`` and
        after ``maturity_date`` are ignored.
    maturity_date
        Final slice.
    steps_per_year
        Density of the filler grid. Must be positive.

    Raises
    ------
    ValueError
        If ``steps_per_year`` is not positive, or ``maturity_date`` does not follow
        ``reference_date``.
    """
    if steps_per_year <= 0:
        msg = f"steps_per_year must be positive; received {steps_per_year}"
        raise ValueError(msg)
    if maturity_date <= reference_date:
        msg = f"maturity {maturity_date} does not follow reference date {reference_date}"
        raise ValueError(msg)

    horizon_days = (maturity_date - reference_date).days
    step_count = max(round(horizon_days / 365.0 * steps_per_year), 1)
    nominal_step = horizon_days / step_count

    # Event dates are mandatory and go in first.
    required = {0, horizon_days}
    required |= {
        (d - reference_date).days for d in event_dates if reference_date < d <= maturity_date
    }
    offsets = set(required)

    # Filler points are optional, so drop any that would sit almost on top of an event.
    # A grid mixing 30-day steps with 1-day steps is not wrong -- the construction handles
    # a varying step correctly -- but the space step shrinks with sqrt(dt), so one stray
    # one-day slice rescales the node index and inflates the whole tree's width for
    # nothing.
    min_gap = max(round(0.4 * nominal_step), 1)
    for i in range(step_count + 1):
        candidate = round(i * horizon_days / step_count)
        if all(abs(candidate - kept) >= min_gap for kept in required):
            offsets.add(candidate)

    ordered = sorted(offsets)
    dates = tuple(reference_date + timedelta(days=offset) for offset in ordered)
    times = np.asarray(ordered, dtype=np.float64) / 365.0
    return dates, times


@dataclass(frozen=True, slots=True)
class TrinomialLattice:
    r"""A calibrated Hull-White trinomial lattice.

    Attributes
    ----------
    model
        The Hull-White parameters and the curve the lattice is fitted to.
    times
        Slice times in years from the reference date, ``times[0] == 0``.
    dates
        Slice dates, aligned with ``times``.
    space_steps
        :math:`\Delta x` at each slice.
    j_min, j_max
        Inclusive node index range at each slice.
    descendants
        For each slice ``m`` and node, the centre node index at slice ``m+1``.
    probabilities
        For each slice ``m``, a ``(3, n)`` array of up, middle, and down probabilities.
    alpha
        Displacement of each slice, so the short rate at node ``(m, j)`` is
        ``alpha[m] + j * space_steps[m]``.
    arrow_debreu
        Arrow-Debreu (state) prices at each slice. ``sum(arrow_debreu[n])`` is the
        model's discount factor to ``times[n]`` and equals the input curve's.
    """

    model: HullWhite1F
    times: NDArray[np.float64]
    dates: tuple[date, ...]
    space_steps: NDArray[np.float64]
    j_min: tuple[int, ...]
    j_max: tuple[int, ...]
    descendants: tuple[NDArray[np.int64], ...]
    probabilities: tuple[NDArray[np.float64], ...]
    alpha: NDArray[np.float64]
    arrow_debreu: tuple[NDArray[np.float64], ...]

    @property
    def slice_count(self) -> int:
        """Return the number of slices, including the root."""
        return int(self.times.size)

    def node_count(self, level: int) -> int:
        """Return the number of nodes at slice ``level``."""
        return self.j_max[level] - self.j_min[level] + 1

    def short_rates(self, level: int) -> NDArray[np.float64]:
        r"""Return the short rate at every node of slice ``level``.

        .. math::
            r(m, j) = \alpha_m + j\,\Delta x_m
        """
        j = np.arange(self.j_min[level], self.j_max[level] + 1, dtype=np.float64)
        rates: NDArray[np.float64] = self.alpha[level] + j * self.space_steps[level]
        return rates

    def discount_factor(self, level: int) -> float:
        """Return the model's discount factor to ``times[level]``.

        Equal to ``sum(arrow_debreu[level])``. Its agreement with
        ``curve.df(dates[level])`` is the calibration test.
        """
        return float(np.sum(self.arrow_debreu[level]))

    def index_of_date(self, d: date) -> int | None:
        """Return the slice index of ``d``, or ``None`` if it is not a slice date."""
        try:
            return self.dates.index(d)
        except ValueError:
            return None

    @classmethod
    def build(
        cls,
        model: HullWhite1F,
        dates: Sequence[date],
        times: NDArray[np.float64],
    ) -> TrinomialLattice:
        """Build and calibrate the lattice on the given time grid.

        Raises
        ------
        ValueError
            If the grid is not strictly increasing from zero, or its dates and times do
            not align.
        """
        _validate_grid(dates, times)
        geometry = _build_geometry(model, times)
        alpha, arrow_debreu = _calibrate(model, dates, times, geometry)
        return cls(
            model=model,
            times=times,
            dates=tuple(dates),
            space_steps=geometry.space_steps,
            j_min=geometry.j_min,
            j_max=geometry.j_max,
            descendants=geometry.descendants,
            probabilities=geometry.probabilities,
            alpha=alpha,
            arrow_debreu=arrow_debreu,
        )


@dataclass(frozen=True, slots=True)
class _Geometry:
    space_steps: NDArray[np.float64]
    j_min: tuple[int, ...]
    j_max: tuple[int, ...]
    descendants: tuple[NDArray[np.int64], ...]
    probabilities: tuple[NDArray[np.float64], ...]


def _validate_grid(dates: Sequence[date], times: NDArray[np.float64]) -> None:
    if len(dates) != times.size:
        msg = f"grid has {len(dates)} dates but {times.size} times"
        raise ValueError(msg)
    if times.size < 2:  # noqa: PLR2004
        msg = f"a lattice needs at least two slices; received {times.size}"
        raise ValueError(msg)
    if times[0] != 0.0:
        msg = f"the first grid time must be zero (the reference date); received {times[0]}"
        raise ValueError(msg)
    if bool(np.any(np.diff(times) <= 0.0)):
        msg = "grid times must be strictly increasing"
        raise ValueError(msg)


def _build_geometry(model: HullWhite1F, times: NDArray[np.float64]) -> _Geometry:
    """Build the undisplaced tree: node ranges, branching, and probabilities."""
    n_steps = times.size - 1
    a = model.mean_reversion

    variances = np.asarray(
        [model.stationary_variance(float(times[m + 1] - times[m])) for m in range(n_steps)],
        dtype=np.float64,
    )
    space_steps = np.empty(times.size, dtype=np.float64)
    space_steps[0] = np.sqrt(3.0 * variances[0])
    space_steps[1:] = np.sqrt(3.0 * variances)

    j_min = [0]
    j_max = [0]
    descendants: list[NDArray[np.int64]] = []
    probabilities: list[NDArray[np.float64]] = []

    for m in range(n_steps):
        dt = float(times[m + 1] - times[m])
        variance = float(variances[m])
        step_next = float(space_steps[m + 1])
        decay = float(np.exp(-a * dt))
        j = np.arange(j_min[m], j_max[m] + 1, dtype=np.float64)
        mean = j * float(space_steps[m]) * decay
        k: NDArray[np.int64] = np.rint(mean / step_next).astype(np.int64)
        e = mean - k.astype(np.float64) * step_next
        u = e / step_next
        ratio = (variance + e * e) / (step_next * step_next)
        p_up = 0.5 * (ratio + u)
        p_mid = 1.0 - ratio
        p_down = 0.5 * (ratio - u)
        _reject_invalid_probabilities(m, p_up, p_mid, p_down)
        descendants.append(k)
        probabilities.append(np.vstack((p_up, p_mid, p_down)))
        j_min.append(int(k.min()) - 1)
        j_max.append(int(k.max()) + 1)

    return _Geometry(
        space_steps=space_steps,
        j_min=tuple(j_min),
        j_max=tuple(j_max),
        descendants=tuple(descendants),
        probabilities=tuple(probabilities),
    )


def _reject_invalid_probabilities(
    level: int,
    p_up: NDArray[np.float64],
    p_mid: NDArray[np.float64],
    p_down: NDArray[np.float64],
) -> None:
    """Fail loudly rather than produce a silently arbitrageable tree."""
    worst = float(min(p_up.min(), p_mid.min(), p_down.min()))
    if worst < 0.0:
        msg = (
            f"lattice slice {level} produced a negative branching probability "
            f"({worst:.6e}). With space step sqrt(3V) and rounded branching this is "
            f"mathematically impossible, so the model parameters are degenerate: check "
            f"that volatility is positive and the time step is not vanishingly small"
        )
        raise ValueError(msg)


def _calibrate(
    model: HullWhite1F,
    dates: Sequence[date],
    times: NDArray[np.float64],
    geometry: _Geometry,
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]]:
    r"""Solve the slice displacements from Arrow-Debreu prices (Hull-White stage two).

    .. math::
        \alpha_m = \frac{1}{\Delta t_m}
            \ln\frac{\sum_j Q_{m,j}\, e^{-j \Delta x_m \Delta t_m}}{P(0, t_{m+1})}

    Because :math:`\alpha_m` is solved directly from the curve's own discount factor at
    each slice, the lattice reproduces the curve exactly rather than approximately.
    There is no root find and no calibration error to report.
    """
    n_steps = times.size - 1
    curve = model.curve
    alpha = np.zeros(times.size, dtype=np.float64)
    arrow_debreu: list[NDArray[np.float64]] = [np.ones(1, dtype=np.float64)]

    for m in range(n_steps):
        dt = float(times[m + 1] - times[m])
        q = arrow_debreu[m]
        j = np.arange(geometry.j_min[m], geometry.j_max[m] + 1, dtype=np.float64)
        undisplaced = np.exp(-j * float(geometry.space_steps[m]) * dt)
        target = curve.df(dates[m + 1])
        if target <= 0.0:  # pragma: no cover - defensive
            msg = f"curve discount factor to {dates[m + 1]} is {target}, which is not positive"
            raise ValueError(msg)
        alpha[m] = float(np.log(float(np.dot(q, undisplaced)) / target) / dt)

        weighted = q * undisplaced * float(np.exp(-alpha[m] * dt))
        probabilities = geometry.probabilities[m]
        centre = geometry.descendants[m] - geometry.j_min[m + 1]
        q_next = np.zeros(geometry.j_max[m + 1] - geometry.j_min[m + 1] + 1, dtype=np.float64)
        np.add.at(q_next, centre + 1, weighted * probabilities[0])
        np.add.at(q_next, centre, weighted * probabilities[1])
        np.add.at(q_next, centre - 1, weighted * probabilities[2])
        arrow_debreu.append(q_next)

    alpha[n_steps] = alpha[n_steps - 1]
    return alpha, tuple(arrow_debreu)
