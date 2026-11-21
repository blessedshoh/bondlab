r"""Curve factors: principal components of daily par-yield changes, and what they mean for a bond.

Almost all of the day-to-day movement of the Treasury curve is three shapes: a **level**
shift, a change of **slope**, and a change of **curvature** (Litterman and Scheinkman,
1991). This module finds those shapes in a window of stored par yields and turns them
into risk numbers for one bond.

The method, in the order a reader would derive it on a whiteboard:

1. **Changes.** With yields :math:`Y` (``n`` days by ``m`` tenors, decimals), the daily
   changes in basis points are :math:`\Delta Y = 10^4 (Y_t - Y_{t-1})`, an
   :math:`N \times m` matrix with :math:`N = n - 1`. A change across a weekend or holiday
   is one observation.
2. **Covariance.** Centre each column, :math:`X = \Delta Y - \bar{\Delta Y}`, and take the
   sample covariance :math:`S = X^\top X / (N - 1)` in bp².
3. **Eigen-decomposition.** :math:`S = V \Lambda V^\top` with
   :math:`\lambda_1 \ge \dots \ge \lambda_m`. Column :math:`v_k` is factor :math:`k`'s
   loading on each tenor (a unit vector), :math:`\lambda_k / \sum \lambda` its share of the
   variance, and a one-standard-deviation daily move of factor :math:`k` shifts the curve
   by :math:`\sqrt{\lambda_k}\, v_k` bp.
4. **Signs.** An eigenvector's sign is arbitrary, so the first three are fixed to read
   naturally: level loadings sum to a positive number (yields up), the slope loading is
   higher at the longest tenor than at the shortest (steepener), and the curvature loading
   at the middle tenor is above the average of the two ends (belly up).
5. **Paths.** Day :math:`t`'s move of factor :math:`k` is the *raw* change projected on its
   loading, :math:`\Delta Y_t \cdot v_k`. Their running sum telescopes to
   :math:`(Y_\text{end} - Y_\text{start}) \cdot v_k`, the window's net curve move in factor
   terms. (Centred scores would sum to zero and hide that move.)

References
----------
.. [1] Litterman, R. and Scheinkman, J. (1991), "Common Factors Affecting Bond Returns",
   *Journal of Fixed Income* 1(1), 54-61.
.. [2] Jolliffe, I. T., *Principal Component Analysis*, 2nd ed., Springer, 2002, §1.1
   (definition) and §2.1 (properties; the sign of a component is arbitrary).
.. [3] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Wiley, 2022, the
   chapter on empirical approaches to risk metrics and hedging (principal components).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from bondlab.data.treasury import Tenor, TreasuryDay

MIN_OBSERVATIONS = 60
"""The fewest daily changes a PCA is run on; the minimum is also at least three per tenor."""

_FACTORS = 3
_OBSERVATIONS_PER_TENOR = 3
_BASIS_POINTS = 10_000.0


@dataclass(frozen=True, slots=True)
class DroppedTenor:
    """A candidate tenor left out of the window, and the first day it was not published."""

    tenor: Tenor
    first_missing: date


@dataclass(frozen=True, slots=True)
class CommonTenors:
    """The tenors published on every day of a window, and those that were not."""

    kept: tuple[Tenor, ...]
    dropped: tuple[DroppedTenor, ...]


@dataclass(frozen=True, slots=True)
class YieldHistory:
    """Par yields (decimals) for consecutive stored days, one row per day, one column per tenor.

    Raises
    ------
    ValueError
        If there are fewer than two days, the days do not strictly increase, the tenors are
        repeated or not in maturity order, or a row does not hold one finite yield per tenor.
    """

    days: tuple[date, ...]
    tenors: tuple[Tenor, ...]
    yields: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        """Check the shape and order described in the class docstring."""
        if len(self.days) < 2:  # noqa: PLR2004 - a change needs two days
            msg = f"a yield history needs at least two days; received {len(self.days)}"
            raise ValueError(msg)
        for before, after in zip(self.days, self.days[1:], strict=False):
            if after <= before:
                msg = f"days must strictly increase; {after} follows {before}"
                raise ValueError(msg)
        keys = [t.sort_key for t in self.tenors]
        if len(set(self.tenors)) != len(self.tenors) or keys != sorted(keys):
            msg = f"tenors must be distinct and in maturity order; received {self._labels()}"
            raise ValueError(msg)
        if len(self.yields) != len(self.days):
            msg = f"{len(self.yields)} rows of yields for {len(self.days)} days"
            raise ValueError(msg)
        for day, row in zip(self.days, self.yields, strict=True):
            if len(row) != len(self.tenors) or not all(math.isfinite(v) for v in row):
                msg = (
                    f"{day}: needs one finite yield for each of {self._labels()}; "
                    f"received {list(row)}"
                )
                raise ValueError(msg)

    def _labels(self) -> list[str]:
        return [t.label for t in self.tenors]


@dataclass(frozen=True, slots=True)
class CurvePCA:
    """Principal components of daily par-yield changes over one window.

    Attributes
    ----------
    tenors
        The tenors analysed, in maturity order.
    observations
        The number of daily changes, :math:`N`.
    eigenvalues
        All :math:`m` eigenvalues of the covariance, in bp², largest first.
    explained
        Each eigenvalue's share of the total variance.
    loadings
        ``loadings[k][t]``: factor ``k``'s loading on tenor ``t``. All :math:`m` factors; the
        first three have the module's sign conventions.
    move_days
        The day each change ends on (every day but the first).
    paths
        ``paths[k][i]``: the running sum, in bp, of factor ``k``'s raw daily moves up to
        ``move_days[i]``, for the first three factors.
    """

    tenors: tuple[Tenor, ...]
    observations: int
    eigenvalues: tuple[float, ...]
    explained: tuple[float, ...]
    loadings: tuple[tuple[float, ...], ...]
    move_days: tuple[date, ...]
    paths: tuple[tuple[float, ...], ...]

    @property
    def daily_sd(self) -> tuple[float, ...]:
        r"""Each factor's daily standard deviation, :math:`\sqrt{\lambda_k}`, in bp."""
        return tuple(math.sqrt(max(v, 0.0)) for v in self.eigenvalues)


def common_tenors(days: Sequence[TreasuryDay], candidates: Sequence[Tenor]) -> CommonTenors:
    """Return the candidates published on every one of ``days``, in maturity order.

    A candidate missing on any day is dropped, with the first day it is missing, so the
    page can say why ("not published on 2008-12-10").

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Daily Treasury Par Yield Curve Rates*: the set
       of published maturities has changed over the years.
    """
    ordered = sorted(candidates, key=lambda t: t.sort_key)
    kept: list[Tenor] = []
    dropped: list[DroppedTenor] = []
    for tenor in ordered:
        first = next((d.day for d in days if tenor not in d.yields), None)
        if first is None:
            kept.append(tenor)
        else:
            dropped.append(DroppedTenor(tenor=tenor, first_missing=first))
    return CommonTenors(kept=tuple(kept), dropped=tuple(dropped))


def yield_history(days: Sequence[TreasuryDay], tenors: Sequence[Tenor]) -> YieldHistory:
    """Arrange ``days`` (in date order) into a :class:`YieldHistory` over ``tenors``.

    Raises
    ------
    ValueError
        If a day lacks one of ``tenors`` (the message names both); choose the tenors with
        :func:`common_tenors` first.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Daily Treasury Par Yield Curve Rates*.
    """
    ordered = tuple(sorted(tenors, key=lambda t: t.sort_key))
    rows: list[tuple[float, ...]] = []
    for day in days:
        missing = [t.label for t in ordered if t not in day.yields]
        if missing:
            msg = f"{day.day} has no yield for {missing}; drop those tenors with common_tenors"
            raise ValueError(msg)
        rows.append(tuple(day.yields[t] for t in ordered))
    return YieldHistory(days=tuple(d.day for d in days), tenors=ordered, yields=tuple(rows))


def _fix_signs(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply the module's sign conventions to the first three eigenvectors (columns)."""
    fixed = vectors.copy()
    m = fixed.shape[0]
    mid = m // 2
    for k in range(min(_FACTORS, fixed.shape[1])):
        v = fixed[:, k]
        if k == 0:
            measure = float(v.sum())
        elif k == 1:
            measure = float(v[-1] - v[0])
        else:
            measure = float(v[mid] - (v[0] + v[-1]) / 2.0)
        if measure < 0.0:
            fixed[:, k] = -fixed[:, k]
    return fixed


def curve_pca(history: YieldHistory) -> CurvePCA:
    r"""Return the principal components of ``history``'s daily changes.

    .. math::
        \Delta Y = 10^4 (Y_t - Y_{t-1}), \quad X = \Delta Y - \overline{\Delta Y}, \quad
        S = \frac{X^\top X}{N - 1} = V \Lambda V^\top

    Eigenvalues are sorted largest first; the first three eigenvectors take the sign
    conventions in the module notes; the factor paths are running sums of
    :math:`\Delta Y_t \cdot v_k` (raw, not centred, changes).

    Raises
    ------
    ValueError
        If there are fewer than three tenors, or fewer daily changes than
        ``max(MIN_OBSERVATIONS, 3 * m)``.

    References
    ----------
    .. [1] Litterman and Scheinkman (1991), *Journal of Fixed Income* 1(1), 54-61.
    .. [2] Jolliffe, *Principal Component Analysis*, 2nd ed., §1.1 and §2.1.
    """
    m = len(history.tenors)
    if m < _FACTORS:
        msg = f"a curve PCA needs at least {_FACTORS} tenors; received {m}"
        raise ValueError(msg)
    n_changes = len(history.days) - 1
    minimum = max(MIN_OBSERVATIONS, _OBSERVATIONS_PER_TENOR * m)
    if n_changes < minimum:
        msg = (
            f"{n_changes} daily changes is too few for a PCA of {m} tenors; "
            f"at least {minimum} are needed (a longer window)"
        )
        raise ValueError(msg)
    levels = np.asarray(history.yields, dtype=np.float64)
    changes = _BASIS_POINTS * np.diff(levels, axis=0)
    centred = changes - changes.mean(axis=0)
    covariance = centred.T @ centred / (n_changes - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = _fix_signs(vectors[:, order])
    paths = np.cumsum(changes @ vectors[:, :_FACTORS], axis=0)
    total = float(values.sum())
    return CurvePCA(
        tenors=history.tenors,
        observations=n_changes,
        eigenvalues=tuple(float(v) for v in values),
        explained=tuple(float(v) / total for v in values),
        loadings=tuple(tuple(float(x) for x in vectors[:, k]) for k in range(m)),
        move_days=history.days[1:],
        paths=tuple(tuple(float(x) for x in paths[:, k]) for k in range(_FACTORS)),
    )


__all__ = [
    "MIN_OBSERVATIONS",
    "CommonTenors",
    "CurvePCA",
    "DroppedTenor",
    "YieldHistory",
    "common_tenors",
    "curve_pca",
    "yield_history",
]
