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
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from bondlab.data.treasury import Tenor, TreasuryCurve, TreasuryDay, treasury_quote
from bondlab.risk.bump import CurvePricer, KeyRateDuration, key_rate_durations

MIN_OBSERVATIONS = 60
"""The fewest daily changes a PCA is run on; the minimum is also at least three per tenor."""

_FACTORS = 3
_OBSERVATIONS_PER_TENOR = 3
_BASIS_POINTS = 10_000.0
# The shift behind the par-yield DV01s: a hundredth of a basis point. With a non-local
# scheme such as monotone convex, a full 1 bp single-pillar shift can trip the scheme's
# limiter, so 1 bp differences stop adding up (the ten single-tenor DV01s of a 10-year
# note then miss its parallel DV01 by about 0.4%). At 0.01 bp they agree with a full
# rebuild to 1e-7 per 100 face, and price changes are still far above rounding noise.
_BUMP = 1e-6
_PER_BASIS_POINT = 1e-4
_SINGULAR_CONDITION = 1e12  # the threshold risk/hedge.py uses for key-rate hedges
# A factor whose eigenvalue is below this share of level's has no variance in the window:
# it is eigensolver roundoff (about 1e-16 relative), whose size and direction differ by
# platform. Real slope and curvature factors sit around 1e-2 of level, far above it.
_NEGLIGIBLE_VARIANCE = 1e-12
_FACTOR_NAMES = ("level", "slope", "curvature")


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
    def explained_first_three(self) -> float:
        r"""Level, slope and curvature's combined share of the variance.

        :math:`(\lambda_1 + \lambda_2 + \lambda_3) / \sum \lambda`
        """
        return math.fsum(self.explained[:_FACTORS])

    @property
    def explained_rest(self) -> float:
        r"""The share left to the other factors, :math:`\sum_{k>3}\lambda_k/\sum\lambda`."""
        return math.fsum(self.explained[_FACTORS:])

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
        # Facts only: whether a longer window exists depends on where the caller's data
        # starts, which this module cannot know.
        span = f" from {history.days[0]} to {history.days[-1]}" if history.days else ""
        msg = (
            f"{n_changes} daily change{'' if n_changes == 1 else 's'}{span} is too few "
            f"for a PCA of {m} tenors; "
            f"at least {minimum} are needed"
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


# ---------------------------------------------------------------------------
# a bond's sensitivity to each par yield
# ---------------------------------------------------------------------------


def quote_jacobian(curve: TreasuryCurve) -> tuple[tuple[float, ...], ...]:
    r"""Return :math:`J_{ts}`, the move in quote :math:`t` per unit shift of zero pillar :math:`s`.

    Each pillar's continuous zero rate is shifted by :math:`\pm 1` bp in turn (the curve is
    re-fitted under its own scheme, :meth:`DiscountCurve.with_pillar_shifts`), and every
    quote is read back with :func:`~bondlab.data.treasury.treasury_quote`:

    .. math:: J_{ts} = \frac{q_t(z + h e_s) - q_t(z - h e_s)}{2h}, \quad h = 10^{-6}

    The shift is a hundredth of a basis point: with a non-local scheme a full basis point
    can trip the scheme's limiter and spoil the derivative (see the note on ``_BUMP``).

    Rows follow ``curve.used`` (one quote per pillar, in maturity order).

    References
    ----------
    .. [1] Tuckman and Serrat, *Fixed Income Securities*, 3rd ed., Ch. 5 (key-rate
       exposures and how par-rate and zero-rate shifts relate).
    .. [2] Hagan, P. S. and West, G. (2006), "Interpolation Methods for Curve
       Construction", *Applied Mathematical Finance* 13(2) (re-fitting under one scheme).
    """
    base = curve.curve
    m = len(base.pillar_dates)
    if m != len(curve.used):
        msg = f"the curve has {m} pillars but {len(curve.used)} quoted tenors"
        raise ValueError(msg)
    columns: list[list[float]] = []
    for s in range(m):
        up = [0.0] * m
        down = [0.0] * m
        up[s] = _BUMP
        down[s] = -_BUMP
        shifted_up = base.with_pillar_shifts(up)
        shifted_down = base.with_pillar_shifts(down)
        columns.append(
            [
                (treasury_quote(shifted_up, t) - treasury_quote(shifted_down, t)) / (2.0 * _BUMP)
                for t in curve.used
            ]
        )
    return tuple(tuple(columns[s][t] for s in range(m)) for t in range(m))


def par_yield_dv01s(
    pricer: CurvePricer, curve: TreasuryCurve, jacobian: Sequence[Sequence[float]]
) -> tuple[KeyRateDuration, ...]:
    r"""Return the bond's **par-yield** key-rate DV01s, one per quoted tenor of ``curve``.

    ``dv01`` at tenor :math:`t` is the price fall, per 100 face, for a 1 bp rise in the
    published yield at :math:`t` with the other quotes held and the curve rebuilt. These are
    *par-yield* key rates, unlike the zero-rate ones of
    :func:`~bondlab.risk.bump.key_rate_durations`.

    Rebuilding the curve from each bumped quote costs a full bootstrap per tenor, so the
    chain rule is used instead. Shifting zero pillar :math:`s` moves the price by the
    zero-rate DV01 :math:`k_s` and quote :math:`t` by :math:`J_{ts}`
    (:func:`quote_jacobian`), so

    .. math:: k_s = \sum_t d_t J_{ts} \quad\Longrightarrow\quad J^\top d = k

    one :math:`m \times m` solve. Bootstrapping is the inverse map of reading quotes off the
    curve, so this equals rebuilding from bumped par yields to first order. ``duration`` is
    :math:`d_t / (P \cdot 10^{-4})`.

    Raises
    ------
    ValueError
        If ``jacobian`` is not square with one row per pillar, or is singular.

    References
    ----------
    .. [1] Tuckman and Serrat, *Fixed Income Securities*, 3rd ed., Ch. 5.
    .. [2] Ho, T. S. Y. (1992), "Key Rate Durations: Measures of Interest Rate Risks",
       *Journal of Fixed Income* 2(2), 29-44.
    """
    base = curve.curve
    m = len(base.pillar_dates)
    matrix = np.asarray(jacobian, dtype=np.float64)
    if matrix.shape != (m, m):
        msg = f"the Jacobian has shape {matrix.shape}; the curve has {m} pillars"
        raise ValueError(msg)
    if np.linalg.matrix_rank(matrix) < m:
        msg = (
            "the quote Jacobian is singular at pillars "
            f"{[d.isoformat() for d in base.pillar_dates]}"
        )
        raise ValueError(msg)
    zero_krds = key_rate_durations(pricer, base, bump=_BUMP)  # dv01 is still per 1 bp
    k = np.asarray([krd.dv01 for krd in zero_krds], dtype=np.float64)
    d = np.linalg.solve(matrix.T, k)
    price = pricer(base)
    return tuple(
        KeyRateDuration(
            pillar_date=pillar,
            duration=float(dv01) / (price * _PER_BASIS_POINT),
            dv01=float(dv01),
        )
        for pillar, dv01 in zip(base.pillar_dates, d, strict=True)
    )


# ---------------------------------------------------------------------------
# factor exposures, the factor hedge, and P&L risk
# ---------------------------------------------------------------------------


def _dv01_vector(dv01s: Sequence[KeyRateDuration], pca: CurvePCA) -> NDArray[np.float64]:
    if len(dv01s) != len(pca.tenors):
        msg = (
            f"{len(dv01s)} par-yield DV01s for a PCA of {len(pca.tenors)} tenors; "
            "they must come from a curve built on the PCA's tenors"
        )
        raise ValueError(msg)
    return np.asarray([k.dv01 for k in dv01s], dtype=np.float64)


def _exposures(d: NDArray[np.float64], pca: CurvePCA, count: int) -> NDArray[np.float64]:
    loadings = np.asarray(pca.loadings[:count], dtype=np.float64)  # count x m
    sd = np.asarray(pca.daily_sd[:count], dtype=np.float64)
    return np.asarray(-sd * (loadings @ d), dtype=np.float64)


def factor_exposures(dv01s: Sequence[KeyRateDuration], pca: CurvePCA) -> tuple[float, float, float]:
    r"""Return the price change, per 100 face, for a typical day's move of each factor.

    A one-standard-deviation daily move of factor :math:`k` shifts par yield :math:`t` by
    :math:`\sqrt{\lambda_k}\, v_{kt}` bp, and the bond loses :math:`d_t` per basis point at
    tenor :math:`t`, so

    .. math:: e_k = -\sqrt{\lambda_k} \sum_t d_t\, v_{kt}

    for level, slope and curvature. Linear: first order in the move.

    Raises
    ------
    ValueError
        If there is not one DV01 per PCA tenor.

    References
    ----------
    .. [1] Litterman and Scheinkman (1991), *Journal of Fixed Income* 1(1), 54-61
       (exposures to the factors as the measure of a portfolio's risk).
    .. [2] Jolliffe, *Principal Component Analysis*, 2nd ed., §1.1 (a component's
       variance is its eigenvalue, so a one-standard-deviation move is
       :math:`\sqrt{\lambda_k}\, v_k`).
    """
    e = _exposures(_dv01_vector(dv01s, pca), pca, _FACTORS)
    return (float(e[0]), float(e[1]), float(e[2]))


def combined_dv01s(
    position: Sequence[KeyRateDuration],
    hedges: Sequence[Sequence[KeyRateDuration]],
    notionals: Sequence[float],
) -> tuple[KeyRateDuration, ...]:
    r"""Return the DV01 at each tenor of the position plus ``notionals`` of each hedge.

    .. math:: d^\text{hedged}_t = d_t + \sum_h n_h\, d_{ht}

    ``notionals`` are hedge face per unit of position face; the duration field is carried
    over from the position unchanged.

    Raises
    ------
    ValueError
        If there is not one notional per hedge, or a hedge's DV01s are on other tenors.

    References
    ----------
    .. [1] Tuckman and Serrat, *Fixed Income Securities*, 3rd ed., Ch. 5 (the risk of a
       hedged position is the sum of its parts' risks).
    """
    if len(notionals) != len(hedges):
        msg = f"one notional per hedge is needed; received {len(notionals)} for {len(hedges)}"
        raise ValueError(msg)
    pillars = [k.pillar_date for k in position]
    for hedge in hedges:
        if [k.pillar_date for k in hedge] != pillars:
            msg = (
                "every hedge's DV01s must be on the position's pillars, in the same order; "
                f"position {[d.isoformat() for d in pillars]}, "
                f"hedge {[k.pillar_date.isoformat() for k in hedge]}"
            )
            raise ValueError(msg)
    return tuple(
        KeyRateDuration(
            pillar_date=k.pillar_date,
            duration=k.duration,
            dv01=k.dv01 + sum(n * h[i].dv01 for n, h in zip(notionals, hedges, strict=True)),
        )
        for i, k in enumerate(position)
    )


@dataclass(frozen=True, slots=True)
class FactorHedge:
    """Hedge amounts that zero the first factors, and what is left.

    Attributes
    ----------
    notionals
        Hedge face per unit of position face, one per hedge (negative means sell).
    matrix
        ``matrix[k][h]``: hedge ``h``'s exposure to factor ``k``, per 100 face.
    target
        The position's exposure to each hedged factor, per 100 face.
    residual_exposures
        Level, slope and curvature exposure of the hedged position, per 100 position face.
    """

    notionals: tuple[float, ...]
    matrix: tuple[tuple[float, ...], ...]
    target: tuple[float, ...]
    residual_exposures: tuple[float, float, float]


def factor_hedge(
    position: Sequence[KeyRateDuration],
    hedges: Sequence[Sequence[KeyRateDuration]],
    pca: CurvePCA,
) -> FactorHedge:
    r"""Solve for hedge amounts that leave no exposure to the first ``len(hedges)`` factors.

    With :math:`E_{kh}` hedge :math:`h`'s exposure to factor :math:`k`
    (:func:`factor_exposures`) and :math:`e_k` the position's, the amounts solve

    .. math:: E\, n = -e

    over factors :math:`1..H`: two hedges zero level and slope, three add curvature.

    Raises
    ------
    ValueError
        If there are not one to three hedges, the lengths do not match the PCA, one of
        the first ``len(hedges)`` factors has no variance in the window (its eigenvalue
        is below ``1e-12`` of level's, i.e. rounding), or the hedges cannot be told apart
        by these factors (the system is singular).

    References
    ----------
    .. [1] Litterman and Scheinkman (1991), *Journal of Fixed Income* 1(1), 54-61
       (hedging the three factors with as many bonds).
    .. [2] Jolliffe, *Principal Component Analysis*, 2nd ed., §2.1 (a component's
       variance is its eigenvalue, so a zero eigenvalue is a direction the data never
       moves in).
    """
    count = len(hedges)
    if not 1 <= count <= _FACTORS:
        msg = f"a factor hedge uses one to {_FACTORS} hedges; received {count}"
        raise ValueError(msg)
    for k in range(1, count):
        if pca.eigenvalues[k] <= _NEGLIGIBLE_VARIANCE * pca.eigenvalues[0]:
            msg = (
                "the hedges cannot be told apart by these factors: "
                f"{_FACTOR_NAMES[k]} has no variance in this window "
                f"(eigenvalue {pca.eigenvalues[k]:.3g} bp² against level's "
                f"{pca.eigenvalues[0]:.3g}), so there is nothing to hedge it against"
            )
            raise ValueError(msg)
    target = _exposures(_dv01_vector(position, pca), pca, count)
    matrix = np.column_stack([_exposures(_dv01_vector(h, pca), pca, count) for h in hedges])
    if np.linalg.matrix_rank(matrix) < count or np.linalg.cond(matrix) > _SINGULAR_CONDITION:
        msg = (
            "the hedges cannot be told apart by these factors (the system is singular): "
            "choose hedges further apart in maturity"
        )
        raise ValueError(msg)
    notionals = tuple(float(n) for n in np.linalg.solve(matrix, -target))
    left = factor_exposures(combined_dv01s(position, hedges, notionals), pca)
    return FactorHedge(
        notionals=notionals,
        matrix=tuple(tuple(float(x) for x in row) for row in matrix),
        target=tuple(float(x) for x in target),
        residual_exposures=left,
    )


def pnl_volatility(dv01s: Sequence[KeyRateDuration], pca: CurvePCA) -> float:
    r"""Return the standard deviation of daily P&L, per 100 face, over the PCA's window.

    .. math:: \sigma_P = \sqrt{d^\top S\, d}, \qquad S = V \Lambda V^\top

    with all :math:`m` components, so this is exactly the sample standard deviation of
    :math:`-\sum_t d_t\, \Delta Y_{it}` over the window's days: history replayed through the
    position's DV01s, linear in the moves.

    Raises
    ------
    ValueError
        If there is not one DV01 per PCA tenor.

    References
    ----------
    .. [1] Jolliffe, *Principal Component Analysis*, 2nd ed., §2.1 (the spectral
       decomposition :math:`S = V \Lambda V^\top` and the variance of a linear combination).
    .. [2] Litterman and Scheinkman (1991), *Journal of Fixed Income* 1(1), 54-61 (a
       portfolio's risk measured through its factor exposures).
    """
    d = _dv01_vector(dv01s, pca)
    vectors = np.asarray(pca.loadings, dtype=np.float64).T  # m x m, columns are factors
    covariance = vectors @ np.diag(np.asarray(pca.eigenvalues, dtype=np.float64)) @ vectors.T
    return math.sqrt(max(float(d @ covariance @ d), 0.0))


__all__ = [
    "MIN_OBSERVATIONS",
    "CommonTenors",
    "CurvePCA",
    "DroppedTenor",
    "FactorHedge",
    "YieldHistory",
    "combined_dv01s",
    "common_tenors",
    "curve_pca",
    "factor_exposures",
    "factor_hedge",
    "par_yield_dv01s",
    "pnl_volatility",
    "quote_jacobian",
    "yield_history",
]
