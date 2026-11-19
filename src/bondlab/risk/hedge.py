r"""Hedging interest-rate risk: one bond against one hedge, or key rate by key rate.

A DV01 hedge matches the price change for a one basis point parallel move. A key-rate
hedge goes further: with one hedging bond per chosen pillar of the curve, it solves for
the amounts that leave the hedged position with **zero** DV01 at each of those pillars,
so it is protected against the curve twisting at those points, not only shifting. Risk
at the pillars not chosen is left over and reported.

All DV01s here are per 100 face, as :func:`bondlab.risk.bump.key_rate_durations`
reports them, so a hedge amount is the face of the hedge to hold per 100 face of the
position: negative means sell.

References
----------
.. [1] Tuckman, B. and Serrat, A., *Fixed Income Securities*, 3rd ed., Ch. 4
   (DV01 hedging) and Ch. 6 (key-rate exposures and key-rate hedging).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from bondlab.risk.bump import KeyRateDuration

_SINGULAR_CONDITION = 1e12


def dv01_hedge(*, position_dv01: float, hedge_dv01: float) -> float:
    r"""Return the hedge face per unit face of the position (both DV01s per 100 face).

    .. math:: n = -\mathrm{DV01}_p / \mathrm{DV01}_h

    Raises
    ------
    ValueError
        If the hedge has no DV01.

    References
    ----------
    .. [1] Tuckman and Serrat, *Fixed Income Securities*, 3rd ed., Ch. 4.
    """
    if hedge_dv01 == 0.0:
        msg = "hedge_dv01 is zero: that instrument has no rate risk to hedge with"
        raise ValueError(msg)
    return -position_dv01 / hedge_dv01


@dataclass(frozen=True, slots=True)
class KeyRateHedge:
    """Hedge amounts (hedge face per unit position face) and the DV01 left at every pillar."""

    notionals: tuple[float, ...]
    residual_dv01: tuple[tuple[date, float], ...]


def _by_pillar(krds: Sequence[KeyRateDuration]) -> dict[date, float]:
    return {k.pillar_date: k.dv01 for k in krds}


def residual_key_rates(
    position: Sequence[KeyRateDuration],
    hedges: Sequence[Sequence[KeyRateDuration]],
    notionals: Sequence[float],
) -> tuple[tuple[date, float], ...]:
    r"""Return the DV01 left at each pillar after holding ``notionals`` of each hedge.

    .. math:: r_t = b_t + \sum_h n_h A_{th}

    Raises
    ------
    ValueError
        If ``notionals`` and ``hedges`` differ in length.

    References
    ----------
    .. [1] Tuckman and Serrat, *Fixed Income Securities*, 3rd ed., Ch. 6.
    """
    if len(notionals) != len(hedges):
        msg = (
            f"one notional per hedge is needed; received {len(notionals)} for {len(hedges)} hedges"
        )
        raise ValueError(msg)
    columns = [_by_pillar(h) for h in hedges]
    return tuple(
        (
            k.pillar_date,
            k.dv01
            + sum(
                n * column.get(k.pillar_date, 0.0)
                for n, column in zip(notionals, columns, strict=True)
            ),
        )
        for k in position
    )


def key_rate_hedge(
    position: Sequence[KeyRateDuration],
    hedges: Sequence[Sequence[KeyRateDuration]],
    tenors: Sequence[date],
) -> KeyRateHedge:
    r"""Solve for hedge amounts that zero the position's DV01 at each pillar in ``tenors``.

    With :math:`A_{th}` the DV01 of hedge :math:`h` at pillar :math:`t` and :math:`b_t`
    the position's, the amounts :math:`n` solve :math:`A n = -b`.

    Raises
    ------
    ValueError
        If there is not one hedge per tenor, a tenor appears twice, a tenor is not a
        pillar of the curve the key-rate durations came from, or the hedges cannot be
        told apart at those tenors (the system is singular).

    References
    ----------
    .. [1] Tuckman and Serrat, *Fixed Income Securities*, 3rd ed., Ch. 6.
    """
    if len(tenors) != len(hedges):
        msg = (
            f"one hedge per tenor is needed; received {len(hedges)} hedges for {len(tenors)} tenors"
        )
        raise ValueError(msg)
    if len(set(tenors)) != len(tenors):
        msg = f"a tenor appears twice in {[t.isoformat() for t in tenors]}"
        raise ValueError(msg)
    base = _by_pillar(position)
    for tenor in tenors:
        if tenor not in base:
            msg = (
                f"{tenor} is not a pillar of the curve; pillars are {[d.isoformat() for d in base]}"
            )
            raise ValueError(msg)
    columns = [_by_pillar(h) for h in hedges]
    matrix = np.array(
        [[column.get(t, 0.0) for column in columns] for t in tenors], dtype=np.float64
    )
    target = -np.array([base[t] for t in tenors], dtype=np.float64)
    if np.linalg.matrix_rank(matrix) < len(tenors) or np.linalg.cond(matrix) > _SINGULAR_CONDITION:
        msg = (
            "the hedges cannot be told apart at these tenors (the system is singular): "
            "choose hedges whose risk sits at different pillars"
        )
        raise ValueError(msg)
    notionals = tuple(float(n) for n in np.linalg.solve(matrix, target))
    return KeyRateHedge(
        notionals=notionals, residual_dv01=residual_key_rates(position, hedges, notionals)
    )


__all__ = ["KeyRateHedge", "dv01_hedge", "key_rate_hedge", "residual_key_rates"]
