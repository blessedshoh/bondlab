r"""Option-adjusted spread, and lattice valuation of bonds with embedded options.

The OAS is the constant spread added to the **short rate at every lattice node** such
that the model reproduces the observed market price. Because the spread is applied
inside the tree, the option is re-valued at every candidate spread — which is the
difference between OAS and Z-spread, and the reason OAS is comparable across bonds with
different option structures while Z-spread is not.

.. math::
    V(m,j) = C(t_m)
        + \min\!\Big(
            e^{-(r_{m,j}+s)\Delta t_m}\,\mathbb{E}\left[V(m+1,\cdot)\right],
            \; K^{\text{call}}(t_m)
          \Big)

with a :math:`\max` against the put strike where one applies. Exercise is compared
against the **continuation** value, and any coupon paid on the exercise date is received
in addition to the strike — the market convention that a call is struck clean.

Backward induction runs on the whole tree from the reference date; the value at the root
is then forwarded to settlement by the curve's own discount factor, so a lattice price
and a curve price are directly comparable.

References
----------
.. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 6 and Ch. 39.
.. [2] Hull, J. and White, A. (1994), *Journal of Derivatives* 2(1), 7-16.
.. [3] Kalotay, A., Williams, G. and Fabozzi, F. (1993), "A Model for Valuing Bonds and
   Embedded Options", *Financial Analysts Journal* 49(3), 35-46.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from bondlab.instruments.base import entitled_cashflows
from bondlab.instruments.callable_bond import CallableBond
from bondlab.models.hull_white import HullWhite1F
from bondlab.models.trinomial import TrinomialLattice, build_time_grid
from bondlab.pricing.solvers import bracket_root, brent

__all__ = [
    "LatticeValuation",
    "build_lattice_for",
    "effective_convexity",
    "effective_duration",
    "lattice_clean_price",
    "lattice_dirty_price",
    "oas_from_clean_price",
    "option_value",
]

_OAS_LOWER = -0.20
_OAS_UPPER = 1.00
_DEFAULT_STEPS_PER_YEAR = 24
_DEFAULT_DURATION_BUMP = 1e-4
# 50bp, not 1bp. See `effective_convexity` for why a small bump is unusable here.
_DEFAULT_CONVEXITY_BUMP = 50e-4


@dataclass(frozen=True, slots=True)
class LatticeValuation:
    """A callable bond's lattice value and the exercise picture that produced it.

    Attributes
    ----------
    dirty_price
        Value at settlement per 100 face, including accrued interest.
    clean_price
        ``dirty_price`` less accrued interest.
    option_free_dirty_price
        What the same cashflows are worth with every exercise right removed, at the same
        spread. The difference is the embedded option's value.
    option_value
        ``option_free_dirty_price - dirty_price``. Positive for a callable bond (the
        holder is short the option), negative for a putable one.
    exercise_probability
        Risk-neutral **first-passage** probability that the option is ever exercised,
        from a forward pass in which exercise is absorbing. Reported because a callable
        bond whose option never binds is really an option-free bond, and the number
        makes that visible. It is a risk-neutral probability, not a forecast.
    """

    dirty_price: float
    clean_price: float
    option_free_dirty_price: float
    option_value: float
    exercise_probability: float


def build_lattice_for(
    bond: CallableBond,
    model: HullWhite1F,
    *,
    steps_per_year: int = _DEFAULT_STEPS_PER_YEAR,
) -> TrinomialLattice:
    """Build a lattice whose slices contain every cashflow and exercise boundary date.

    Parameters
    ----------
    bond
        The callable or putable bond.
    model
        Hull-White parameters bound to the discount curve.
    steps_per_year
        Filler grid density. Event dates land exactly regardless; this controls how
        finely an American exercise window is sampled and how accurate the option value
        is. 24 is a reasonable default for a coupon bond; raise it for a short-dated or
        deeply American structure.
    """
    events = [
        *bond.underlying.schedule.payment_dates,
        *bond.underlying.schedule.accrual_dates,
        *bond.exercise_dates(),
    ]
    dates, times = build_time_grid(
        model.curve.reference_date, events, bond.maturity_date, steps_per_year
    )
    return TrinomialLattice.build(model, dates, times)


def _slice_cashflows(
    bond: CallableBond, lattice: TrinomialLattice, settlement: date
) -> NDArray[np.float64]:
    """Return the cashflow paid at each lattice slice, ignoring flows up to settlement."""
    amounts = np.zeros(lattice.slice_count, dtype=np.float64)
    index_of = {d: i for i, d in enumerate(lattice.dates)}
    for flow in entitled_cashflows(bond, settlement).flows:
        position = index_of.get(flow.payment_date)
        if position is None:
            msg = (
                f"cashflow on {flow.payment_date} does not fall on a lattice slice; the "
                f"time grid was built without it. This is a bug in build_lattice_for"
            )
            raise ValueError(msg)
        amounts[position] += flow.amount
    return amounts


def _slice_strikes(
    bond: CallableBond, lattice: TrinomialLattice, settlement: date
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return per-slice dirty call and put strikes, ``nan`` where not exercisable."""
    calls = np.full(lattice.slice_count, np.nan, dtype=np.float64)
    puts = np.full(lattice.slice_count, np.nan, dtype=np.float64)
    for position, d in enumerate(lattice.dates):
        if d <= settlement or d >= bond.maturity_date:
            continue
        accrued = bond.accrued_interest(d)
        call = bond.call_strike(d)
        if call is not None:
            calls[position] = call + accrued
        put = bond.put_strike(d)
        if put is not None:
            puts[position] = put + accrued
    return calls, puts


def _rollback(
    lattice: TrinomialLattice,
    cashflows: NDArray[np.float64],
    call_strikes: NDArray[np.float64],
    put_strikes: NDArray[np.float64],
    spread: float,
) -> tuple[float, list[NDArray[np.bool_]]]:
    """Roll back the tree at spread ``spread``.

    Returns the root value and, for each slice, the boolean mask of nodes at which
    exercise binds. The mask is the exercise boundary; :func:`_first_exercise_probability`
    turns it into a probability with a separate forward pass.
    """
    last = lattice.slice_count - 1
    values = np.full(lattice.node_count(last), cashflows[last], dtype=np.float64)
    masks: list[NDArray[np.bool_]] = [
        np.zeros(lattice.node_count(m), dtype=np.bool_) for m in range(lattice.slice_count)
    ]

    for m in range(last - 1, -1, -1):
        dt = float(lattice.times[m + 1] - lattice.times[m])
        discount = np.exp(-(lattice.short_rates(m) + spread) * dt)
        centre = lattice.descendants[m] - lattice.j_min[m + 1]
        probabilities = lattice.probabilities[m]
        expectation = (
            probabilities[0] * values[centre + 1]
            + probabilities[1] * values[centre]
            + probabilities[2] * values[centre - 1]
        )
        continuation = discount * expectation

        call = call_strikes[m]
        put = put_strikes[m]
        exercised = np.zeros(continuation.shape, dtype=np.bool_)
        if not np.isnan(call):
            exercised |= continuation > call
            continuation = np.minimum(continuation, call)
        if not np.isnan(put):
            exercised |= continuation < put
            continuation = np.maximum(continuation, put)
        masks[m] = exercised
        values = continuation + cashflows[m]

    return float(values[0]), masks


def _first_exercise_probability(lattice: TrinomialLattice, masks: list[NDArray[np.bool_]]) -> float:
    """Return the risk-neutral probability that the option is exercised at some point.

    A **forward** pass is needed, not a sum of Arrow-Debreu weights over the exercise
    region. The backward induction applies its ``min``/``max`` at every slice, so a
    single path can be flagged as exercising many times; adding those weights up
    double-counts and can exceed one. Here probability mass is propagated forward through
    the lattice's own branching probabilities and **removed** on first exercise, which
    makes exercise absorbing and the result a genuine first-passage probability.

    Note this uses the branching probabilities, so it is a risk-neutral probability. It
    is not a forecast.
    """
    mass = np.ones(1, dtype=np.float64)
    exercised_total = 0.0
    for m in range(lattice.slice_count - 1):
        hit = float(np.sum(mass[masks[m]]))
        exercised_total += hit
        surviving = np.where(masks[m], 0.0, mass)
        centre = lattice.descendants[m] - lattice.j_min[m + 1]
        probabilities = lattice.probabilities[m]
        nxt = np.zeros(lattice.node_count(m + 1), dtype=np.float64)
        np.add.at(nxt, centre + 1, surviving * probabilities[0])
        np.add.at(nxt, centre, surviving * probabilities[1])
        np.add.at(nxt, centre - 1, surviving * probabilities[2])
        mass = nxt
    last = lattice.slice_count - 1
    exercised_total += float(np.sum(mass[masks[last]]))
    return exercised_total


def lattice_dirty_price(
    bond: CallableBond,
    lattice: TrinomialLattice,
    settlement: date,
    oas: float,
) -> LatticeValuation:
    """Value ``bond`` on ``lattice`` at option-adjusted spread ``oas``.

    Parameters
    ----------
    bond
        The callable or putable bond.
    lattice
        A calibrated lattice from :func:`build_lattice_for`.
    settlement
        Settlement date. Cashflows and exercise rights up to and including this date are
        excluded.
    oas
        Spread added to the short rate at every node, as a decimal.

    Returns
    -------
    LatticeValuation
        Dirty and clean price, the option-free comparison, and the exercise probability.

    References
    ----------
    .. [1] Kalotay, A., Williams, G. and Fabozzi, F. (1993), *Financial Analysts
       Journal* 49(3), 35-46.
    """
    cashflows = _slice_cashflows(bond, lattice, settlement)
    calls, puts = _slice_strikes(bond, lattice, settlement)
    none = np.full(lattice.slice_count, np.nan, dtype=np.float64)

    root_value, masks = _rollback(lattice, cashflows, calls, puts, oas)
    option_free_root, _ = _rollback(lattice, cashflows, none, none, oas)

    forward = lattice.model.curve.df(settlement)
    if forward <= 0.0:  # pragma: no cover - defensive
        msg = f"curve discount factor to settlement {settlement} is {forward}"
        raise ValueError(msg)
    dirty = root_value / forward
    option_free = option_free_root / forward
    return LatticeValuation(
        dirty_price=dirty,
        clean_price=dirty - bond.accrued_interest(settlement),
        option_free_dirty_price=option_free,
        option_value=option_free - dirty,
        exercise_probability=_first_exercise_probability(lattice, masks),
    )


def lattice_clean_price(
    bond: CallableBond, lattice: TrinomialLattice, settlement: date, oas: float
) -> float:
    """Return the clean price per 100 face at option-adjusted spread ``oas``."""
    return lattice_dirty_price(bond, lattice, settlement, oas).clean_price


def option_value(
    bond: CallableBond, lattice: TrinomialLattice, settlement: date, oas: float
) -> float:
    r"""Return the value of the embedded option, per 100 face.

    Positive for a callable bond: the holder is short the option, so the callable bond
    is worth less than the same cashflows without the call. Negative for a putable bond.

    .. math::
        V_{\text{option}} = P_{\text{option-free}} - P_{\text{callable}}

    Both legs are valued at the **same** spread, so the difference is the option and not
    a spread effect.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 39.
    """
    return lattice_dirty_price(bond, lattice, settlement, oas).option_value


def oas_from_clean_price(
    bond: CallableBond,
    lattice: TrinomialLattice,
    settlement: date,
    clean_price: float,
) -> float:
    """Solve for the option-adjusted spread that reproduces ``clean_price``.

    Derivative-free Brent, because each evaluation is a full lattice rollback and no
    analytic derivative of the American exercise boundary exists.

    Raises
    ------
    ~bondlab.pricing.solvers.SolverFailure
        If no spread in ``[-20%, 100%]`` reproduces the price, which normally means the
        price is outside what the model can produce at any spread.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 6.
    """
    cashflows = _slice_cashflows(bond, lattice, settlement)
    calls, puts = _slice_strikes(bond, lattice, settlement)
    forward = lattice.model.curve.df(settlement)
    target = clean_price + bond.accrued_interest(settlement)

    def objective(spread: float) -> float:
        root_value, _ = _rollback(lattice, cashflows, calls, puts, spread)
        return root_value / forward - target

    lower, upper = bracket_root(
        objective,
        0.0,
        lower_bound=_OAS_LOWER,
        upper_bound=_OAS_UPPER,
        initial_width=0.005,
        max_expansions=60,
    )
    if lower == upper:
        return lower
    return brent(objective, lower, upper, xtol=1e-14, max_iter=200)


def effective_duration(
    bond: CallableBond,
    model: HullWhite1F,
    settlement: date,
    oas: float,
    *,
    bump: float = _DEFAULT_DURATION_BUMP,
    steps_per_year: int = _DEFAULT_STEPS_PER_YEAR,
) -> float:
    r"""Return effective duration: a central difference with the OAS held constant.

    .. math::
        D_{\text{eff}} = \frac{P_- - P_+}{2 P_0 \,\Delta y}

    The curve is shifted in parallel and the lattice is **recalibrated** at each shifted
    curve, so the option is re-valued rather than held fixed. That recalibration is the
    whole point: a callable bond's duration shortens as rates fall precisely because the
    call becomes more likely, and a bumped calculation that reused the original tree
    would miss it.

    Parameters
    ----------
    bond, model, settlement, oas
        As for :func:`lattice_dirty_price`.
    bump
        Parallel shift in the continuous zero rate, as a decimal. One basis point by
        default, which is safe here: a *first* difference divides by ``bump`` once, so
        the exercise-boundary noise described in :func:`effective_convexity` stays small.

    steps_per_year
        Lattice density; must match what was used to derive ``oas`` for consistency.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 39.
    """
    base, up, down = _bumped_prices(bond, model, settlement, oas, bump, steps_per_year)
    return (down - up) / (2.0 * base * bump)


def effective_convexity(
    bond: CallableBond,
    model: HullWhite1F,
    settlement: date,
    oas: float,
    *,
    bump: float = _DEFAULT_CONVEXITY_BUMP,
    steps_per_year: int = _DEFAULT_STEPS_PER_YEAR,
) -> float:
    r"""Return effective convexity, the second central difference at constant OAS.

    .. math::
        C_{\text{eff}} = \frac{P_+ + P_- - 2P_0}{P_0 (\Delta y)^2}

    Reliably **negative** for a callable bond trading near its strike — the property
    that distinguishes it from an option-free bond and the reason effective convexity is
    computed at all.

    References
    ----------
    .. [1] Fabozzi, F. J., *Handbook of Fixed Income Securities*, 8th ed., Ch. 39.
    """
    base, up, down = _bumped_prices(bond, model, settlement, oas, bump, steps_per_year)
    return (up + down - 2.0 * base) / (base * bump * bump)


def _bumped_prices(
    bond: CallableBond,
    model: HullWhite1F,
    settlement: date,
    oas: float,
    bump: float,
    steps_per_year: int,
) -> tuple[float, float, float]:
    """Return (base, up-shifted, down-shifted) dirty prices at constant OAS.

    All three go through ``curve.shifted``, including the zero shift, so the base and
    the bumped prices are produced by an identical code path and any interpolation
    artefact cancels in the difference.
    """

    def price(shift: float) -> float:
        shifted_model = HullWhite1F(
            curve=model.curve.shifted(shift),
            mean_reversion=model.mean_reversion,
            volatility=model.volatility,
        )
        lattice = build_lattice_for(bond, shifted_model, steps_per_year=steps_per_year)
        return lattice_dirty_price(bond, lattice, settlement, oas).dirty_price

    return price(0.0), price(bump), price(-bump)
