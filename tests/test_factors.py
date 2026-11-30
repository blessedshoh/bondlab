"""Curve PCA: factors of daily Treasury par-yield changes, exposures and the factor hedge.

Expected values come from a closed-form construction (a change matrix built from known
loadings and variances), from an independent algorithm (numpy's SVD of the centred change
matrix, where the engine uses an eigen-decomposition of the covariance), from identities,
and from the qualitative result of Litterman and Scheinkman (1991).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import TENORS, Tenor, TreasuryDay, parse_treasury_csv, treasury_curve
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import dirty_price_from_curve
from bondlab.risk.bump import KeyRateDuration, bond_curve_pricer
from bondlab.risk.factors import (
    CurvePCA,
    YieldHistory,
    combined_dv01s,
    common_tenors,
    curve_pca,
    factor_exposures,
    factor_hedge,
    par_yield_dv01s,
    pnl_volatility,
    quote_jacobian,
    yield_history,
)

GOLDEN = Path(__file__).parent / "golden"
LABELS = ("3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr")
TEN = tuple(TENORS[label] for label in LABELS)
FIXTURE = tuple(
    sorted(
        parse_treasury_csv((GOLDEN / "treasury_2019_2023_pca.csv").read_text(encoding="utf-8")),
        key=lambda d: d.day,
    )
)


def _matrix(history: YieldHistory) -> NDArray[np.float64]:
    return np.asarray(history.yields, dtype=np.float64)


def _business_days(start: date, count: int) -> tuple[date, ...]:
    days: list[date] = []
    d = start
    while len(days) < count:
        if d.weekday() < 5:  # Monday to Friday
            days.append(d)
        d += timedelta(days=1)
    return tuple(days)


# ---------------------------------------------------------------------------
# a synthetic history whose PCA is known in closed form
# ---------------------------------------------------------------------------

SIGMA = np.array([12.0, 4.0, 1.5, 0.5])
SYN_TENORS = (TENORS["2 Yr"], TENORS["5 Yr"], TENORS["10 Yr"], TENORS["30 Yr"])
N_CHANGES = 300


def _loadings() -> NDArray[np.float64]:
    """Return a fixed orthonormal basis with readable level, slope and curvature shapes."""
    raw = np.array(
        [
            [1.0, -1.0, 1.0, 0.3],
            [1.0, -0.3, -0.8, -1.0],
            [1.0, 0.3, -0.8, 1.0],
            [1.0, 1.0, 1.0, -0.3],
        ]
    )
    q, _ = np.linalg.qr(raw)
    return np.asarray(q, dtype=np.float64)


def _synthetic(loadings: NDArray[np.float64]) -> YieldHistory:
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((N_CHANGES, 4))
    raw -= raw.mean(axis=0)
    f, _ = np.linalg.qr(raw)  # orthonormal columns, each still summing to zero
    changes_bp = f * np.sqrt(N_CHANGES - 1) @ np.diag(SIGMA) @ loadings.T
    levels = 0.03 + np.vstack([np.zeros((1, 4)), np.cumsum(changes_bp, axis=0)]) / 10_000.0
    days = _business_days(date(2020, 1, 2), N_CHANGES + 1)
    return YieldHistory(
        days=days, tenors=SYN_TENORS, yields=tuple(tuple(float(v) for v in row) for row in levels)
    )


def test_synthetic_changes_recover_known_loadings_and_variances() -> None:
    v = _loadings()
    pca = curve_pca(_synthetic(v))
    assert pca.eigenvalues == pytest.approx(list(SIGMA**2), rel=1e-10)
    assert pca.observations == N_CHANGES
    for k in range(4):
        assert abs(float(np.dot(pca.loadings[k], v[:, k]))) == pytest.approx(1.0, abs=1e-10)
    assert sum(pca.explained) == pytest.approx(1.0, abs=1e-12)
    assert pca.daily_sd[:3] == pytest.approx(list(SIGMA[:3]), rel=1e-10)


# ---------------------------------------------------------------------------
# real data: 2019-2023, ten tenors
# ---------------------------------------------------------------------------


def _fixture_pca() -> tuple[YieldHistory, CurvePCA]:
    history = yield_history(FIXTURE, TEN)
    return history, curve_pca(history)


def test_matches_svd_of_the_centred_change_matrix_on_real_data() -> None:
    history, pca = _fixture_pca()
    x = 10_000.0 * np.diff(_matrix(history), axis=0)
    x -= x.mean(axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    n = x.shape[0]
    assert pca.eigenvalues == pytest.approx(list(s**2 / (n - 1)), rel=1e-9)
    for k in range(3):
        assert abs(float(np.dot(pca.loadings[k], vt[k]))) == pytest.approx(1.0, abs=1e-9)


def test_level_slope_curvature_split_is_the_litterman_scheinkman_pattern() -> None:
    # Litterman and Scheinkman (1991): level dominates, three factors explain nearly all.
    _, pca = _fixture_pca()
    assert pca.explained[0] > 0.75
    assert sum(pca.explained[:3]) > 0.95


def _check_signs(pca: CurvePCA) -> None:
    level, slope, curvature = pca.loadings[0], pca.loadings[1], pca.loadings[2]
    mid = len(pca.tenors) // 2
    assert sum(level) > 0
    assert slope[-1] - slope[0] > 0
    assert curvature[mid] > (curvature[0] + curvature[-1]) / 2


def test_sign_conventions() -> None:
    _check_signs(_fixture_pca()[1])
    _check_signs(curve_pca(_synthetic(_loadings())))
    _check_signs(curve_pca(_synthetic(-_loadings())))


def test_factor_paths_telescope_to_the_net_curve_move() -> None:
    history, pca = _fixture_pca()
    y = _matrix(history)
    net = 10_000.0 * (y[-1] - y[0])
    assert len(pca.move_days) == pca.observations == len(history.days) - 1
    assert pca.move_days[0] == history.days[1]
    for k in range(3):
        assert len(pca.paths[k]) == pca.observations
        assert pca.paths[k][-1] == pytest.approx(float(net @ np.asarray(pca.loadings[k])), abs=1e-8)


# ---------------------------------------------------------------------------
# choosing a consistent tenor set
# ---------------------------------------------------------------------------


def _day(d: date, missing: set[str]) -> TreasuryDay:
    return TreasuryDay(day=d, yields={t: 0.04 for t in TEN if t.label not in missing})


def test_common_tenors_drops_what_a_window_lacks() -> None:
    days = [
        _day(date(1993, 9, 30), {"20 Yr"}),
        _day(date(2002, 2, 15), set()),
        _day(date(2002, 2, 19), {"30 Yr"}),
        _day(date(2008, 12, 10), {"3 Mo", "30 Yr"}),
        _day(date(2008, 12, 11), {"30 Yr"}),
    ]
    result = common_tenors(days, TEN)
    assert [t.label for t in result.kept] == [
        "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr",
    ]  # fmt: skip
    dropped = {d.tenor.label: d.first_missing for d in result.dropped}
    assert dropped == {
        "3 Mo": date(2008, 12, 10),
        "20 Yr": date(1993, 9, 30),
        "30 Yr": date(2002, 2, 19),
    }
    assert [d.tenor.label for d in result.dropped] == ["3 Mo", "20 Yr", "30 Yr"]


def test_yield_history_and_pca_refuse_bad_input() -> None:
    days = [_day(date(2008, 12, 9), set()), _day(date(2008, 12, 10), {"3 Mo"})]
    with pytest.raises(ValueError, match=r"2008-12-10.*3 Mo|3 Mo.*2008-12-10"):
        yield_history(days, TEN)
    row = tuple(0.04 for _ in SYN_TENORS)
    with pytest.raises(ValueError, match=r"2020-01-02.*2020-01-03|2020-01-03.*2020-01-02"):
        YieldHistory(
            days=(date(2020, 1, 3), date(2020, 1, 2)), tenors=SYN_TENORS, yields=(row, row)
        )
    short = YieldHistory(
        days=_business_days(date(2020, 1, 2), 60),
        tenors=SYN_TENORS,
        yields=tuple(tuple(0.04 + 1e-4 * ((i * (j + 1)) % 7) for j in range(4)) for i in range(60)),
    )
    one = YieldHistory(days=short.days[:2], tenors=SYN_TENORS, yields=short.yields[:2])
    first, second = (d.isoformat() for d in one.days)
    with pytest.raises(ValueError, match=rf"^1 daily change from {first} to {second} is too few"):
        curve_pca(one)
    with pytest.raises(ValueError, match=r"59.*60"):
        curve_pca(short)


def test_too_few_changes_states_the_facts_without_advice() -> None:
    """The core cannot know whether a longer window exists, so it does not suggest one.

    For a curve day in early 1990 no longer window exists (the stored data starts on
    1990-01-02); the caller, which knows where its data starts, gives the advice.
    """
    row = tuple(0.04 for _ in SYN_TENORS)
    days = _business_days(date(1990, 1, 2), 5)
    with pytest.raises(ValueError, match="too few") as raised:
        curve_pca(YieldHistory(days=days, tenors=SYN_TENORS, yields=tuple(row for _ in days)))
    assert "longer window" not in str(raised.value)
    assert str(raised.value).endswith("at least 60 are needed")


# ---------------------------------------------------------------------------
# par-yield DV01s by the chain rule
# ---------------------------------------------------------------------------

LAST = FIXTURE[-1]
LAST_TEN = TreasuryDay(day=LAST.day, yields={t: LAST.yields[t] for t in TEN})
BUILT = treasury_curve(LAST_TEN, MonotoneConvex())
JACOBIAN = quote_jacobian(BUILT)
H = 1e-6  # the oracle's shift: a hundredth of a basis point


def _bond(maturity: date, coupon: float) -> FixedRateBond:
    issue = date(maturity.year - 40, maturity.month, maturity.day)
    return FixedRateBond.us_treasury(issue_date=issue, maturity_date=maturity, coupon_rate=coupon)


def _rebuilt_price(bond: FixedRateBond, bumps: dict[Tenor, float]) -> float:
    shifted = TreasuryDay(
        day=LAST.day, yields={t: y + bumps.get(t, 0.0) for t, y in LAST_TEN.yields.items()}
    )
    curve = treasury_curve(shifted, MonotoneConvex()).curve
    return dirty_price_from_curve(bond, curve, LAST.day)


@pytest.mark.slow
@pytest.mark.parametrize("maturity", [date(2025, 11, 15), date(2033, 11, 15), date(2048, 11, 15)])
def test_chain_rule_matches_rebuilding_from_bumped_par_yields(maturity: date) -> None:
    bond = _bond(maturity, 0.045)
    dv01s = par_yield_dv01s(bond_curve_pricer(bond, LAST.day), BUILT, JACOBIAN)
    assert [k.pillar_date for k in dv01s] == [t.maturity_from(LAST.day) for t in TEN]
    # A full rebuild per tenor, shifted 0.01 bp so monotone convex stays smooth, per 1 bp.
    rebuilt = [
        (_rebuilt_price(bond, {t: -H}) - _rebuilt_price(bond, {t: H})) / (2.0 * H) * 1e-4
        for t in TEN
    ]
    assert [k.dv01 for k in dv01s] == pytest.approx(rebuilt, abs=1e-6)


@pytest.mark.slow
def test_parallel_par_shift_equals_sum_of_par_dv01s() -> None:
    bond = _bond(date(2033, 11, 15), 0.045)
    dv01s = par_yield_dv01s(bond_curve_pricer(bond, LAST.day), BUILT, JACOBIAN)
    up = _rebuilt_price(bond, dict.fromkeys(TEN, H))
    down = _rebuilt_price(bond, dict.fromkeys(TEN, -H))
    assert sum(k.dv01 for k in dv01s) == pytest.approx((down - up) / (2.0 * H) * 1e-4, abs=1e-6)


# ---------------------------------------------------------------------------
# exposures, the factor hedge, and P&L risk
# ---------------------------------------------------------------------------

FIX_HISTORY = yield_history(FIXTURE, TEN)
FIX_PCA = curve_pca(FIX_HISTORY)


def _par_bond(label: str) -> tuple[KeyRateDuration, ...]:
    tenor = TENORS[label]
    bond = FixedRateBond.us_treasury(
        issue_date=LAST.day,
        maturity_date=tenor.maturity_from(LAST.day),
        coupon_rate=LAST.yields[tenor],
    )
    return par_yield_dv01s(bond_curve_pricer(bond, LAST.day), BUILT, JACOBIAN)


def _position() -> tuple[KeyRateDuration, ...]:
    bond = _bond(date(2036, 11, 15), 0.04)
    return par_yield_dv01s(bond_curve_pricer(bond, LAST.day), BUILT, JACOBIAN)


def test_level_slope_hedge_leaves_no_level_or_slope_exposure() -> None:
    position, two, ten = _position(), _par_bond("2 Yr"), _par_bond("10 Yr")
    hedge = factor_hedge(position, [two, ten], FIX_PCA)
    assert len(hedge.notionals) == 2
    assert hedge.residual_exposures[:2] == pytest.approx((0.0, 0.0), abs=1e-9)
    left = factor_exposures(combined_dv01s(position, [two, ten], hedge.notionals), FIX_PCA)
    assert left[:2] == pytest.approx((0.0, 0.0), abs=1e-9)
    # the system shown on the page: matrix . n = -target
    lhs = np.asarray(hedge.matrix) @ np.asarray(hedge.notionals)
    assert list(lhs) == pytest.approx([-x for x in hedge.target], abs=1e-12)


def test_pnl_volatility_equals_replayed_history() -> None:
    position = _position()
    g = -np.asarray([k.dv01 for k in position])  # price change per +1 bp at each tenor
    pnl = 10_000.0 * np.diff(_matrix(FIX_HISTORY), axis=0) @ g
    assert pnl_volatility(position, FIX_PCA) == pytest.approx(float(np.std(pnl, ddof=1)), rel=1e-9)


def test_exposure_is_the_dot_product_of_dv01s_and_scaled_loadings() -> None:
    v = _loadings()
    pca = curve_pca(_synthetic(v))
    dv01s = tuple(
        KeyRateDuration(pillar_date=date(2030 + i, 1, 1), duration=0.0, dv01=d)
        for i, d in enumerate((0.02, 0.05, 0.08, 0.11))
    )
    d = np.array([0.02, 0.05, 0.08, 0.11])
    expected = [
        -SIGMA[k] * float(d @ (v[:, k] * np.sign(np.dot(pca.loadings[k], v[:, k]))))
        for k in range(3)
    ]
    assert factor_exposures(dv01s, pca) == pytest.approx(expected, abs=1e-12)


def test_nearly_collinear_hedges_are_refused() -> None:
    two = _par_bond("2 Yr")
    twin = tuple(
        KeyRateDuration(pillar_date=k.pillar_date, duration=k.duration, dv01=2.0 * k.dv01)
        for k in two
    )
    with pytest.raises(ValueError, match="cannot be told apart"):
        factor_hedge(_position(), [two, twin], FIX_PCA)


def test_a_factor_with_only_rounding_variance_cannot_be_hedged() -> None:
    """A slope eigenvalue of 1e-14 of level's is rounding noise, not a factor.

    When every yield moves together, only level is real; the slope eigenvalue that
    comes out of the eigensolver is roundoff, and its size and eigenvector differ by
    platform and BLAS build. Hedging against it must be refused outright, rather than
    left to whether that noise happens to make the 2 x 2 system look singular.
    """
    from dataclasses import replace  # noqa: PLC0415

    level = FIX_PCA.eigenvalues[0]
    noise = (level, level * 1e-14, level * 1e-16, *(0.0 for _ in FIX_PCA.eigenvalues[3:]))
    degenerate = replace(FIX_PCA, eigenvalues=noise)
    with pytest.raises(ValueError, match=r"cannot be told apart.*slope"):
        factor_hedge(_position(), [_par_bond("2 Yr"), _par_bond("10 Yr")], degenerate)


def test_mismatched_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match=r"9.*10"):
        factor_exposures(_position()[:9], FIX_PCA)
    with pytest.raises(ValueError, match=r"9.*10"):
        pnl_volatility(_position()[:9], FIX_PCA)


def test_explained_totals_add_up() -> None:
    assert FIX_PCA.explained_first_three == pytest.approx(sum(FIX_PCA.explained[:3]), abs=1e-15)
    assert FIX_PCA.explained_rest == pytest.approx(sum(FIX_PCA.explained[3:]), abs=1e-15)
    assert FIX_PCA.explained_first_three + FIX_PCA.explained_rest == pytest.approx(1.0, abs=1e-12)


def test_combined_dv01s_names_mismatched_pillars() -> None:
    position = _position()
    stray = tuple(
        KeyRateDuration(pillar_date=date(2030, 1, 1), duration=0.0, dv01=1.0) for _ in position
    )
    with pytest.raises(ValueError, match=r"2030-01-01"):
        combined_dv01s(position, [stray], [1.0])
