"""The fixed income lab's routes: JSON in, engine numbers out, nothing computed in between.

Each golden case goes through the route and must equal the engine function's own
answer for the same inputs exactly, and the workbook's value within its tolerance.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import TENORS, TreasuryDay, parse_treasury_csv, treasury_curve
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.risk.bump import bond_curve_pricer
from bondlab.risk.factors import curve_pca, par_yield_dv01s, quote_jacobian, yield_history
from bondlab.ui.payloads import PayloadError
from bondlab.ui.service import handle

GOLDEN = Path(__file__).parent / "golden"
(DAY, _) = parse_treasury_csv((GOLDEN / "treasury_2026_sample.csv").read_text(encoding="utf-8"))
CURVE_INPUT = {
    "day": DAY.day.isoformat(),
    "yields": {tenor.label: value * 100.0 for tenor, value in DAY.yields.items()},
    "scheme": "MonotoneConvex",
}
TEN_YEAR = {"preset": "UST", "coupon": 4.0, "maturity": "2036-11-15"}


def _map(value: object) -> Mapping[str, object]:
    assert isinstance(value, Mapping)
    return value


def _list(value: object) -> Sequence[object]:
    assert isinstance(value, list)
    return value


def _num(value: object) -> float:
    assert isinstance(value, float | int)
    return float(value)


def test_treasury_curve_route() -> None:
    out = handle("treasury-curve", CURVE_INPUT)
    assert out["missing"] == []
    pillars = _list(out["pillars"])
    assert len(pillars) == 14
    ten = next(_map(p) for p in pillars if _map(p)["tenor"] == "10 Yr")
    assert _num(ten["parYield"]) == pytest.approx(5.07, abs=1e-12)
    grid = [_map(g) for g in _list(out["grid"])]
    assert grid
    assert all(set(g) >= {"years", "zero", "zeroContinuous", "forward", "par"} for g in grid)
    ten_par = min(grid, key=lambda g: abs(_num(g["years"]) - 10.0))
    assert _num(ten_par["par"]) == pytest.approx(
        5.07, abs=0.02
    )  # par curve passes near its own input
    nelson = _map(out["nelsonSiegel"])
    assert {"beta0", "beta1", "beta2", "decay", "grid"} <= set(nelson)


def test_bond_route_prices_off_the_curve() -> None:
    out = handle("bond", {"curve": CURVE_INPUT, "bond": TEN_YEAR, "mode": "curve", "spreadBp": 0})
    assert {
        "cleanPrice",
        "dirtyPrice",
        "accrued",
        "yield",
        "zSpreadBp",
        "macaulay",
        "modified",
        "convexity",
        "dv01",
    } <= set(out)
    assert _num(out["zSpreadBp"]) == pytest.approx(0.0, abs=1e-8)
    rows = [_map(r) for r in _list(out["cashflows"])]
    assert sum(_num(r["presentValue"]) for r in rows) == pytest.approx(
        _num(out["dirtyPrice"]), abs=1e-9
    )
    keys = [_map(k) for k in _list(out["keyRates"])]
    assert {k["tenor"] for k in keys} >= {"2 Yr", "10 Yr", "30 Yr"}


def test_bond_route_round_trips_price_and_yield() -> None:
    priced = handle("bond", {"curve": CURVE_INPUT, "bond": TEN_YEAR, "mode": "yield", "yield": 4.5})
    back = handle(
        "bond",
        {
            "curve": CURVE_INPUT,
            "bond": TEN_YEAR,
            "mode": "price",
            "cleanPrice": priced["cleanPrice"],
        },
    )
    assert _num(back["yield"]) == pytest.approx(4.5, abs=1e-10)
    assert _num(back["zSpreadBp"]) == pytest.approx(_num(priced["zSpreadBp"]), abs=1e-6)


def test_bond_past_the_curve_refused() -> None:
    long_bond = {"preset": "UST", "coupon": 4.0, "maturity": "2066-11-15"}
    with pytest.raises(PayloadError, match=r"2066-11-15.*2056-11-18"):
        handle("bond", {"curve": CURVE_INPUT, "bond": long_bond, "mode": "curve", "spreadBp": 0})


def test_hedge_route_key_rate() -> None:
    out = handle(
        "hedge",
        {
            "curve": CURVE_INPUT,
            "position": TEN_YEAR,
            "faceAmount": 1_000_000,
            "mode": "key-rate",
            "hedgeTenors": ["2 Yr", "5 Yr", "10 Yr", "30 Yr"],
        },
    )
    hedges = [_map(h) for h in _list(out["hedges"])]
    assert [h["tenor"] for h in hedges] == ["2 Yr", "5 Yr", "10 Yr", "30 Yr"]
    after = {_map(k)["tenor"]: _num(_map(k)["after"]) for k in _list(out["keyRates"])}
    for tenor in ("2 Yr", "5 Yr", "10 Yr", "30 Yr"):
        assert after[tenor] == pytest.approx(0.0, abs=1e-6)


def test_hedge_route_dv01() -> None:
    out = handle(
        "hedge",
        {
            "curve": CURVE_INPUT,
            "position": TEN_YEAR,
            "faceAmount": 1_000_000,
            "mode": "dv01",
            "hedgeTenors": ["10 Yr"],
        },
    )
    (hedge,) = [_map(h) for h in _list(out["hedges"])]
    assert _num(hedge["face"]) < 0.0
    assert _num(out["netDv01"]) == pytest.approx(0.0, abs=1e-6)


def test_hedge_face_is_in_the_same_units_as_the_position_face() -> None:
    # A 10-year 4% hedged with the on-the-run 10-year: their DV01s per 100 face are within
    # a few percent of each other, so the hedge face must be close to the position face.
    out = handle(
        "hedge",
        {
            "curve": CURVE_INPUT,
            "position": TEN_YEAR,
            "faceAmount": 1_000_000,
            "mode": "dv01",
            "hedgeTenors": ["10 Yr"],
        },
    )
    (hedge,) = [_map(h) for h in _list(out["hedges"])]
    assert -1_100_000 < _num(hedge["face"]) < -900_000


def test_hedge_route_refuses_unsolvable() -> None:
    with pytest.raises(
        PayloadError, match=r"one hedge per tenor|twice|singular|not a pillar|exactly one"
    ):
        handle(
            "hedge",
            {
                "curve": CURVE_INPUT,
                "position": TEN_YEAR,
                "faceAmount": 100,
                "mode": "dv01",
                "hedgeTenors": ["2 Yr", "5 Yr"],
            },
        )


@pytest.mark.parametrize(
    ("inputs", "field", "expected", "tolerance"),
    [
        (
            {"model": "price", "face": 100, "coupon": 0, "years": 20, "frequency": 1, "ytm": 10},
            "price",
            14.8643628024,
            1e-8,
        ),
        (
            {"model": "duration", "face": 100, "coupon": 8, "years": 20, "frequency": 1, "ytm": 2},
            "macaulay",
            13.2935006610,
            1e-6,
        ),
        (
            {
                "model": "tangent",
                "face": 100,
                "coupon": 5,
                "years": 50,
                "frequency": 1,
                "ytm": 5,
                "shift": -4,
            },
            "durationConvexityEstimate",
            218.1544763487,
            1e-6,
        ),
    ],
)
def test_basics_route_matches_the_workbook(
    inputs: dict[str, object], field: str, expected: float, tolerance: float
) -> None:
    out = handle("basics", inputs)
    assert _num(out[field]) == pytest.approx(expected, abs=tolerance)


def test_basics_paths_and_bootstrap() -> None:
    path = handle(
        "basics",
        {
            "model": "time-path",
            "face": 100,
            "lowCoupon": 4,
            "highCoupon": 12,
            "years": 20,
            "frequency": 1,
            "ytm": 8,
        },
    )
    rows = [_map(r) for r in _list(path["path"])]
    assert _num(rows[0]["low"]) == pytest.approx(60.7274103702, abs=1e-8)
    assert _num(rows[0]["high"]) == pytest.approx(139.2725896297, abs=1e-8)
    change = handle(
        "basics",
        {
            "model": "yield-change",
            "face": 100,
            "coupon": 2,
            "years": 20,
            "frequency": 1,
            "ytm": 8,
            "newYtm": 2,
            "yearOfChange": 7,
        },
    )
    actual = [_num(_map(r)["actual"]) for r in _list(change["path"])]
    assert actual[7] == pytest.approx(100.0, abs=1e-8)
    spots = handle(
        "basics",
        {
            "model": "bootstrap",
            "parYields": [5, 5.25, 5.8, 6, 6.2, 6.5],
            "frequency": 2,
            "billPeriods": 2,
        },
    )
    assert [round(_num(s), 6) for s in _list(spots["spots"])][:3] == [5.0, 5.25, 5.818668]


def test_unknown_basics_model_lists_the_known_ones() -> None:
    with pytest.raises(PayloadError, match="tangent"):
        handle("basics", {"model": "nope"})


def test_rate_tree_route_matches_the_workbook() -> None:
    out = handle(
        "rate-tree",
        {
            "volatility": 10,
            "lowestRates": [3.5, 4.07361919503, 3.24627558493],
            "face": 100,
            "coupon": 4,
            "years": 3,
            "option": "call",
            "strike": 100,
            "firstExerciseYear": 1,
        },
    )
    assert _num(out["value"]) == pytest.approx(99.8150009406, abs=1e-9)
    assert len(_list(out["nodes"])) == 3
    fitted = handle(
        "rate-tree",
        {
            "volatility": 10,
            "parYields": [3.5, 4.2, 4.7],
            "face": 100,
            "coupon": 4.7,
            "years": 3,
            "option": "none",
            "firstExerciseYear": 1,
        },
    )
    assert _num(fitted["straightValue"]) == pytest.approx(100.0, abs=1e-9)


def test_convertible_route_matches_the_workbook() -> None:
    out = handle(
        "convertible",
        {
            "face": 1000,
            "coupon": 10,
            "conversionRatio": 15,
            "years": 3,
            "couponOnConversion": True,
            "stockPrice": 100,
            "volatility": 20,
            "rate": 5,
            "dividendYield": 9,
        },
    )
    assert _num(out["value"]) == pytest.approx(1504.0110866921, abs=1e-8)
    today = _map(_list(_list(out["nodes"])[0])[0])
    assert today["converts"] is False


CONVERTIBLE = {
    "face": 1000,
    "coupon": 10,
    "conversionRatio": 15,
    "years": 3,
    "couponOnConversion": True,
    "stockPrice": 100,
    "volatility": 20,
    "rate": 5,
    "dividendYield": 9,
}


def test_oversized_requests_are_refused_before_any_work() -> None:
    # Each would otherwise hold the shared API's one CPU for seconds and answer in megabytes.
    with pytest.raises(PayloadError, match=r"years.*between 1 and 100"):
        handle("convertible", {**CONVERTIBLE, "years": 3000})
    with pytest.raises(PayloadError, match=r"lowestRates.*30"):
        handle(
            "rate-tree",
            {
                "volatility": 10,
                "lowestRates": [3.0] * 31,
                "face": 100,
                "coupon": 4,
                "years": 3,
                "option": "none",
                "firstExerciseYear": 1,
            },
        )
    with pytest.raises(PayloadError, match="years"):
        handle(
            "basics",
            {"model": "time-path", "face": 100, "lowCoupon": 4, "highCoupon": 12, "years": 1000}
            | {"frequency": 1, "ytm": 8},
        )


def test_non_finite_and_out_of_range_numbers_are_refused() -> None:
    with pytest.raises(PayloadError, match="face"):
        handle("convertible", {**CONVERTIBLE, "face": float("nan")})
    with pytest.raises(PayloadError, match="volatility"):
        handle("convertible", {**CONVERTIBLE, "volatility": 1e5})
    with pytest.raises(PayloadError, match="coupon"):
        handle(
            "basics",
            {"model": "price", "face": 100, "coupon": -1, "years": 5} | {"frequency": 1, "ytm": 5},
        )
    with pytest.raises(PayloadError, match="10 Yr"):
        handle("treasury-curve", {**CURVE_INPUT, "yields": {"10 Yr": float("inf")}})


def test_a_price_no_yield_can_reach_is_a_422_not_a_crash() -> None:
    # A bond a week from maturity at 90 needs a yield the solver cannot bracket.
    with pytest.raises(
        PayloadError, match=r"no yield or spread in range gives a clean price of 90"
    ):
        handle(
            "bond",
            {
                "curve": CURVE_INPUT,
                "bond": {**TEN_YEAR, "maturity": "2026-11-25"},
                "mode": "price",
                "cleanPrice": 90,
            },
        )


def test_nelson_siegel_overlay_is_on_the_zero_line_basis() -> None:
    # The chart's zero line is semiannually compounded; the overlay must be too, or the
    # compounding gap (about 6 bp at 5%) reads as fitting error.
    out = handle("treasury-curve", CURVE_INPUT)
    for point in _list(_map(out["nelsonSiegel"])["grid"]):
        row = _map(point)
        continuous = _num(row["zeroContinuous"]) / 100.0
        assert _num(row["zero"]) == pytest.approx(200.0 * (math.exp(continuous / 2.0) - 1.0))


# ---------------------------------------------------------------------------
# curve factors
# ---------------------------------------------------------------------------

PCA_LABELS = ["3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr"]
PCA_DAYS = sorted(
    parse_treasury_csv((GOLDEN / "treasury_2019_2023_pca.csv").read_text(encoding="utf-8")),
    key=lambda d: d.day,
)[-260:]


def _history(rows: list[list[float | None]] | None = None) -> dict[str, object]:
    table: list[list[float | None]] = rows or [
        [d.yields[TENORS[label]] * 100.0 for label in PCA_LABELS] for d in PCA_DAYS
    ]
    return {"days": [d.day.isoformat() for d in PCA_DAYS], "tenors": PCA_LABELS, "yields": table}


def _pca_payload(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "history": _history(),
        "scheme": "MonotoneConvex",
        "position": {"preset": "UST", "coupon": 4.0, "maturity": "2033-11-15"},
        "faceAmount": 1_000_000,
        "hedgeTenors": ["2 Yr", "10 Yr"],
    }
    payload.update(changes)
    return payload


def _without(label: str, *, everywhere: bool) -> list[list[float | None]]:
    col = PCA_LABELS.index(label)
    rows: list[list[float | None]] = [
        [d.yields[TENORS[lab]] * 100.0 for lab in PCA_LABELS] for d in PCA_DAYS
    ]
    for i, row in enumerate(rows):
        if everywhere or i == 100:
            row[col] = None
    return rows


def test_pca_route_returns_the_engine_numbers() -> None:
    out = handle("pca", _pca_payload())
    expected = curve_pca(yield_history(PCA_DAYS, [TENORS[label] for label in PCA_LABELS]))
    assert out["eigenvalues"] == list(expected.eigenvalues)
    assert sum(_num(x) for x in _list(out["explained"])) == pytest.approx(1.0, abs=1e-12)
    assert out["observations"] == 259
    assert out["day"] == PCA_DAYS[-1].day.isoformat()
    assert out["from"] == PCA_DAYS[0].day.isoformat()
    assert [_map(t)["tenor"] for t in _list(out["tenors"])] == PCA_LABELS
    assert out["dropped"] == []
    moves = _map(out["moves"])
    assert len(_list(moves["days"])) == len(_list(moves["level"])) == 259
    position = _map(out["position"])
    rows = [_map(r) for r in _list(position["rows"])]
    assert [r["name"] for r in rows] == ["unhedged", "dv01", "key-rate", "level-slope"]
    level_slope = [_num(x) for x in _list(rows[3]["exposures"])]
    assert level_slope[:2] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert len(_list(rows[1]["hedges"])) == 1
    assert _map(_list(rows[1]["hedges"])[0])["tenor"] == "10 Yr"  # nearest the 2033 bond
    assert _num(rows[3]["dailyRisk"]) < _num(rows[0]["dailyRisk"])


def test_dropped_tenors_are_named() -> None:
    out = handle("pca", _pca_payload(history=_history(_without("20 Yr", everywhere=False))))
    assert out["dropped"] == [{"tenor": "20 Yr", "firstMissing": PCA_DAYS[100].day.isoformat()}]
    assert "20 Yr" not in [_map(t)["tenor"] for t in _list(out["tenors"])]


def test_bond_beyond_the_kept_curve_gets_a_problem_not_an_error() -> None:
    out = handle(
        "pca",
        _pca_payload(
            history=_history(_without("30 Yr", everywhere=True)),
            position={"preset": "UST", "coupon": 4.0, "maturity": "2051-11-15"},
        ),
    )
    assert out["eigenvalues"]
    problem = str(_map(out["position"])["problem"])
    assert "2051" in problem


def test_dropped_hedge_tenor_gets_a_problem() -> None:
    out = handle("pca", _pca_payload(history=_history(_without("10 Yr", everywhere=False))))
    problem = str(_map(out["position"])["problem"])
    assert "10 Yr" in problem
    assert "['" not in problem  # written for a reader, not as a Python list
    assert "1 Yr, 2 Yr" in problem


def test_collinear_hedges_get_a_problem() -> None:
    # Every tenor moves by exactly the same amount every day: only the level factor is
    # real, so no pair of hedges can be told apart by level and slope.
    flat: list[list[float | None]] = [
        [4.0 + 0.01 * ((i * 7) % 13)] * len(PCA_LABELS) for i in range(len(PCA_DAYS))
    ]
    out = handle("pca", _pca_payload(history=_history(flat), hedgeTenors=["1 Yr", "2 Yr"]))
    assert "cannot be told apart" in str(_map(out["position"])["problem"])


def test_pca_route_bounds() -> None:
    def refused(payload: dict[str, object]) -> None:
        with pytest.raises(PayloadError):
            handle("pca", payload)

    many = {"days": ["2020-01-01"] * 2701, "tenors": PCA_LABELS, "yields": [[4.0] * 10] * 2701}
    refused(_pca_payload(history=many))
    wide = _history()
    wide["tenors"] = [*PCA_LABELS, "1 Mo"]
    refused(_pca_payload(history=wide))
    refused(_pca_payload(hedgeTenors=["10 Yr"]))
    refused(_pca_payload(hedgeTenors=["1 Mo", "10 Yr"]))
    refused(_pca_payload(hedgeTenors=["10 Yr", "10 Yr"]))
    hot = _history()
    rows = list(_list(hot["yields"]))
    rows[5] = [99.0] * 10
    hot["yields"] = rows
    refused(_pca_payload(history=hot))
    assert handle("pca", _pca_payload(position=None))["position"] is None


def test_matured_bond_gets_a_problem_and_the_pca_still_shows() -> None:
    out = handle(
        "pca", _pca_payload(position={"preset": "UST", "coupon": 4.0, "maturity": "2023-02-15"})
    )
    assert out["eigenvalues"]
    assert "2023-02-15" in str(_map(out["position"])["problem"])
    with pytest.raises(PayloadError, match="preset"):
        handle(
            "pca",
            _pca_payload(position={"preset": "NOPE", "coupon": 4.0, "maturity": "2030-02-15"}),
        )


def test_pca_route_returns_the_variance_totals_it_draws() -> None:
    out = handle("pca", _pca_payload())
    explained = [_num(x) for x in _list(out["explained"])]
    assert _num(out["explainedFirstThree"]) == pytest.approx(sum(explained[:3]), abs=1e-12)
    assert _num(out["explainedRest"]) == pytest.approx(sum(explained[3:]), abs=1e-12)


def _hedge_dv01s(label: str) -> list[float]:
    # Rebuilt here exactly as the route builds them, to check the rows hit their own targets.
    last = PCA_DAYS[-1]
    tenors = [TENORS[lab] for lab in PCA_LABELS]
    built = treasury_curve(
        TreasuryDay(day=last.day, yields={t: last.yields[t] for t in tenors}), MonotoneConvex()
    )
    bond = FixedRateBond.us_treasury(
        issue_date=last.day,
        maturity_date=TENORS[label].maturity_from(last.day),
        coupon_rate=last.yields[TENORS[label]],
    )
    jac = quote_jacobian(built)
    return [k.dv01 for k in par_yield_dv01s(bond_curve_pricer(bond, last.day), built, jac)]


def test_dv01_and_key_rate_rows_hit_their_own_targets() -> None:
    position = _map(handle("pca", _pca_payload())["position"])
    pos = [_num(_map(d)["dv01"]) for d in _list(position["dv01s"])]  # dollars per bp, for the face
    rows = [_map(r) for r in _list(position["rows"])]
    hedges = {label: _hedge_dv01s(label) for label in ("2 Yr", "10 Yr")}

    def faces(row: Mapping[str, object]) -> dict[str, float]:
        return {str(_map(h)["tenor"]): _num(_map(h)["face"]) for h in _list(row["hedges"])}

    # DV01 row: the parallel par DV01 nets to zero.
    dv01_faces = faces(rows[1])
    net = sum(pos) + sum(f / 100.0 * sum(hedges[t]) for t, f in dv01_faces.items())
    assert net == pytest.approx(0.0, abs=1e-6)
    # Key-rate row: zero par DV01 at the two hedge pillars.
    kr_faces = faces(rows[2])
    for label in ("2 Yr", "10 Yr"):
        i = PCA_LABELS.index(label)
        left = pos[i] + sum(f / 100.0 * hedges[t][i] for t, f in kr_faces.items())
        assert left == pytest.approx(0.0, abs=1e-6), label
