"""The fixed income lab's routes: JSON in, engine numbers out, nothing computed in between.

Each golden case goes through the route and must equal the engine function's own
answer for the same inputs exactly, and the workbook's value within its tolerance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from bondlab.data.treasury import parse_treasury_csv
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
