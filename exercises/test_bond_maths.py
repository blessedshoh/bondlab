"""Checks exercises/bond_maths.py against bondlab, on the workbook's cases and on random bonds."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from bondlab import Frequency
from bondlab.pricing.textbook import tangent_estimates, textbook_price, textbook_risk
from exercises import bond_maths as mine

FREQ = {1: Frequency.ANNUAL, 2: Frequency.SEMIANNUAL, 4: Frequency.QUARTERLY, 12: Frequency.MONTHLY}
GOLDEN = Path(__file__).parent.parent / "tests" / "golden" / "workbook_basics.csv"
ROWS = list(csv.DictReader(GOLDEN.read_text(encoding="utf-8").splitlines()))


def _case(row: dict[str, str]) -> tuple[float, float, int, int, float]:
    return (
        float(row["face"]),
        float(row["coupon"]),
        int(row["years"]),
        int(row["frequency"]),
        float(row["ytm"]),
    )


def _random_bond(seed: int) -> tuple[float, float, int, int, float]:
    rng = np.random.default_rng(seed)
    face = float(rng.choice([100.0, 1000.0]))
    coupon = float(rng.uniform(0.0, 0.12))
    years = int(rng.integers(1, 40))
    frequency = int(rng.choice([1, 2, 4, 12]))
    ytm = float(rng.uniform(0.001, 0.15))
    return face, coupon, years, frequency, ytm


def _engine_risk(face: float, coupon: float, years: int, frequency: int, ytm: float):  # noqa: ANN202
    return textbook_risk(
        face=face, coupon_rate=coupon, years=years, frequency=FREQ[frequency], ytm=ytm
    )


@pytest.mark.parametrize(
    "row", [r for r in ROWS if r["model"] == "price"], ids=lambda r: r["provenance"]
)
def test_price_matches_the_workbook(row: dict[str, str]) -> None:
    assert mine.price(*_case(row)) == pytest.approx(float(row["expected"]), abs=1e-8)


@pytest.mark.parametrize("seed", range(20))
def test_price_matches_the_engine(seed: int) -> None:
    face, coupon, years, frequency, ytm = _random_bond(seed)
    expected = textbook_price(
        face=face, coupon_rate=coupon, years=years, frequency=FREQ[frequency], ytm=ytm
    )
    assert mine.price(face, coupon, years, frequency, ytm) == pytest.approx(expected, rel=1e-10)


def test_durations_match_the_workbook() -> None:
    mac = next(r for r in ROWS if r["model"] == "macaulay")
    mod = next(r for r in ROWS if r["model"] == "modified")
    assert mine.macaulay_duration(*_case(mac)) == pytest.approx(float(mac["expected"]), abs=1e-6)
    assert mine.modified_duration(*_case(mod)) == pytest.approx(float(mod["expected"]), abs=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_durations_and_convexity_match_the_engine(seed: int) -> None:
    bond = _random_bond(100 + seed)
    risk = _engine_risk(*bond)
    assert mine.macaulay_duration(*bond) == pytest.approx(risk.macaulay_duration, rel=1e-9)
    assert mine.modified_duration(*bond) == pytest.approx(risk.modified_duration, rel=1e-9)
    assert mine.convexity(*bond) == pytest.approx(risk.convexity, rel=1e-9)


def test_tangent_matches_the_workbook() -> None:
    cells = {r["model"]: r for r in ROWS if r["model"].startswith("tangent_")}
    row = cells["tangent_price"]
    duration, with_convexity, true_price = mine.tangent_estimates(*_case(row), float(row["extra"]))
    assert duration == pytest.approx(
        float(cells["tangent_duration_estimate"]["expected"]), abs=1e-6
    )
    assert with_convexity == pytest.approx(
        float(cells["tangent_duration_convexity_estimate"]["expected"]), abs=1e-6
    )
    assert true_price == pytest.approx(float(cells["tangent_true"]["expected"]), abs=1e-8)


@pytest.mark.parametrize("seed", range(20))
def test_tangent_matches_the_engine(seed: int) -> None:
    face, coupon, years, frequency, ytm = _random_bond(200 + seed)
    shift = float(np.random.default_rng(seed).uniform(-0.03, 0.03))
    expected = tangent_estimates(
        face=face, coupon_rate=coupon, years=years, frequency=FREQ[frequency], ytm=ytm, shift=shift
    )
    ours = mine.tangent_estimates(face, coupon, years, frequency, ytm, shift)
    assert ours[0] == pytest.approx(expected.duration_estimate, rel=1e-9)
    assert ours[1] == pytest.approx(expected.duration_convexity_estimate, rel=1e-9)
    assert ours[2] == pytest.approx(expected.true_price, rel=1e-10)
