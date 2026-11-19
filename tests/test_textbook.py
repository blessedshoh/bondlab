"""Textbook bonds and the owner's coursework models, pinned to the coursework workbook.

Every expected value comes from ``FixedIncomeDeriv_ All_Models.xlsm`` (the cell is in
the ``provenance`` column of ``golden/workbook_basics.csv``), an external source in the
sense of the engineering contract: the workbook was built independently, in Excel.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest

from bondlab import Frequency
from bondlab.instruments.textbook import textbook_bond
from bondlab.pricing.textbook import (
    bootstrap_textbook,
    price_path,
    tangent_estimates,
    textbook_price,
    textbook_risk,
)

GOLDEN = Path(__file__).parent / "golden" / "workbook_basics.csv"
ISSUE = date(2026, 1, 1)


def _rows(model: str) -> list[dict[str, str]]:
    with GOLDEN.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["model"] == model]


@pytest.mark.parametrize("row", _rows("price"), ids=lambda r: r["provenance"].split(", ")[1])
def test_workbook_prices(row: dict[str, str]) -> None:
    price = textbook_price(
        face=float(row["face"]),
        coupon_rate=float(row["coupon"]),
        years=int(row["years"]),
        frequency=Frequency(int(row["frequency"])),
        ytm=float(row["ytm"]),
    )
    assert price == pytest.approx(float(row["expected"]), abs=float(row["tolerance"]))


@pytest.mark.parametrize("model", ["macaulay", "modified"])
def test_workbook_durations(model: str) -> None:
    (row,) = _rows(model)
    risk = textbook_risk(
        face=float(row["face"]),
        coupon_rate=float(row["coupon"]),
        years=int(row["years"]),
        frequency=Frequency(int(row["frequency"])),
        ytm=float(row["ytm"]),
    )
    value = risk.macaulay_duration if model == "macaulay" else risk.modified_duration
    assert value == pytest.approx(float(row["expected"]), abs=float(row["tolerance"]))


def test_workbook_tangent() -> None:
    estimate = tangent_estimates(
        face=100.0, coupon_rate=0.05, years=50, frequency=Frequency.ANNUAL, ytm=0.05, shift=-0.04
    )
    fields = {
        "tangent_price": estimate.price,
        "tangent_modified": estimate.modified_duration,
        "tangent_convexity": estimate.convexity,
        "tangent_duration_estimate": estimate.duration_estimate,
        "tangent_duration_convexity_estimate": estimate.duration_convexity_estimate,
        "tangent_true": estimate.true_price,
    }
    for model, value in fields.items():
        (row,) = _rows(model)
        assert value == pytest.approx(float(row["expected"]), abs=float(row["tolerance"])), model
    # Tangency!D27 and D28: the errors as fractions of the true price.
    assert estimate.error_duration == pytest.approx(-0.32619094231, abs=1e-8)
    assert estimate.error_duration_convexity == pytest.approx(-0.15043742231, abs=1e-8)


def test_workbook_bootstrap() -> None:
    rows = _rows("spot")
    # The workbook treats the 6-month and 1-year maturities as bills: their yields are spot rates.
    spots = bootstrap_textbook(
        [float(r["coupon"]) for r in rows], Frequency.SEMIANNUAL, bill_periods=2
    )
    assert len(spots) == len(rows)
    for spot, row in zip(spots, rows, strict=True):
        assert spot == pytest.approx(float(row["expected"]), abs=float(row["tolerance"])), row[
            "provenance"
        ]


def test_price_path_one_price_per_year_left() -> None:
    path = price_path(
        face=100.0, coupon_rate=0.04, years=20, frequency=Frequency.ANNUAL, ytm_by_year=[0.08] * 20
    )
    assert len(path) == 20
    assert path[0] == pytest.approx(60.7274103702, abs=1e-8)  # Time path!E26
    assert path[-1] == pytest.approx(96.2962962963, abs=1e-8)  # Time path!E45: one year left


def test_yield_change_path() -> None:
    yields = [0.08] * 7 + [0.02] * 13  # Yield Change: yield falls to the coupon rate from year 7
    path = price_path(
        face=100.0, coupon_rate=0.02, years=20, frequency=Frequency.ANNUAL, ytm_by_year=yields
    )
    assert path[0] == pytest.approx(41.0911155553, abs=1e-8)  # Yield Change!H23
    assert path[7] == pytest.approx(100.0, abs=1e-8)  # Yield Change!H30


def test_textbook_bond_has_no_accrued() -> None:
    bond = textbook_bond(
        face=100.0, coupon_rate=0.05, years=10, frequency=Frequency.SEMIANNUAL, issue_date=ISSUE
    )
    assert bond.accrued_interest(ISSUE) == 0.0
    assert len(bond.schedule.periods) == 20


def test_face_scales_the_price() -> None:
    small = textbook_price(
        face=100.0, coupon_rate=0.05, years=5, frequency=Frequency.ANNUAL, ytm=0.04
    )
    large = textbook_price(
        face=1000.0, coupon_rate=0.05, years=5, frequency=Frequency.ANNUAL, ytm=0.04
    )
    assert large == pytest.approx(10 * small, rel=1e-14)


def test_bad_inputs_are_named() -> None:
    with pytest.raises(ValueError, match="years"):
        price_path(
            face=100.0, coupon_rate=0.05, years=0, frequency=Frequency.ANNUAL, ytm_by_year=[]
        )
    with pytest.raises(ValueError, match="face"):
        price_path(
            face=-100.0,
            coupon_rate=0.05,
            years=5,
            frequency=Frequency.ANNUAL,
            ytm_by_year=[0.05] * 5,
        )
    with pytest.raises(ValueError, match="ytm_by_year"):
        price_path(
            face=100.0,
            coupon_rate=0.05,
            years=5,
            frequency=Frequency.ANNUAL,
            ytm_by_year=[0.05] * 3,
        )
