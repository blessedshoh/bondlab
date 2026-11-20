"""Checks exercises/curves.py against bondlab, on the workbook's cases and a real Treasury curve."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from bondlab import Frequency
from bondlab.curves.interpolation import MonotoneConvex
from bondlab.curves.nelson_siegel import NelsonSiegel
from bondlab.data.treasury import TENORS, parse_treasury_csv, treasury_curve
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.textbook import bootstrap_textbook
from bondlab.risk.bump import KeyRateDuration, bond_curve_pricer, key_rate_durations
from bondlab.risk.hedge import key_rate_hedge
from exercises import curves as mine

FREQ = {1: Frequency.ANNUAL, 2: Frequency.SEMIANNUAL, 4: Frequency.QUARTERLY}
GOLDEN = Path(__file__).parent.parent / "tests" / "golden"
ROWS = list(
    csv.DictReader((GOLDEN / "workbook_basics.csv").read_text(encoding="utf-8").splitlines())
)


def test_bootstrap_matches_the_workbook() -> None:
    rows = [r for r in ROWS if r["model"] == "spot"]
    spots = mine.bootstrap_spots([float(r["coupon"]) for r in rows], 2, 2)
    assert len(spots) == len(rows)
    for spot, row in zip(spots, rows, strict=True):
        assert spot == pytest.approx(float(row["expected"]), abs=5e-6), row["provenance"]


@pytest.mark.parametrize("seed", range(20))
def test_bootstrap_matches_the_engine(seed: int) -> None:
    rng = np.random.default_rng(seed)
    frequency = int(rng.choice([1, 2, 4]))
    count = int(rng.integers(3, 15))
    pars = [
        float(p) for p in np.cumsum(rng.uniform(-0.002, 0.004, count)) + rng.uniform(0.01, 0.06)
    ]
    bills = int(rng.integers(0, 3))
    expected = bootstrap_textbook(pars, FREQ[frequency], bill_periods=bills)
    assert mine.bootstrap_spots(pars, frequency, bills) == pytest.approx(list(expected), rel=1e-10)


@pytest.mark.parametrize("seed", range(20))
def test_nelson_siegel_matches_the_engine(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    b0, b1, b2 = rng.uniform(0.01, 0.07), rng.uniform(-0.04, 0.04), rng.uniform(-0.05, 0.05)
    decay = float(rng.uniform(0.1, 2.0))
    curve = NelsonSiegel(beta0=float(b0), beta1=float(b1), beta2=float(b2), decay=decay)
    for t in (0.0, 0.25, 1.0, 5.0, 10.0, 30.0):
        ours = mine.nelson_siegel_zero(t, float(b0), float(b1), float(b2), decay)
        assert ours == pytest.approx(curve.zero_rate(t), rel=1e-12, abs=1e-15), t


(DAY, _) = parse_treasury_csv((GOLDEN / "treasury_2026_sample.csv").read_text(encoding="utf-8"))
CURVE = treasury_curve(DAY, MonotoneConvex()).curve


def _krds(maturity_label: str, coupon: float) -> tuple[KeyRateDuration, ...]:
    bond = FixedRateBond.us_treasury(
        issue_date=DAY.day,
        maturity_date=TENORS[maturity_label].maturity_from(DAY.day),
        coupon_rate=coupon,
    )
    return key_rate_durations(bond_curve_pricer(bond, DAY.day), CURVE)


@pytest.mark.parametrize(
    "labels",
    [["10 Yr"], ["2 Yr", "10 Yr"], ["2 Yr", "5 Yr", "10 Yr", "30 Yr"], ["3 Yr", "7 Yr", "20 Yr"]],
)
def test_hedge_amounts_match_the_engine(labels: list[str]) -> None:
    position = _krds("10 Yr", 0.04)
    hedges = [_krds(label, DAY.yields[TENORS[label]]) for label in labels]
    pillars = [TENORS[label].maturity_from(DAY.day) for label in labels]
    expected = key_rate_hedge(position, hedges, pillars).notionals

    at = {k.pillar_date: k.dv01 for k in position}
    columns = [{k.pillar_date: k.dv01 for k in h} for h in hedges]
    b = [at[p] for p in pillars]
    a = [[column[p] for column in columns] for p in pillars]
    assert mine.hedge_amounts(b, a) == pytest.approx(list(expected), rel=1e-10)


def test_hedge_amounts_refuse_hedges_that_cannot_be_told_apart() -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - any message will do
        mine.hedge_amounts([1.0, 2.0], [[1.0, 2.0], [2.0, 4.0]])
