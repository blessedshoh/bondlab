"""DV01 and key-rate hedging on the Treasury curve."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import TENORS, parse_treasury_csv, treasury_curve
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.risk.bump import KeyRateDuration, bond_curve_pricer, key_rate_durations
from bondlab.risk.hedge import dv01_hedge, key_rate_hedge, residual_key_rates

GOLDEN = Path(__file__).parent / "golden"
(DAY, _) = parse_treasury_csv((GOLDEN / "treasury_2026_sample.csv").read_text(encoding="utf-8"))
CURVE = treasury_curve(DAY, MonotoneConvex()).curve
SETTLE = DAY.day


def _krds(label: str, coupon: float) -> tuple[KeyRateDuration, ...]:
    bond = FixedRateBond.us_treasury(
        issue_date=SETTLE, maturity_date=TENORS[label].maturity_from(SETTLE), coupon_rate=coupon
    )
    return key_rate_durations(bond_curve_pricer(bond, SETTLE), CURVE)


def _pillar(label: str) -> date:
    return TENORS[label].maturity_from(SETTLE)


def test_dv01_hedge_sign_and_size() -> None:
    assert dv01_hedge(position_dv01=0.085, hedge_dv01=0.017) == pytest.approx(-5.0, rel=1e-15)
    with pytest.raises(ValueError, match="hedge_dv01"):
        dv01_hedge(position_dv01=0.085, hedge_dv01=0.0)


def test_key_rate_hedge_zeroes_hedged_tenors() -> None:
    position = key_rate_durations(
        bond_curve_pricer(
            FixedRateBond.us_treasury(
                issue_date=date(2024, 8, 15), maturity_date=date(2034, 8, 15), coupon_rate=0.04
            ),
            SETTLE,
        ),
        CURVE,
    )
    labels = ["2 Yr", "5 Yr", "10 Yr", "30 Yr"]
    hedges = [_krds(label, DAY.yields[TENORS[label]]) for label in labels]
    result = key_rate_hedge(position, hedges, [_pillar(label) for label in labels])
    residual = dict(result.residual_dv01)
    for label in labels:
        assert residual[_pillar(label)] == pytest.approx(0.0, abs=1e-9), label
    assert result.notionals[2] < 0.0  # sell the 10-year against a long 10-year position


def test_unsolvable_hedges_refused() -> None:
    position = _krds("10 Yr", 0.05)
    two_year = _krds("2 Yr", 0.048)
    with pytest.raises(ValueError, match="one hedge per tenor"):
        key_rate_hedge(position, [two_year], [_pillar("2 Yr"), _pillar("5 Yr")])
    with pytest.raises(ValueError, match="twice"):
        key_rate_hedge(position, [two_year, two_year], [_pillar("2 Yr"), _pillar("2 Yr")])
    with pytest.raises(ValueError, match="singular"):
        key_rate_hedge(position, [two_year, two_year], [_pillar("2 Yr"), _pillar("30 Yr")])
    with pytest.raises(ValueError, match="not a pillar"):
        key_rate_hedge(position, [two_year], [date(2031, 1, 1)])


def test_residual_key_rates_adds_scaled_hedges() -> None:
    position = _krds("10 Yr", 0.05)
    hedge = _krds("10 Yr", DAY.yields[TENORS["10 Yr"]])
    residual = dict(residual_key_rates(position, [hedge], [-1.0]))
    for p, h in zip(position, hedge, strict=True):
        assert residual[p.pillar_date] == pytest.approx(p.dv01 - h.dv01, abs=1e-15)
