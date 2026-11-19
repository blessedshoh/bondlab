"""Par yields read off a curve, spread pricing, and the cashflow table behind a price."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from bondlab.conventions.quoting import Compounding
from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import TENORS, parse_treasury_csv, treasury_curve, treasury_par_yield
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import (
    cashflow_table,
    clean_price_from_curve,
    clean_price_from_curve_with_spread,
    dirty_price_from_curve,
)
from bondlab.pricing.spreads import z_spread
from bondlab.time.frequency import Frequency

GOLDEN = Path(__file__).parent / "golden"
(DAY, _) = parse_treasury_csv((GOLDEN / "treasury_2026_sample.csv").read_text(encoding="utf-8"))
CURVE = treasury_curve(DAY, MonotoneConvex()).curve
TEN_YEAR = FixedRateBond.us_treasury(
    issue_date=date(2024, 8, 15), maturity_date=date(2034, 8, 15), coupon_rate=0.04
)
SETTLE = TEN_YEAR.settlement_date(DAY.day)


@pytest.mark.parametrize("label", ["2 Yr", "5 Yr", "10 Yr", "30 Yr"])
def test_par_yield_recovers_the_input_par_yields(label: str) -> None:
    maturity = TENORS[label].maturity_from(DAY.day)
    assert treasury_par_yield(CURVE, maturity) == pytest.approx(
        DAY.yields[TENORS[label]], abs=1e-10
    )


def test_par_yield_refuses_a_maturity_before_the_curve() -> None:
    with pytest.raises(ValueError, match="after the curve's reference date"):
        treasury_par_yield(CURVE, DAY.day)


def test_zero_spread_is_the_curve_price() -> None:
    plain = clean_price_from_curve(TEN_YEAR, CURVE, SETTLE)
    spread = clean_price_from_curve_with_spread(
        TEN_YEAR,
        CURVE,
        SETTLE,
        0.0,
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
    )
    assert spread == pytest.approx(plain, abs=1e-12)


def test_spread_pricing_inverts_the_z_spread() -> None:
    price = clean_price_from_curve_with_spread(
        TEN_YEAR,
        CURVE,
        SETTLE,
        0.0125,
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
    )
    recovered = z_spread(
        TEN_YEAR,
        CURVE,
        SETTLE,
        price,
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
    )
    assert recovered == pytest.approx(0.0125, abs=1e-10)


def test_cashflow_table_sums_to_the_dirty_price() -> None:
    rows = cashflow_table(
        TEN_YEAR,
        CURVE,
        SETTLE,
        spread=0.0,
        compounding=Compounding.COMPOUNDED,
        frequency=Frequency.SEMIANNUAL,
    )
    assert rows[0].payment_date > SETTLE
    assert sum(row.present_value for row in rows) == pytest.approx(
        dirty_price_from_curve(TEN_YEAR, CURVE, SETTLE), abs=1e-10
    )
    for row in rows:
        assert row.present_value == pytest.approx(row.amount * row.discount_factor, rel=1e-14)
        # Discounted to settlement, as the engine values a trade: df(t) / df(settlement).
        assert row.discount_factor == pytest.approx(
            CURVE.df(row.payment_date) / CURVE.df(SETTLE), rel=1e-14
        )
    assert rows[-1].amount == pytest.approx(102.0, abs=1e-12)  # last coupon plus principal


def test_cashflow_table_with_a_spread_sums_to_the_spread_price() -> None:
    semi, compounded = Frequency.SEMIANNUAL, Compounding.COMPOUNDED
    rows = cashflow_table(
        TEN_YEAR, CURVE, SETTLE, spread=0.01, compounding=compounded, frequency=semi
    )
    clean = clean_price_from_curve_with_spread(
        TEN_YEAR, CURVE, SETTLE, 0.01, compounding=compounded, frequency=semi
    )
    total = sum(row.present_value for row in rows)
    assert total == pytest.approx(clean + TEN_YEAR.accrued_interest(SETTLE), abs=1e-10)
