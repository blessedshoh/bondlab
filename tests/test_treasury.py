"""Treasury par-yield parsing and the Treasury curve.

Fixtures are rows copied verbatim from the U.S. Treasury's daily par yield curve files
(see ``golden/treasury_SOURCE.txt``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import TENORS, parse_treasury_csv, treasury_curve, treasury_quote
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import clean_price_from_curve

GOLDEN = Path(__file__).parent / "golden"


def _load(year: int) -> str:
    return (GOLDEN / f"treasury_{year}_sample.csv").read_text(encoding="utf-8")


def test_parse_1990_has_no_short_bills() -> None:
    days = parse_treasury_csv(_load(1990))
    assert [d.day for d in days] == [date(1990, 12, 31), date(1990, 12, 28)]
    labels = {t.label for t in days[0].yields}
    assert labels == {"3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "30 Yr"}
    assert days[0].yields[TENORS["30 Yr"]] == pytest.approx(0.0826, abs=1e-15)


def test_parse_2004_has_no_30_year() -> None:
    days = parse_treasury_csv(_load(2004))
    assert TENORS["30 Yr"] not in days[0].yields
    assert days[0].yields[TENORS["20 Yr"]] == pytest.approx(0.0485, abs=1e-15)


def test_parse_2026_has_the_six_week_bill() -> None:
    (latest, _) = parse_treasury_csv(_load(2026))
    six_week = TENORS["1.5 Month"]
    assert (six_week.months, six_week.weeks) == (0, 6)
    assert latest.yields[six_week] == pytest.approx(0.0424, abs=1e-15)
    assert len(latest.yields) == 14


def test_tenor_maturities() -> None:
    day = date(2026, 11, 18)
    assert TENORS["1.5 Month"].maturity_from(day) == date(2026, 12, 30)
    assert TENORS["3 Mo"].maturity_from(day) == date(2027, 2, 18)
    assert TENORS["30 Yr"].maturity_from(day) == date(2056, 11, 18)
    assert TENORS["1 Mo"].maturity_from(date(2026, 1, 31)) == date(2026, 2, 28)  # month end


def test_malformed_rows_are_named() -> None:
    with pytest.raises(ValueError, match="line 2"):
        parse_treasury_csv('Date,"1 Mo"\n13/45/2026,4.1\n')
    with pytest.raises(ValueError, match="Date"):
        parse_treasury_csv("<html>Service unavailable</html>")


def test_curve_reprices_par_inputs() -> None:
    (latest, _) = parse_treasury_csv(_load(2026))
    built = treasury_curve(latest, MonotoneConvex())
    assert built.missing == ()
    for tenor, par_yield in latest.yields.items():
        if tenor.months <= 6:
            continue
        bond = FixedRateBond.us_treasury(
            issue_date=latest.day,
            maturity_date=tenor.maturity_from(latest.day),
            coupon_rate=par_yield,
        )
        assert clean_price_from_curve(bond, built.curve, latest.day) == pytest.approx(
            100.0, abs=1e-9
        ), tenor.label


def test_missing_tenors_reported() -> None:
    (day, _) = parse_treasury_csv(_load(2004))
    built = treasury_curve(day, MonotoneConvex())
    assert TENORS["30 Yr"] in built.missing
    assert TENORS["20 Yr"] in built.used
    assert built.curve.pillar_dates[-1] == TENORS["20 Yr"].maturity_from(day.day)


def test_quotes_read_back_from_the_bootstrapped_curve() -> None:
    # treasury_quote inverts how treasury_curve reads each published yield.
    (latest, _) = parse_treasury_csv(_load(2026))
    built = treasury_curve(latest, MonotoneConvex())
    for tenor in built.used:
        assert treasury_quote(built.curve, tenor) == pytest.approx(
            latest.yields[tenor], abs=1e-10
        ), tenor.label
