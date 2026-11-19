"""Price and yield, against golden fixtures and closed-form identities."""

import csv
from datetime import date
from pathlib import Path

import pytest

from bondlab import (
    ActActICMA,
    BusinessDayConvention,
    Compounding,
    DateGeneration,
    FixedRateBond,
    Frequency,
    UnitedStates,
    YieldConvention,
    clean_price_from_yield,
    current_yield,
    dirty_price_from_yield,
    simple_yield,
    treasury_bill,
    yield_from_clean_price,
    yield_from_dirty_price,
)

GOLDEN = Path(__file__).parent / "golden"
STREET = YieldConvention.street(Frequency.SEMIANNUAL)
TRUE = YieldConvention.true_yield(Frequency.SEMIANNUAL)


def _load(name: str) -> list[dict[str, str]]:
    with (GOLDEN / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


PRICE_ROWS = _load("us_treasury_prices.csv")
ACCRUED_ROWS = _load("accrued_interest.csv")


@pytest.mark.golden
@pytest.mark.parametrize("row", PRICE_ROWS, ids=lambda r: f"{r['maturity_date']}@{r['yield']}")
def test_clean_price_matches_golden(row: dict[str, str]) -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date.fromisoformat(row["issue_date"]),
        maturity_date=date.fromisoformat(row["maturity_date"]),
        coupon_rate=float(row["coupon"]),
    )
    settlement = date.fromisoformat(row["settlement"])
    price = clean_price_from_yield(bond, settlement, float(row["yield"]), STREET)
    assert price == pytest.approx(float(row["clean_price"]), abs=1e-10)


@pytest.mark.golden
@pytest.mark.parametrize("row", PRICE_ROWS, ids=lambda r: f"{r['maturity_date']}@{r['yield']}")
def test_yield_recovers_golden_price(row: dict[str, str]) -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date.fromisoformat(row["issue_date"]),
        maturity_date=date.fromisoformat(row["maturity_date"]),
        coupon_rate=float(row["coupon"]),
    )
    settlement = date.fromisoformat(row["settlement"])
    solved = yield_from_clean_price(bond, settlement, float(row["clean_price"]), STREET)
    assert solved == pytest.approx(float(row["yield"]), abs=1e-12)


@pytest.mark.golden
@pytest.mark.parametrize("row", ACCRUED_ROWS, ids=lambda r: r["settlement"])
def test_accrued_interest_matches_golden(row: dict[str, str]) -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date.fromisoformat(row["issue_date"]),
        maturity_date=date.fromisoformat(row["maturity_date"]),
        coupon_rate=float(row["coupon"]),
    )
    settlement = date.fromisoformat(row["settlement"])
    accrued = bond.accrued_interest(settlement)
    assert accrued == pytest.approx(float(row["accrued_interest"]), abs=1e-12)


def test_accrued_interest_is_zero_on_a_coupon_date() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
    )
    assert bond.accrued_interest(date(2024, 8, 15)) == 0.0


def test_par_bond_prices_to_par_at_its_own_coupon() -> None:
    """A closed-form identity: yield equal to coupon gives par on a coupon date."""
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
    )
    assert clean_price_from_yield(bond, date(2024, 2, 15), 0.04, STREET) == pytest.approx(
        100.0, abs=1e-12
    )


def test_dirty_price_exceeds_clean_price_by_accrued_interest() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
    )
    settlement = date(2024, 5, 15)
    clean = clean_price_from_yield(bond, settlement, 0.045, STREET)
    dirty = dirty_price_from_yield(bond, settlement, 0.045, STREET)
    assert dirty - clean == pytest.approx(bond.accrued_interest(settlement), abs=1e-14)


def test_street_and_true_yield_agree_outside_the_final_period() -> None:
    """The two conventions differ only once a single payment date remains."""
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
    )
    settlement = date(2026, 5, 15)
    assert clean_price_from_yield(bond, settlement, 0.045, STREET) == pytest.approx(
        clean_price_from_yield(bond, settlement, 0.045, TRUE), abs=1e-14
    )


def test_street_yield_uses_simple_interest_in_the_final_period() -> None:
    """US Treasury convention: one payment left is discounted simply, not compounded."""
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2026, 8, 15), coupon_rate=0.04
    )
    settlement = date(2026, 5, 15)
    street = clean_price_from_yield(bond, settlement, 0.045, STREET)
    true = clean_price_from_yield(bond, settlement, 0.045, TRUE)
    assert street != true
    # Simple discounting over a partial period is harsher than compounding.
    assert street < true
    # Verified against the closed form: P_dirty = (C + 100) / (1 + y * w / f).
    coupon = 100.0 * 0.04 / 2 * 184 / 184
    remaining = (date(2026, 8, 15) - settlement).days / (date(2026, 8, 15) - date(2026, 2, 15)).days
    expected_dirty = (coupon + 100.0) / (1.0 + 0.045 * remaining / 2)
    assert street + bond.accrued_interest(settlement) == pytest.approx(expected_dirty, abs=1e-10)


def test_ex_dividend_accrued_interest_is_negative_on_a_gilt() -> None:
    """UK DMO: a gilt goes ex-dividend seven business days before a coupon."""
    gilt = FixedRateBond.gilt(
        issue_date=date(2020, 6, 7), maturity_date=date(2030, 6, 7), coupon_rate=0.045
    )
    inside = date(2025, 5, 29)
    assert gilt.is_ex_dividend(inside)
    assert gilt.accrued_interest(inside) < 0.0
    before = date(2025, 5, 20)
    assert not gilt.is_ex_dividend(before)
    assert gilt.accrued_interest(before) > 0.0


def test_ex_dividend_clean_price_exceeds_dirty_price() -> None:
    gilt = FixedRateBond.gilt(
        issue_date=date(2020, 6, 7), maturity_date=date(2030, 6, 7), coupon_rate=0.045
    )
    settlement = date(2025, 5, 29)
    clean = clean_price_from_yield(gilt, settlement, 0.042, STREET)
    dirty = dirty_price_from_yield(gilt, settlement, 0.042, STREET)
    assert clean > dirty


def test_zero_coupon_bond_prices_by_pure_discounting() -> None:
    """A closed-form identity: P = 100 / (1 + y/f)^(f t) with t on the bond's day count."""
    bill = treasury_bill(issue_date=date(2026, 2, 2), maturity_date=date(2026, 8, 3))
    settlement = date(2026, 2, 2)
    convention = YieldConvention(
        compounding=Compounding.SIMPLE,
        frequency=Frequency.SEMIANNUAL,
        simple_final_period=False,
    )
    t = (date(2026, 8, 3) - settlement).days / 360.0
    expected = 100.0 / (1.0 + 0.0425 * t)
    assert dirty_price_from_yield(bill, settlement, 0.0425, convention) == pytest.approx(
        expected, abs=1e-12
    )
    assert bill.accrued_interest(settlement) == 0.0


def test_current_yield_is_annual_coupon_over_clean_price() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
    )
    assert current_yield(bond, date(2024, 5, 15), 80.0) == pytest.approx(4.0 / 80.0, abs=1e-12)


def test_simple_yield_matches_its_closed_form() -> None:
    """JSDA simple yield: (C + (R - P)/n) / P, with n on the bond's day count."""
    bond = FixedRateBond.us_treasury(
        issue_date=date(2025, 2, 15), maturity_date=date(2027, 2, 15), coupon_rate=0.04
    )
    settlement = date(2026, 2, 15)
    price = 99.0
    result = simple_yield(bond, settlement, price)
    n = 1.0
    expected = (4.0 + (100.0 - price) / n) / price
    assert result == pytest.approx(expected, abs=1e-9)


def test_settlement_after_maturity_is_rejected_naming_both_dates() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2026, 2, 15), coupon_rate=0.04
    )
    with pytest.raises(ValueError, match="2027-01-01 is on or after maturity 2026-02-15"):
        clean_price_from_yield(bond, date(2027, 1, 1), 0.04, STREET)


def test_non_positive_price_is_rejected() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
    )
    with pytest.raises(ValueError, match="dirty price must be positive"):
        yield_from_dirty_price(bond, date(2025, 1, 5), -1.0, STREET)


def _custom_bond(
    *,
    maturity: date,
    coupon_rate: float | tuple[float, ...],
    notionals: tuple[float, ...] | None = None,
) -> FixedRateBond:
    """Build a bond with every convention stated, for structures without a preset."""
    return FixedRateBond.create(
        issue_date=date(2024, 2, 15),
        maturity_date=maturity,
        coupon_rate=coupon_rate,
        frequency=Frequency.SEMIANNUAL,
        day_count=ActActICMA(),
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.FOLLOWING,
        termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=True,
        settlement_days=1,
        ex_dividend_days=0,
        face=100.0,
        redemption=100.0,
        notionals=notionals,
    )


def test_step_up_bond_uses_its_per_period_rates() -> None:
    rates = tuple(0.03 + 0.005 * (i // 2) for i in range(6))
    bond = _custom_bond(maturity=date(2027, 2, 15), coupon_rate=rates)
    assert bond.is_step_up
    coupons = [f.amount for f in bond.cashflows().flows if f.rate is not None]
    assert coupons[0] < coupons[-1]
    # Each coupon is N * c_i * tau_i, and tau is exactly 1/2 for every regular ICMA period.
    assert coupons[0] == pytest.approx(100.0 * rates[0] / 2, abs=1e-12)
    assert coupons[-1] == pytest.approx(100.0 * rates[-1] / 2, abs=1e-12)


def test_amortizing_bond_repays_exactly_its_principal() -> None:
    bond = _custom_bond(
        maturity=date(2026, 2, 15), coupon_rate=0.05, notionals=(100.0, 80.0, 60.0, 40.0)
    )
    assert bond.is_amortizing
    principal = sum(f.amount for f in bond.cashflows().flows if f.is_principal)
    assert principal == pytest.approx(100.0, abs=1e-12)


def test_amortizing_coupons_fall_with_the_outstanding_notional() -> None:
    bond = _custom_bond(
        maturity=date(2026, 2, 15), coupon_rate=0.05, notionals=(100.0, 80.0, 60.0, 40.0)
    )
    coupons = [f.amount for f in bond.cashflows().flows if f.rate is not None]
    assert coupons == pytest.approx([2.5, 2.0, 1.5, 1.0], abs=1e-12)


def test_notionals_must_not_increase() -> None:
    with pytest.raises(ValueError, match="non-increasing"):
        _custom_bond(
            maturity=date(2026, 2, 15),
            coupon_rate=0.05,
            notionals=(100.0, 80.0, 90.0, 40.0),
        )


def test_street_convention_does_not_discount_a_long_zero_simply() -> None:
    """Regression: "one payment left" is not the same as "inside the final period".

    Hypothesis found this. A 0% coupon bond has exactly one remaining cashflow from the
    day it is issued, so a rule keyed on "one payment remains" applied simple interest
    over thirty years. Simple discounting has a pole at ``y = -1/t``, which for a
    thirty-year horizon sits at -3.3% -- inside the range of yields that have traded --
    so the price function stopped being monotone and the yield solve could not bracket.
    The rule is keyed on the remaining term being within one coupon period.
    """
    from bondlab.pricing.yield_pricing import discount_terms  # noqa: PLC0415

    long_zero = _custom_bond(maturity=date(2054, 2, 15), coupon_rate=0.0)
    settlement = date(2026, 8, 3)
    terms = discount_terms(long_zero, settlement)
    assert len(terms.payment_dates) == 1
    assert not terms.in_final_period

    # Street and true yield must therefore agree, and the round trip must survive a
    # negative yield.
    for ytm in (-0.015625, -0.005, 0.0, 0.03):
        street = clean_price_from_yield(long_zero, settlement, ytm, STREET)
        true = clean_price_from_yield(long_zero, settlement, ytm, TRUE)
        assert street == pytest.approx(true, rel=1e-15)
        assert street > 0.0
        assert yield_from_clean_price(long_zero, settlement, street, STREET) == pytest.approx(
            ytm, abs=1e-12
        )


def test_short_zero_inside_the_final_period_still_uses_simple_interest() -> None:
    """The other side of the same rule: within one period, street is simple."""
    short_zero = _custom_bond(maturity=date(2026, 8, 15), coupon_rate=0.0)
    settlement = date(2026, 5, 15)
    from bondlab.pricing.yield_pricing import discount_terms  # noqa: PLC0415

    terms = discount_terms(short_zero, settlement)
    assert terms.in_final_period
    assert clean_price_from_yield(short_zero, settlement, 0.04, STREET) != pytest.approx(
        clean_price_from_yield(short_zero, settlement, 0.04, TRUE), rel=1e-12
    )


def test_simple_discounting_past_its_pole_is_rejected_with_the_factor_named() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15), maturity_date=date(2054, 2, 15), coupon_rate=0.04
    )
    convention = YieldConvention(
        compounding=Compounding.SIMPLE,
        frequency=Frequency.SEMIANNUAL,
        simple_final_period=False,
    )
    with pytest.raises(ValueError, match=r"simple-interest factor \(1 \+ y\*t\)"):
        dirty_price_from_yield(bond, date(2026, 8, 3), -0.5, convention)
