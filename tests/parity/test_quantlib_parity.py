"""QuantLib cross-validation.

QuantLib is a **test oracle only**. It is a dev-only dependency in the ``parity`` group,
it is imported nowhere outside this directory, and nothing in ``src/bondlab`` wraps it.
Every test here is marked ``parity`` and excluded from the default run.

Install the oracle with::

    .venv/Scripts/python -m pip install QuantLib

and run with::

    .venv/Scripts/python -m pytest -m parity

Where the two libraries disagree by construction the test says so rather than loosening
a tolerance silently: QuantLib's ``BondFunctions.yield_`` defaults to a compounded
convention throughout, so the comparison is made against ``YieldConvention.true_yield``
rather than ``street``, which differs inside the final coupon period.
"""

from datetime import date
from typing import Protocol

import pytest

from bondlab import (
    Compounding,
    DayCount,
    FixedRateBond,
    Frequency,
    YieldConvention,
    analytic_risk,
    clean_price_from_yield,
    yield_from_clean_price,
)

ql = pytest.importorskip("QuantLib", reason="QuantLib is an optional parity-only oracle")

pytestmark = pytest.mark.parity

# QuantLib publishes no type stubs and Invariant 2 forbids `# type: ignore`, so the
# oracle is held as an untyped module and its objects cross this file's own function
# boundaries as `object`. Nothing in `src/bondlab` sees any of it.

PRICE_TOLERANCE = 1e-8
YIELD_TOLERANCE = 1e-10


class _DayCounterLike(Protocol):
    """The one method this file calls on a QuantLib day counter.

    A local structural type rather than a `# type: ignore`. QuantLib publishes no stubs,
    and Invariant 2 has no exception for test code -- so where the oracle's interface is
    needed, it is declared.
    """

    def yearFraction(self, start: object, end: object) -> float:  # noqa: N802
        """QuantLib's spelling."""
        ...


def _ql_date(d: date) -> object:
    return ql.Date(d.day, d.month, d.year)


def _ql_bond(
    issue: date,
    maturity: date,
    coupon: float,
    frequency: int,
    day_counter: object,
    calendar: object,
    settlement_days: int,
) -> object:
    schedule = ql.Schedule(
        _ql_date(issue),
        _ql_date(maturity),
        ql.Period(frequency),
        calendar,
        ql.Following,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        True,  # noqa: FBT003 - QuantLib's positional endOfMonth flag
    )
    return ql.FixedRateBond(settlement_days, 100.0, schedule, [coupon], day_counter)


TREASURY_CASES = [
    (date(2024, 2, 15), date(2034, 2, 15), 0.04, date(2026, 8, 3), 0.045),
    (date(2020, 6, 30), date(2050, 6, 30), 0.0225, date(2026, 8, 3), 0.0455),
    (date(2024, 1, 31), date(2029, 1, 31), 0.045, date(2026, 5, 15), 0.038),
    (date(2008, 2, 15), date(2018, 2, 15), 0.0575, date(2013, 2, 15), 0.045),
]


@pytest.mark.parametrize(("issue", "maturity", "coupon", "settle", "ytm"), TREASURY_CASES)
def test_accrued_interest_parity(
    issue: date, maturity: date, coupon: float, settle: date, ytm: float
) -> None:
    del ytm
    bond = FixedRateBond.us_treasury(issue_date=issue, maturity_date=maturity, coupon_rate=coupon)
    oracle = _ql_bond(
        issue,
        maturity,
        coupon,
        2,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        1,
    )
    expected = ql.BondFunctions.accruedAmount(oracle, _ql_date(settle))
    assert bond.accrued_interest(settle) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(("issue", "maturity", "coupon", "settle", "ytm"), TREASURY_CASES)
def test_clean_price_parity(
    issue: date, maturity: date, coupon: float, settle: date, ytm: float
) -> None:
    bond = FixedRateBond.us_treasury(issue_date=issue, maturity_date=maturity, coupon_rate=coupon)
    oracle = _ql_bond(
        issue,
        maturity,
        coupon,
        2,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        1,
    )
    expected = ql.BondFunctions.cleanPrice(
        oracle,
        ytm,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.Compounded,
        ql.Semiannual,
        _ql_date(settle),
    )
    ours = clean_price_from_yield(
        bond, settle, ytm, YieldConvention.true_yield(Frequency.SEMIANNUAL)
    )
    assert ours == pytest.approx(expected, abs=PRICE_TOLERANCE)


@pytest.mark.parametrize(("issue", "maturity", "coupon", "settle", "ytm"), TREASURY_CASES)
def test_yield_parity(issue: date, maturity: date, coupon: float, settle: date, ytm: float) -> None:
    bond = FixedRateBond.us_treasury(issue_date=issue, maturity_date=maturity, coupon_rate=coupon)
    convention = YieldConvention.true_yield(Frequency.SEMIANNUAL)
    clean = clean_price_from_yield(bond, settle, ytm, convention)
    oracle = _ql_bond(
        issue,
        maturity,
        coupon,
        2,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        1,
    )
    expected = ql.BondFunctions.bondYield(
        oracle,
        clean,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.Compounded,
        ql.Semiannual,
        _ql_date(settle),
    )
    ours = yield_from_clean_price(bond, settle, clean, convention)
    assert ours == pytest.approx(expected, abs=YIELD_TOLERANCE)


@pytest.mark.parametrize(("issue", "maturity", "coupon", "settle", "ytm"), TREASURY_CASES)
def test_duration_and_convexity_parity(
    issue: date, maturity: date, coupon: float, settle: date, ytm: float
) -> None:
    bond = FixedRateBond.us_treasury(issue_date=issue, maturity_date=maturity, coupon_rate=coupon)
    convention = YieldConvention.true_yield(Frequency.SEMIANNUAL)
    risk = analytic_risk(bond, settle, ytm, convention)

    oracle = _ql_bond(
        issue,
        maturity,
        coupon,
        2,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        1,
    )
    rate = ql.InterestRate(ytm, ql.ActualActual(ql.ActualActual.ISMA), ql.Compounded, ql.Semiannual)
    expected_modified = ql.BondFunctions.duration(
        oracle, rate, ql.Duration.Modified, _ql_date(settle)
    )
    expected_macaulay = ql.BondFunctions.duration(
        oracle, rate, ql.Duration.Macaulay, _ql_date(settle)
    )
    expected_convexity = ql.BondFunctions.convexity(oracle, rate, _ql_date(settle))

    assert risk.modified_duration == pytest.approx(expected_modified, abs=1e-8)
    assert risk.macaulay_duration == pytest.approx(expected_macaulay, abs=1e-8)
    assert risk.convexity == pytest.approx(expected_convexity, abs=1e-6)


DAY_COUNT_MATRIX = [
    ("Thirty360", ql.Thirty360(ql.Thirty360.BondBasis)),
    ("ThirtyE360", ql.Thirty360(ql.Thirty360.European)),
    ("Act360", ql.Actual360()),
    ("Act365Fixed", ql.Actual365Fixed()),
    ("ActActISDA", ql.ActualActual(ql.ActualActual.ISDA)),
]

DATE_PAIRS = [
    (date(2007, 1, 15), date(2007, 7, 15)),
    (date(2007, 8, 31), date(2008, 2, 29)),
    (date(2007, 2, 28), date(2007, 8, 31)),
    (date(2008, 2, 29), date(2009, 2, 28)),
    (date(2003, 11, 1), date(2004, 5, 1)),
    (date(2019, 12, 31), date(2020, 12, 31)),
]


@pytest.mark.parametrize(("name", "oracle"), DAY_COUNT_MATRIX, ids=lambda x: str(x)[:24])
@pytest.mark.parametrize(("start", "end"), DATE_PAIRS)
def test_day_count_parity(name: str, oracle: _DayCounterLike, start: date, end: date) -> None:
    import bondlab  # noqa: PLC0415

    day_count: DayCount = getattr(bondlab, name)()
    expected = oracle.yearFraction(_ql_date(start), _ql_date(end))
    assert day_count.year_fraction(start, end, None) == pytest.approx(expected, abs=1e-14)


def test_z_spread_parity() -> None:
    """Z-spread against QuantLib's own zero-spreaded term structure."""
    from datetime import timedelta  # noqa: PLC0415

    from bondlab import (  # noqa: PLC0415
        Act365Fixed,
        DiscountCurve,
        LinearOnLogDiscount,
        clean_price_from_curve,
        z_spread,
    )

    reference = date(2026, 8, 3)
    years = [1, 2, 3, 5, 7, 10]
    zeros = [0.0440, 0.0445, 0.0450, 0.0455, 0.0460, 0.0465]
    curve = DiscountCurve.from_zero_rates(
        reference_date=reference,
        pillar_dates=[reference + timedelta(days=365 * y) for y in years],
        zero_rates=zeros,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=LinearOnLogDiscount(),
    )
    bond = FixedRateBond.us_treasury(
        issue_date=reference, maturity_date=date(2036, 8, 3), coupon_rate=0.0455
    )
    price = clean_price_from_curve(bond, curve, reference)

    ql.Settings.instance().evaluationDate = _ql_date(reference)
    ql_curve = ql.ZeroCurve(
        [_ql_date(reference), *[_ql_date(reference + timedelta(days=365 * y)) for y in years]],
        [zeros[0], *zeros],
        ql.Actual365Fixed(),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        ql.Linear(),
        ql.Continuous,
        ql.Annual,
    )
    oracle = _ql_bond(
        reference,
        date(2036, 8, 3),
        0.0455,
        2,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        1,
    )
    expected = ql.BondFunctions.zSpread(
        oracle,
        price,
        ql_curve,
        ql.Actual365Fixed(),
        ql.Continuous,
        ql.Annual,
        _ql_date(reference),
    )
    ours = z_spread(
        bond,
        curve,
        reference,
        price,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    )
    assert ours == pytest.approx(expected, abs=1e-8)
