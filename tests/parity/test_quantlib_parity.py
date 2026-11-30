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

The oracle bonds are built on the **unadjusted** coupon schedule, for both accrual and
payment. Treasuries accrue between nominal coupon dates (a coupon due on a Sunday still
closes its period on that Sunday), and Street price/yield arithmetic counts periods on the
same nominal dates. Rolling the accrual dates to business days, as an earlier version of
this file did, made QuantLib accrue 167 days instead of 169 across 2026-02-15 (a Sunday,
before Presidents' Day) and disagree with the Treasury's own convention, not with bondlab.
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


def _ql_clean(price: float) -> object:
    """Return a clean price as the oracle takes it: a ``BondPrice`` if QuantLib has one."""
    if hasattr(ql, "BondPrice"):
        return ql.BondPrice(price, ql.BondPrice.Clean)
    return price


def _ql_bond(
    issue: date,
    maturity: date,
    coupon: float,
    frequency: int,
    day_counter: object,
    calendar: object,
    settlement_days: int,
    *,
    payment_convention: object = None,
) -> object:
    """Return the oracle bond: accrual on nominal dates; payments nominal unless told otherwise.

    Yield arithmetic (Street convention) counts periods on nominal dates, so the yield
    tests keep payments unadjusted. Curve pricing discounts each cash flow to the day it
    is actually paid, rolled to a business day, so the curve test passes ``ql.Following``.
    """
    schedule = ql.Schedule(
        _ql_date(issue),
        _ql_date(maturity),
        ql.Period(frequency),
        calendar,
        ql.Unadjusted,  # accrual on nominal coupon dates (see the module notes)
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        True,  # noqa: FBT003 - QuantLib's positional endOfMonth flag
    )
    paid = ql.Unadjusted if payment_convention is None else payment_convention
    return ql.FixedRateBond(settlement_days, 100.0, schedule, [coupon], day_counter, paid)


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
        _ql_clean(clean),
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

    # Issue and maturity are both business days. bondlab's Treasury preset leaves the
    # redemption date unadjusted (a separate, documented convention from the coupons'),
    # and QuantLib has one payment convention for every flow, so a maturity on a weekend
    # would compare that convention choice rather than the z-spread arithmetic.
    reference = date(2026, 8, 4)
    maturity = date(2036, 8, 4)
    # The 12-year pillar keeps the bond's last cash flow (10.008 years out, after two leap
    # days) inside both curves: neither library extrapolates, so neither's extrapolation
    # rule is being compared.
    years = [1, 2, 3, 5, 7, 10, 12]
    zeros = [0.0440, 0.0445, 0.0450, 0.0455, 0.0460, 0.0465, 0.0470]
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
        issue_date=reference, maturity_date=maturity, coupon_rate=0.0455
    )
    price = clean_price_from_curve(bond, curve, reference)

    # The same curve in QuantLib: discount factors e^{-z t} at the same pillars, from 1 at
    # the reference date, interpolated log-linearly. That is exactly LinearOnLogDiscount.
    # (A ZeroCurve with Linear interpolation is linear in the zero rate instead, a
    # different curve between pillars, which an earlier version of this test compared
    # against: it priced the bond about 0.9 bp of spread away.)
    from math import exp  # noqa: PLC0415

    ql.Settings.instance().evaluationDate = _ql_date(reference)
    ql_curve = ql.DiscountCurve(
        [_ql_date(reference), *[_ql_date(reference + timedelta(days=365 * y)) for y in years]],
        [1.0, *[exp(-z * y) for z, y in zip(zeros, years, strict=True)]],
        ql.Actual365Fixed(),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        ql.LogLinear(),
    )
    oracle = _ql_bond(
        reference,
        maturity,
        0.0455,
        2,
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        1,
        payment_convention=ql.Following,  # a curve discounts to the actual payment day
    )
    expected = ql.BondFunctions.zSpread(
        oracle,
        _ql_clean(price),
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
