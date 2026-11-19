"""Request payload to core call, and core result to response payload.

This module **computes nothing**. Every number it returns comes from
:mod:`bondlab.pricing`, :mod:`bondlab.risk`, :mod:`bondlab.curves`, or
:mod:`bondlab.models`; the only work done here is translating JSON into the explicit
convention objects the core insists on, and translating the results back.

That constraint is the point. If a formula appeared here it would be a second
implementation with no tests behind it, which is exactly how a UI starts reporting
different numbers from the library it sits on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import TypeVar

from bondlab.conventions.quoting import Compounding, YieldConvention
from bondlab.conventions.registry import CALENDARS, DAY_COUNTS, MARKETS
from bondlab.curves.bootstrap import BondQuote, BootstrapInstrument, DepositQuote, bootstrap
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.curves.interpolation import (
    InterpolationScheme,
    LinearOnLogDiscount,
    LinearOnZeroRate,
    MonotoneConvex,
    MonotoneCubicSpline,
    NaturalCubicSpline,
)
from bondlab.curves.nelson_siegel import NelsonSiegel
from bondlab.instruments.callable_bond import CallableBond
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.markets.uzbekistan import (
    UZ_COUPON_PERIOD_DAYS,
    UZ_NOMINAL_SUM,
    UZ_SETTLEMENT_DAYS,
    uz_bill_price_from_yield,
    uz_bill_yield_from_price,
    uz_treasury_bond,
    uz_yield_convention,
)
from bondlab.models.hull_white import HullWhite1F
from bondlab.models.oas import (
    build_lattice_for,
    effective_convexity,
    effective_duration,
    lattice_dirty_price,
    oas_from_clean_price,
)
from bondlab.pricing.curve_pricing import clean_price_from_curve
from bondlab.pricing.spreads import z_spread
from bondlab.pricing.yield_pricing import (
    clean_price_from_yield,
    current_yield,
    dirty_price_from_yield,
    yield_from_clean_price,
)
from bondlab.risk.analytic import analytic_risk, pv01
from bondlab.risk.bump import bond_curve_pricer, key_rate_durations
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration
from bondlab.ui.lab_service import ROUTES as LAB_ROUTES
from bondlab.ui.payloads import (
    PayloadError,
    as_mapping,
    field_bool,
    field_date,
    field_float,
    field_int,
    field_sequence,
    field_str,
    optional_date,
    optional_float,
)

__all__ = ["handle"]

_SCHEMES: Mapping[str, InterpolationScheme] = {
    "LinearOnLogDiscount": LinearOnLogDiscount(),
    "LinearOnZeroRate": LinearOnZeroRate(),
    "MonotoneConvex": MonotoneConvex(),
    "NaturalCubicSpline": NaturalCubicSpline(),
    "MonotoneCubicSpline": MonotoneCubicSpline(),
}

_FREQUENCIES: Mapping[str, Frequency] = {
    "ONCE": Frequency.ONCE,
    "ANNUAL": Frequency.ANNUAL,
    "SEMIANNUAL": Frequency.SEMIANNUAL,
    "QUARTERLY": Frequency.QUARTERLY,
    "MONTHLY": Frequency.MONTHLY,
}

_CONVENTIONS: Mapping[str, BusinessDayConvention] = {c.value: c for c in BusinessDayConvention}

_COMPOUNDINGS: Mapping[str, Compounding] = {c.value: c for c in Compounding}

# Reported alongside the numbers: an effective convexity without its bump size is not a
# number a desk can use. See `bondlab.models.oas.effective_convexity`.
_DURATION_BUMP = 1e-4
_CONVEXITY_BUMP = 50e-4


def handle(route: str, payload: Mapping[str, object]) -> Mapping[str, object]:
    """Dispatch an API route. Raises :class:`PayloadError` for an unknown route."""
    handlers = {
        "reference": _reference,
        "price": _price,
        "curve": _curve,
        "oas": _oas,
        "uzbekistan": _uzbekistan,
        **LAB_ROUTES,
    }
    handler = handlers.get(route)
    if handler is None:
        known = ", ".join(sorted(handlers))
        msg = f"unknown route {route!r}; this build serves: {known}"
        raise PayloadError(msg)
    return handler(payload)


# ---------------------------------------------------------------------------
# reference data
# ---------------------------------------------------------------------------


def _reference(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Return the convention registry, so the UI never hard-codes a market."""
    del payload
    return {
        "markets": [
            {
                "code": code,
                "name": bundle.name,
                "currency": bundle.currency,
                "frequency": bundle.frequency.name,
                "dayCount": bundle.day_count.name,
                "calendar": bundle.calendar.name,
                "businessDayConvention": bundle.business_day_convention.value,
                "terminationConvention": bundle.termination_business_day_convention.value,
                "dateGeneration": bundle.date_generation.value,
                "endOfMonth": bundle.end_of_month,
                "settlementDays": bundle.settlement_days,
                "exDividendDays": bundle.ex_dividend_days,
                "yieldQuoted": bundle.yield_convention.description,
                "describe": [list(pair) for pair in bundle.describe()],
            }
            for code, bundle in MARKETS.items()
        ],
        "dayCounts": sorted(DAY_COUNTS),
        "calendars": sorted(CALENDARS),
        "frequencies": list(_FREQUENCIES),
        "businessDayConventions": list(_CONVENTIONS),
        "schemes": list(_SCHEMES),
    }


# ---------------------------------------------------------------------------
# bond pricing
# ---------------------------------------------------------------------------


def _build_bond(spec: Mapping[str, object]) -> FixedRateBond:
    """Build a bond from either a named market bundle or fully explicit conventions."""
    issue = field_date(spec, "issueDate")
    maturity = field_date(spec, "maturityDate")
    coupon = field_float(spec, "couponRate") / 100.0
    first_coupon = optional_date(spec, "firstCouponDate")
    penultimate = optional_date(spec, "penultimateCouponDate")
    redemption = optional_float(spec, "redemption")

    market = spec.get("market")
    if isinstance(market, str) and market in MARKETS:
        return MARKETS[market].build(
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=coupon,
            redemption=redemption if redemption is not None else 100.0,
            first_coupon_date=first_coupon,
            penultimate_coupon_date=penultimate,
        )

    return FixedRateBond.create(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=_lookup(_FREQUENCIES, field_str(spec, "frequency"), "frequency"),
        day_count=_lookup(DAY_COUNTS, field_str(spec, "dayCount"), "dayCount"),
        calendar=_lookup(CALENDARS, field_str(spec, "calendar"), "calendar"),
        business_day_convention=_lookup(
            _CONVENTIONS, field_str(spec, "businessDayConvention"), "businessDayConvention"
        ),
        termination_business_day_convention=_lookup(
            _CONVENTIONS, field_str(spec, "terminationConvention"), "terminationConvention"
        ),
        date_generation=DateGeneration(field_str(spec, "dateGeneration")),
        end_of_month=field_bool(spec, "endOfMonth"),
        settlement_days=field_int(spec, "settlementDays"),
        ex_dividend_days=field_int(spec, "exDividendDays"),
        face=100.0,
        redemption=redemption if redemption is not None else 100.0,
        first_coupon_date=first_coupon,
        penultimate_coupon_date=penultimate,
    )


def _yield_convention(spec: Mapping[str, object], bond: FixedRateBond) -> YieldConvention:
    style = str(spec.get("yieldConvention", "street"))
    if style == "true":
        return YieldConvention.true_yield(bond.frequency)
    if style == "continuous":
        return YieldConvention.continuous()
    return YieldConvention.street(bond.frequency)


def _price(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Price a bond from a yield, or solve the yield from a price."""
    spec = as_mapping(payload.get("bond", {}), what="field 'bond'")
    bond = _build_bond(spec)
    settlement = field_date(payload, "settlement")
    convention = _yield_convention(payload, bond)

    quoted_price = optional_float(payload, "cleanPrice")
    quoted_yield = optional_float(payload, "yieldPercent")
    if quoted_price is None and quoted_yield is None:
        msg = "supply either cleanPrice or yieldPercent; neither was provided"
        raise PayloadError(msg)

    if quoted_price is not None:
        ytm = yield_from_clean_price(bond, settlement, quoted_price, convention)
    else:
        ytm = (quoted_yield or 0.0) / 100.0

    clean = clean_price_from_yield(bond, settlement, ytm, convention)
    dirty = dirty_price_from_yield(bond, settlement, ytm, convention)
    risk = analytic_risk(bond, settlement, ytm, convention)

    return {
        "settlement": settlement.isoformat(),
        "conventionDescription": convention.description,
        "accruedInterest": bond.accrued_interest(settlement),
        "cleanPrice": clean,
        "dirtyPrice": dirty,
        "yieldPercent": ytm * 100.0,
        "currentYieldPercent": current_yield(bond, settlement, clean) * 100.0,
        "macaulayDuration": risk.macaulay_duration,
        "modifiedDuration": risk.modified_duration,
        "dv01": risk.dv01,
        "pv01": pv01(bond, settlement, ytm, convention),
        "convexity": risk.convexity,
        "isExDividend": bond.is_ex_dividend(settlement),
        "isAmortizing": bond.is_amortizing,
        "isStepUp": bond.is_step_up,
        "schedule": _schedule_rows(bond, settlement),
        "priceYieldCurve": _price_yield_curve(bond, settlement, convention, ytm),
        "terms": _terms(bond),
    }


def _terms(bond: FixedRateBond) -> Sequence[Sequence[str]]:
    return [
        ["Issue date", bond.issue_date.isoformat()],
        ["Maturity", bond.maturity_date.isoformat()],
        ["Frequency", bond.frequency.name.title()],
        ["Day count", bond.day_count.name],
        ["Calendar", bond.calendar.name],
        ["Settlement", f"T+{bond.settlement_days}"],
        [
            "Ex-dividend",
            f"{bond.ex_dividend_days} business days" if bond.ex_dividend_days else "none",
        ],
        ["Periods", str(len(bond.schedule.periods))],
    ]


def _schedule_rows(bond: FixedRateBond, settlement: date) -> Sequence[Mapping[str, object]]:
    return [
        {
            "accrualStart": period.accrual_start.isoformat(),
            "accrualEnd": period.accrual_end.isoformat(),
            "paymentDate": period.payment_date.isoformat(),
            "rate": bond.coupon_rates[index] * 100.0,
            "notional": bond.notionals[index],
            "coupon": bond.period_coupon(index),
            "isStub": period.is_stub,
            "isPast": period.accrual_end <= settlement,
        }
        for index, period in enumerate(bond.schedule.periods)
    ]


def _price_yield_curve(
    bond: FixedRateBond, settlement: date, convention: YieldConvention, centre: float
) -> Sequence[Mapping[str, float]]:
    """Sample the price/yield relationship for the chart. Pure repricing, no fitting."""
    points: list[Mapping[str, float]] = []
    low = max(centre - 0.03, -0.02)
    high = centre + 0.03
    steps = 60
    for index in range(steps + 1):
        y = low + (high - low) * index / steps
        points.append(
            {
                "yieldPercent": y * 100.0,
                "cleanPrice": clean_price_from_yield(bond, settlement, y, convention),
            }
        )
    return points


# ---------------------------------------------------------------------------
# curve bootstrap
# ---------------------------------------------------------------------------


def _curve(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Bootstrap a curve from deposits and par bonds and report it."""
    reference = field_date(payload, "referenceDate")
    scheme = _lookup(_SCHEMES, str(payload.get("scheme", "MonotoneConvex")), "scheme")
    day_count = _lookup(DAY_COUNTS, str(payload.get("dayCount", "ACT/365F")), "dayCount")

    instruments: list[BootstrapInstrument] = []
    for raw in field_sequence(payload, "deposits"):
        item = as_mapping(raw, what="deposit")
        instruments.append(
            DepositQuote(
                maturity_date=field_date(item, "maturityDate"),
                rate=field_float(item, "rate") / 100.0,
                day_count=_lookup(DAY_COUNTS, str(item.get("dayCount", "ACT/360")), "dayCount"),
            )
        )
    for raw in field_sequence(payload, "bonds"):
        item = as_mapping(raw, what="bond quote")
        bond = MARKETS[str(item.get("market", "UST"))].build(
            issue_date=reference,
            maturity_date=field_date(item, "maturityDate"),
            coupon_rate=field_float(item, "couponRate") / 100.0,
        )
        instruments.append(
            BondQuote(
                bond=bond,
                clean_price=field_float(item, "cleanPrice"),
                settlement_date=reference,
            )
        )

    curve = bootstrap(
        reference_date=reference,
        day_count=day_count,
        scheme=scheme,
        instruments=instruments,
    )
    return {
        "referenceDate": reference.isoformat(),
        "scheme": scheme.name,
        "pillars": _pillar_rows(curve),
        "samples": _curve_samples(curve),
        "repriceError": max(abs(i.pricing_error(curve)) for i in instruments),
    }


def _pillar_rows(curve: DiscountCurve) -> Sequence[Mapping[str, object]]:
    return [
        {
            "date": pillar.isoformat(),
            "years": curve.time_to(pillar),
            "discountFactor": curve.df(pillar),
            "zeroContinuous": curve.zero_rate(
                pillar, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
            )
            * 100.0,
            "zeroSemiannual": curve.zero_rate(
                pillar, compounding=Compounding.COMPOUNDED, frequency=Frequency.SEMIANNUAL
            )
            * 100.0,
        }
        for pillar in curve.pillar_dates
    ]


def _curve_samples(curve: DiscountCurve) -> Sequence[Mapping[str, float]]:
    horizon = (curve.pillar_dates[-1] - curve.reference_date).days
    samples: list[Mapping[str, float]] = []
    steps = 120
    for index in range(1, steps + 1):
        offset = max(int(horizon * index / steps), 1)
        d = curve.reference_date + timedelta(days=offset)
        nxt = d + timedelta(days=30)
        samples.append(
            {
                "years": curve.time_to(d),
                "zeroPercent": curve.zero_rate(
                    d, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
                )
                * 100.0,
                "forwardPercent": curve.forward_rate(
                    d, nxt, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
                )
                * 100.0,
                "discountFactor": curve.df(d),
            }
        )
    return samples


# ---------------------------------------------------------------------------
# callable bonds and OAS
# ---------------------------------------------------------------------------


def _oas(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Value a callable bond on a Hull-White lattice and solve its OAS."""
    reference = field_date(payload, "referenceDate")
    flat_zero = field_float(payload, "flatZeroPercent") / 100.0
    curve = _flat_curve(reference, flat_zero, payload)

    spec = as_mapping(payload.get("bond", {}), what="field 'bond'")
    underlying = _build_bond({**spec, "market": spec.get("market", "UST")})

    model = HullWhite1F(
        curve=curve,
        mean_reversion=field_float(payload, "meanReversion"),
        volatility=field_float(payload, "volatilityPercent") / 100.0,
    )

    strike = field_float(payload, "callPrice")
    first_call = field_date(payload, "firstCallDate")
    style = str(payload.get("exerciseStyle", "bermudan"))
    if style == "american":
        bond = CallableBond.american_callable(underlying, first_call, strike)
    else:
        call_dates = tuple(
            d
            for d in underlying.schedule.accrual_dates
            if first_call <= d < underlying.maturity_date
        )
        if not call_dates:
            msg = (
                f"no coupon date falls in [{first_call}, {underlying.maturity_date}); a "
                f"Bermudan schedule needs at least one exercise date"
            )
            raise PayloadError(msg)
        bond = CallableBond.bermudan_callable(underlying, call_dates, strike)

    steps = field_int(payload, "stepsPerYear")
    lattice = build_lattice_for(bond, model, steps_per_year=steps)

    market_price = optional_float(payload, "marketCleanPrice")
    oas = (
        oas_from_clean_price(bond, lattice, reference, market_price)
        if market_price is not None
        else 0.0
    )
    valuation = lattice_dirty_price(bond, lattice, reference, oas)
    option_free_clean = clean_price_from_curve(underlying, curve, reference)

    return {
        "oasBasisPoints": oas * 1e4,
        "cleanPrice": valuation.clean_price,
        "dirtyPrice": valuation.dirty_price,
        "optionFreeCleanPrice": option_free_clean,
        "optionValue": valuation.option_value,
        "exerciseProbability": valuation.exercise_probability,
        "effectiveDuration": effective_duration(
            bond, model, reference, oas, bump=_DURATION_BUMP, steps_per_year=steps
        ),
        "effectiveDurationBumpBp": _DURATION_BUMP * 1e4,
        "effectiveConvexity": effective_convexity(
            bond, model, reference, oas, bump=_CONVEXITY_BUMP, steps_per_year=steps
        ),
        "effectiveConvexityBumpBp": _CONVEXITY_BUMP * 1e4,
        "latticeSlices": lattice.slice_count,
        "latticeMaxNodes": max(lattice.node_count(m) for m in range(lattice.slice_count)),
        "calibrationError": max(
            abs(lattice.discount_factor(m) - curve.df(lattice.dates[m]))
            for m in range(lattice.slice_count)
        ),
        "keyRates": [
            {"date": k.pillar_date.isoformat(), "duration": k.duration, "dv01": k.dv01}
            for k in key_rate_durations(bond_curve_pricer(underlying, reference), curve)
        ],
        "zSpreadBasisPoints": z_spread(
            underlying,
            curve,
            reference,
            market_price if market_price is not None else valuation.clean_price,
            compounding=Compounding.CONTINUOUS,
            frequency=Frequency.ANNUAL,
        )
        * 1e4,
    }


def _flat_curve(reference: date, zero: float, payload: Mapping[str, object]) -> DiscountCurve:
    slope = optional_float(payload, "slopePercent") or 0.0
    years = (0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30)
    return DiscountCurve.from_zero_rates(
        reference_date=reference,
        pillar_dates=[reference + timedelta(days=int(365 * y)) for y in years],
        zero_rates=[zero + slope / 100.0 * (y / 30.0) for y in years],
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=DAY_COUNTS["ACT/365F"],
        scheme=MonotoneConvex(),
    )


_T = TypeVar("_T")


def _lookup(table: Mapping[str, _T], key: str, field: str) -> _T:
    value = table.get(key)
    if value is None:
        known = ", ".join(sorted(table))
        msg = f"unknown {field} {key!r}; available: {known}"
        raise PayloadError(msg)
    return value


# ---------------------------------------------------------------------------
# Uzbek government securities (UMFS)
# ---------------------------------------------------------------------------

_UZ_CURVE_TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)


def _uzbekistan(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Value an Uzbek treasury bond or bill against the CBU Nelson-Siegel curve.

    The bond schedule comes from the market module's 182-day roll, not a calendar-month
    one, and the curve from the four Nelson-Siegel parameters the Central Bank publishes.
    """
    settlement = field_date(payload, "settlement")
    instrument = str(payload.get("instrument", "bond"))

    curve_spec = as_mapping(payload.get("curve", {}), what="field curve")
    model = NelsonSiegel(
        beta0=field_float(curve_spec, "beta0") / 100.0,
        beta1=field_float(curve_spec, "beta1") / 100.0,
        beta2=field_float(curve_spec, "beta2") / 100.0,
        decay=field_float(curve_spec, "decay"),
    )

    common: dict[str, object] = {
        "instrument": instrument,
        "settlement": settlement.isoformat(),
        "nominalSum": UZ_NOMINAL_SUM,
        "settlementDays": UZ_SETTLEMENT_DAYS,
        "couponPeriodDays": UZ_COUPON_PERIOD_DAYS,
        "curveParameters": [list(pair) for pair in model.describe()],
        "curvePillars": [
            {
                "years": years,
                "zeroPercent": model.zero_rate(years) * 100.0,
                "forwardPercent": model.instantaneous_forward(years) * 100.0,
                "parPercent": model.par_yield(years) * 100.0,
                "discountFactor": model.discount_factor(years),
            }
            for years in _UZ_CURVE_TENORS
        ],
        "curveSamples": [
            {
                "years": years,
                "zeroPercent": model.zero_rate(years) * 100.0,
                "forwardPercent": model.instantaneous_forward(years) * 100.0,
                "parPercent": model.par_yield(years) * 100.0,
            }
            for years in _uz_sample_grid()
        ],
    }

    if instrument == "bill":
        return {**common, **_uz_bill(payload, settlement)}
    return {**common, **_uz_bond(payload, settlement, model)}


def _uz_sample_grid() -> list[float]:
    steps = 120
    return [0.02 + (10.0 - 0.02) * index / steps for index in range(steps + 1)]


def _uz_bill(payload: Mapping[str, object], settlement: date) -> Mapping[str, object]:
    """Price a discount bill, quoted on simple interest over ACT/365."""
    value_date = field_date(payload, "valueDate")
    redemption_date = field_date(payload, "redemptionDate")
    quoted_yield = optional_float(payload, "yieldPercent")
    quoted_price = optional_float(payload, "cleanPrice")
    if quoted_yield is None and quoted_price is None:
        msg = "supply either yieldPercent or cleanPrice for a bill; neither was provided"
        raise PayloadError(msg)

    if quoted_price is not None:
        price = quoted_price
        annual_yield = uz_bill_yield_from_price(
            value_date=settlement, redemption_date=redemption_date, price=price
        )
    else:
        annual_yield = (quoted_yield or 0.0) / 100.0
        price = uz_bill_price_from_yield(
            value_date=settlement,
            redemption_date=redemption_date,
            annual_yield=annual_yield,
        )

    return {
        "tenorDays": (redemption_date - value_date).days,
        "daysToRedemption": (redemption_date - settlement).days,
        "cleanPrice": price,
        "dirtyPrice": price,
        "accruedInterest": 0.0,
        "yieldPercent": annual_yield * 100.0,
        "priceInSum": price / 100.0 * UZ_NOMINAL_SUM,
        "discountFromParSum": (100.0 - price) / 100.0 * UZ_NOMINAL_SUM,
        "schedule": [
            {
                "accrualStart": value_date.isoformat(),
                "accrualEnd": redemption_date.isoformat(),
                "paymentDate": redemption_date.isoformat(),
                "days": (redemption_date - value_date).days,
                "coupon": 0.0,
                "couponSum": 0.0,
                "isStub": False,
                "isPast": False,
            }
        ],
    }


def _uz_bond(
    payload: Mapping[str, object], settlement: date, model: NelsonSiegel
) -> Mapping[str, object]:
    """Price a fixed-coupon UMFS bond and measure it against the published curve."""
    value_date = field_date(payload, "valueDate")
    redemption_date = field_date(payload, "redemptionDate")
    coupon_rate = field_float(payload, "couponRate") / 100.0
    bond = uz_treasury_bond(
        value_date=value_date, redemption_date=redemption_date, coupon_rate=coupon_rate
    )
    convention = uz_yield_convention()

    curve = model.to_discount_curve(
        reference_date=settlement,
        pillar_dates=[
            settlement + timedelta(days=round(365 * years)) for years in _UZ_CURVE_TENORS
        ],
    )
    curve_clean = clean_price_from_curve(bond, curve, settlement)

    quoted_price = optional_float(payload, "cleanPrice")
    quoted_yield = optional_float(payload, "yieldPercent")
    if quoted_price is not None:
        clean = quoted_price
        ytm = yield_from_clean_price(bond, settlement, clean, convention)
    elif quoted_yield is not None:
        ytm = quoted_yield / 100.0
        clean = clean_price_from_yield(bond, settlement, ytm, convention)
    else:
        clean = curve_clean
        ytm = yield_from_clean_price(bond, settlement, clean, convention)

    risk = analytic_risk(bond, settlement, ytm, convention)
    spread = z_spread(
        bond,
        curve,
        settlement,
        clean,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    )

    return {
        "tenorDays": (redemption_date - value_date).days,
        "cleanPrice": clean,
        "dirtyPrice": clean + bond.accrued_interest(settlement),
        "accruedInterest": bond.accrued_interest(settlement),
        "yieldPercent": ytm * 100.0,
        "curveCleanPrice": curve_clean,
        "zSpreadBasisPoints": spread * 1e4,
        "macaulayDuration": risk.macaulay_duration,
        "modifiedDuration": risk.modified_duration,
        "dv01": risk.dv01,
        "convexity": risk.convexity,
        "priceInSum": clean / 100.0 * UZ_NOMINAL_SUM,
        "conventionDescription": convention.description,
        "schedule": [
            {
                "accrualStart": period.accrual_start.isoformat(),
                "accrualEnd": period.accrual_end.isoformat(),
                "paymentDate": period.payment_date.isoformat(),
                "days": (period.accrual_end - period.accrual_start).days,
                "coupon": bond.period_coupon(index),
                "couponSum": bond.period_coupon(index) / 100.0 * UZ_NOMINAL_SUM,
                "isStub": period.is_stub,
                "isPast": period.accrual_end <= settlement,
            }
            for index, period in enumerate(bond.schedule.periods)
        ],
    }
