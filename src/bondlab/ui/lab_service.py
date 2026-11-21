"""Routes for the fixed income lab: request payload to core call, core result to response.

Like :mod:`bondlab.ui.service`, this module **computes nothing**. It reads JSON fields
into the explicit objects the core requires, calls the core, and writes the results
back. The only arithmetic is unit conversion (percent and basis points to decimals and
back, and scaling a per-100-face figure to a position's face amount). Grids of inputs
(a range of yields to chart) are built here; every number on them comes from the core.

Rates, yields, coupons and volatilities travel as **percent**; spreads as basis points.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date

from bondlab.conventions.quoting import Compounding, YieldConvention
from bondlab.conventions.registry import MARKETS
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
from bondlab.data.treasury import (
    TENORS,
    Tenor,
    TreasuryCurve,
    TreasuryDay,
    treasury_curve,
    treasury_par_yield,
)
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.models.convertible import ConvertibleMarket, ConvertibleTerms, value_convertible
from bondlab.models.kwf_tree import RateTree, calibrate_rate_tree, value_on_tree
from bondlab.pricing.curve_pricing import cashflow_table, clean_price_from_curve_with_spread
from bondlab.pricing.solvers import SolverFailure
from bondlab.pricing.spreads import z_spread
from bondlab.pricing.textbook import (
    bootstrap_textbook,
    price_path,
    tangent_estimates,
    textbook_price,
    textbook_risk,
)
from bondlab.pricing.yield_pricing import clean_price_from_yield, yield_from_clean_price
from bondlab.risk.analytic import analytic_risk
from bondlab.risk.bump import KeyRateDuration, bond_curve_pricer, key_rate_durations
from bondlab.risk.factors import (
    CurvePCA,
    combined_dv01s,
    common_tenors,
    curve_pca,
    factor_exposures,
    factor_hedge,
    par_yield_dv01s,
    pnl_volatility,
    quote_jacobian,
    yield_history,
)
from bondlab.risk.hedge import dv01_hedge, key_rate_hedge, residual_key_rates
from bondlab.time.frequency import Frequency
from bondlab.ui.payloads import (
    PayloadError,
    field_bool,
    field_date,
    field_float,
    field_int,
    field_mapping,
    field_sequence,
    field_str,
    optional_float,
)

_SCHEMES: Mapping[str, InterpolationScheme] = {
    "MonotoneConvex": MonotoneConvex(),
    "LinearOnZeroRate": LinearOnZeroRate(),
    "LinearOnLogDiscount": LinearOnLogDiscount(),
    "NaturalCubicSpline": NaturalCubicSpline(),
    "MonotoneCubicSpline": MonotoneCubicSpline(),
}
_FREQUENCIES: Mapping[int, Frequency] = {
    1: Frequency.ANNUAL,
    2: Frequency.SEMIANNUAL,
    4: Frequency.QUARTERLY,
    12: Frequency.MONTHLY,
}
_BOND_PRESETS = ("UST", "USD_CORP")
_SEMI = Frequency.SEMIANNUAL
_GRID_MONTHS = 3


def _pct(value: float) -> float:
    return value / 100.0


def _engine(call: Callable[[], Mapping[str, object]]) -> Mapping[str, object]:
    """Run a route body, turning every failure the inputs can cause into a PayloadError.

    The core's ValueErrors are already actionable. A solver that cannot bracket a root, or
    arithmetic that overflows, also comes from the inputs, so it is reported the same way
    rather than escaping as a server error.
    """
    try:
        return call()
    except PayloadError:
        raise
    except ValueError as error:
        raise PayloadError(str(error)) from error
    except SolverFailure as error:
        msg = f"no answer for these inputs: {error}"
        raise PayloadError(msg) from error
    except ArithmeticError as error:
        msg = f"these inputs are out of the range the model can compute: {error}"
        raise PayloadError(msg) from error


# Every number a lab route reads, with the range it may take, in the units it crosses the
# wire in (rates and volatilities in percent, spreads in bp). The ranges keep each request
# to well under a second of CPU and a small answer on a shared one-CPU API.
_LIMITS: Mapping[str, tuple[float, float]] = {
    "face": (0.01, 1e9),
    "faceAmount": (1.0, 1e10),
    "coupon": (0.0, 50.0),
    "lowCoupon": (0.0, 50.0),
    "highCoupon": (0.0, 50.0),
    "ytm": (-5.0, 50.0),
    "newYtm": (-5.0, 50.0),
    "yield": (-5.0, 50.0),
    "cleanPrice": (0.01, 1000.0),
    "spreadBp": (-1000.0, 5000.0),
    "shift": (-10.0, 10.0),
    "volatility": (0.0, 200.0),
    "strike": (1e-6, 1e9),
    "conversionRatio": (1e-6, 1e6),
    "stockPrice": (1e-6, 1e7),
    "rate": (-5.0, 50.0),
    "dividendYield": (0.0, 50.0),
    "years": (1, 100),
    "shortYears": (1, 100),
    "longYears": (1, 100),
    "frequency": (1, 12),
    "billPeriods": (0, 30),
    "firstExerciseYear": (1, 100),
    "yearOfChange": (0, 99),
}
_MAX_ENTRIES: Mapping[str, int] = {
    "parYields": 30,
    "lowestRates": 30,
    "hedgeTenors": 14,
    "days": 2700,  # ten years of business days, with room to spare
    "tenors": 10,  # the ten candidate maturities, 3 months to 30 years
}
_RATE_RANGE = (-5.0, 50.0)  # a par yield, curve yield or tree rate, in percent


def _check(name: str, value: float) -> float:
    low, high = _LIMITS[name]
    if not low <= value <= high:
        msg = f"{name} must be between {low:g} and {high:g}; received {value:g}"
        raise PayloadError(msg)
    return value


def _num(payload: Mapping[str, object], name: str) -> float:
    return _check(name, field_float(payload, name))


def _opt_num(payload: Mapping[str, object], name: str) -> float | None:
    value = optional_float(payload, name)
    return None if value is None else _check(name, value)


def _whole(payload: Mapping[str, object], name: str) -> int:
    raw = payload.get(name)
    if isinstance(raw, float) and not math.isfinite(raw):
        msg = f"field {name!r} must be a finite integer; received {raw!r}"
        raise PayloadError(msg)
    value = field_int(payload, name)
    _check(name, value)
    return value


def _list(payload: Mapping[str, object], name: str) -> Sequence[object]:
    values = field_sequence(payload, name)
    if len(values) > _MAX_ENTRIES[name]:
        msg = f"{name} may hold at most {_MAX_ENTRIES[name]} entries; received {len(values)}"
        raise PayloadError(msg)
    return values


def _rate(value: object, what: str) -> float:
    """Return one rate in percent from a list or map, checked to be a finite number in range."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        msg = f"{what} must be a finite number in percent; received {value!r}"
        raise PayloadError(msg)
    low, high = _RATE_RANGE
    if not low <= value <= high:
        msg = f"{what} must be between {low:g}% and {high:g}%; received {value:g}"
        raise PayloadError(msg)
    return float(value)


# ---------------------------------------------------------------------------
# the Treasury curve
# ---------------------------------------------------------------------------


def _treasury_day(spec: Mapping[str, object]) -> TreasuryDay:
    raw = field_mapping(spec, "yields")
    yields: dict[Tenor, float] = {}
    for label, value in raw.items():
        if label not in TENORS:
            msg = f"unknown maturity {label!r}; known: {list(TENORS)}"
            raise PayloadError(msg)
        yields[TENORS[label]] = _pct(_rate(value, f"yield for {label}"))
    return TreasuryDay(day=field_date(spec, "day"), yields=yields)


def _scheme(spec: Mapping[str, object]) -> InterpolationScheme:
    name = field_str(spec, "scheme")
    if name not in _SCHEMES:
        msg = f"unknown scheme {name!r}; known: {list(_SCHEMES)}"
        raise PayloadError(msg)
    return _SCHEMES[name]


def _built(spec: Mapping[str, object]) -> tuple[TreasuryDay, TreasuryCurve]:
    day = _treasury_day(spec)
    return day, treasury_curve(day, _scheme(spec))


def _tenor_labels(built: TreasuryCurve, day: date) -> dict[date, str]:
    return {tenor.maturity_from(day): tenor.label for tenor in built.used}


def _months_after(day: date, months: int) -> date:
    return Tenor(label="grid", months=months, weeks=0).maturity_from(day)


def _treasury_curve_route(payload: Mapping[str, object]) -> Mapping[str, object]:
    day, built = _built(payload)
    curve = built.curve
    labels = _tenor_labels(built, day.day)
    pillars = [
        {
            "tenor": labels[p],
            "date": p.isoformat(),
            "years": curve.time_to(p),
            "parYield": day.yields[TENORS[labels[p]]] * 100.0,
            "zero": curve.zero_rate(p, compounding=Compounding.COMPOUNDED, frequency=_SEMI) * 100.0,
            "discountFactor": curve.df(p),
        }
        for p in curve.pillar_dates
    ]
    grid = []
    months = _GRID_MONTHS
    while (d := _months_after(day.day, months)) <= curve.pillar_dates[-1]:
        nxt = _months_after(day.day, months + _GRID_MONTHS)
        grid.append(
            {
                "years": curve.time_to(d),
                "zero": curve.zero_rate(d, compounding=Compounding.COMPOUNDED, frequency=_SEMI)
                * 100.0,
                "zeroContinuous": curve.zero_rate(
                    d, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL
                )
                * 100.0,
                "forward": curve.forward_rate(
                    d,
                    min(nxt, curve.pillar_dates[-1]),
                    compounding=Compounding.COMPOUNDED,
                    frequency=_SEMI,
                )
                * 100.0
                if d < curve.pillar_dates[-1]
                else None,
                "par": treasury_par_yield(curve, d) * 100.0 if months >= 6 else None,  # noqa: PLR2004 - bills below six months
            }
        )
        months += _GRID_MONTHS
    times = [curve.time_to(p) for p in curve.pillar_dates]
    zeros = [
        curve.zero_rate(p, compounding=Compounding.CONTINUOUS, frequency=Frequency.ANNUAL)
        for p in curve.pillar_dates
    ]
    nelson = NelsonSiegel.fit(times, zeros)
    ns_times = [
        float(g["years"]) for g in grid if isinstance(g["years"], float)
    ]  # type narrowing only
    return {
        "day": day.day.isoformat(),
        "scheme": field_str(payload, "scheme"),
        "used": [t.label for t in built.used],
        "missing": [t.label for t in built.missing],
        "pillars": pillars,
        "grid": grid,
        "nelsonSiegel": {
            "beta0": nelson.beta0 * 100.0,
            "beta1": nelson.beta1 * 100.0,
            "beta2": nelson.beta2 * 100.0,
            "decay": nelson.decay,
            # "zero" is on the chart's semiannual basis, the same as the bootstrapped zero line.
            "grid": [
                {
                    "years": t,
                    "zero": 2.0 * (math.exp(nelson.zero_rate(t) / 2.0) - 1.0) * 100.0,
                    "zeroContinuous": nelson.zero_rate(t) * 100.0,
                }
                for t in ns_times
            ],
        },
    }


# ---------------------------------------------------------------------------
# one bond off the curve
# ---------------------------------------------------------------------------


def _position_bond(spec: Mapping[str, object], curve_day: date) -> tuple[FixedRateBond, date]:
    preset = field_str(spec, "preset")
    if preset not in _BOND_PRESETS:
        msg = f"unknown bond preset {preset!r}; known: {list(_BOND_PRESETS)}"
        raise PayloadError(msg)
    maturity = field_date(spec, "maturity")
    market = MARKETS[preset]
    trial = market.build(
        issue_date=curve_day, maturity_date=maturity, coupon_rate=_pct(_num(spec, "coupon"))
    )
    settlement = trial.settlement_date(curve_day)
    issue = _issue_for(maturity, settlement)
    bond = market.build(
        issue_date=issue, maturity_date=maturity, coupon_rate=_pct(_num(spec, "coupon"))
    )
    return bond, settlement


def _issue_for(maturity: date, settlement: date) -> date:
    """Return the last regular half-year coupon date before settlement, rolling back from maturity.

    Treated as the issue date, so the bond in hand has regular coupons and the accrued
    interest of a seasoned bond.
    """
    months = 6
    while (issue := _months_before(maturity, months)) >= settlement:
        months += 6
    return issue


def _months_before(d: date, months: int) -> date:
    total = d.year * 12 + d.month - 1 - months
    year, month = total // 12, total % 12 + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def _check_within_curve(bond: FixedRateBond, settlement: date, curve: DiscountCurve) -> None:
    maturity = bond.schedule.periods[-1].payment_date
    if maturity > curve.pillar_dates[-1]:
        msg = (
            f"the bond matures {maturity}, after the curve's last pillar "
            f"{curve.pillar_dates[-1]}: no extrapolation"
        )
        raise PayloadError(msg)
    if settlement < curve.reference_date:
        msg = f"settlement {settlement} is before the curve date {curve.reference_date}"
        raise PayloadError(msg)


def _key_rate_rows(
    krds: Sequence[KeyRateDuration], labels: Mapping[date, str]
) -> list[Mapping[str, object]]:
    return [
        {
            "tenor": labels.get(k.pillar_date, k.pillar_date.isoformat()),
            "date": k.pillar_date.isoformat(),
            "duration": k.duration,
            "dv01": k.dv01,
        }
        for k in krds
    ]


def _bond_route(payload: Mapping[str, object]) -> Mapping[str, object]:
    day, built = _built(field_mapping(payload, "curve"))
    curve = built.curve
    bond, settlement = _position_bond(field_mapping(payload, "bond"), day.day)
    _check_within_curve(bond, settlement, curve)
    convention = YieldConvention.street(_SEMI)
    mode = field_str(payload, "mode")
    if mode == "curve":
        spread = _num(payload, "spreadBp") / 10_000.0
        clean = clean_price_from_curve_with_spread(
            bond, curve, settlement, spread, compounding=Compounding.COMPOUNDED, frequency=_SEMI
        )
        ytm = yield_from_clean_price(bond, settlement, clean, convention)
    elif mode == "yield":
        ytm = _pct(_num(payload, "yield"))
        clean = clean_price_from_yield(bond, settlement, ytm, convention)
        spread = z_spread(
            bond, curve, settlement, clean, compounding=Compounding.COMPOUNDED, frequency=_SEMI
        )
    elif mode == "price":
        clean = _num(payload, "cleanPrice")
        try:
            ytm = yield_from_clean_price(bond, settlement, clean, convention)
            spread = z_spread(
                bond, curve, settlement, clean, compounding=Compounding.COMPOUNDED, frequency=_SEMI
            )
        except SolverFailure as error:
            msg = (
                f"no yield or spread in range gives a clean price of {clean:g} for this bond; "
                "check the price and the maturity"
            )
            raise PayloadError(msg) from error
    else:
        msg = f"mode must be 'curve', 'yield' or 'price'; received {mode!r}"
        raise PayloadError(msg)
    risk = analytic_risk(bond, settlement, ytm, convention)
    rows = cashflow_table(
        bond, curve, settlement, spread=spread, compounding=Compounding.COMPOUNDED, frequency=_SEMI
    )
    krds = key_rate_durations(bond_curve_pricer(bond, settlement), curve)
    accrued = bond.accrued_interest(settlement)
    return {
        "settlement": settlement.isoformat(),
        "issueDate": bond.schedule.periods[0].accrual_start.isoformat(),
        "cleanPrice": clean,
        "accrued": accrued,
        "dirtyPrice": risk.dirty_price,
        "yield": ytm * 100.0,
        "zSpreadBp": spread * 10_000.0,
        "macaulay": risk.macaulay_duration,
        "modified": risk.modified_duration,
        "convexity": risk.convexity,
        "dv01": risk.dv01,
        "keyRates": _key_rate_rows(krds, _tenor_labels(built, day.day)),
        "cashflows": [
            {
                "date": r.payment_date.isoformat(),
                "yearFraction": r.year_fraction,
                "amount": r.amount,
                "discountFactor": r.discount_factor,
                "presentValue": r.present_value,
            }
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# hedging
# ---------------------------------------------------------------------------


def _hedge_route(payload: Mapping[str, object]) -> Mapping[str, object]:
    day, built = _built(field_mapping(payload, "curve"))
    curve = built.curve
    position, settlement = _position_bond(field_mapping(payload, "position"), day.day)
    _check_within_curve(position, settlement, curve)
    face = _num(payload, "faceAmount")
    scale = face / 100.0
    mode = field_str(payload, "mode")
    tenors = [str(t) for t in _list(payload, "hedgeTenors")]
    for label in tenors:
        if label not in TENORS or TENORS[label] not in day.yields:
            available = [t.label for t in built.used]
            msg = f"hedge tenor {label!r} is not on this day's curve; available: {available}"
            raise PayloadError(msg)
    labels = _tenor_labels(built, day.day)
    position_krds = key_rate_durations(bond_curve_pricer(position, settlement), curve)
    hedges = []
    hedge_krds = []
    for label in tenors:
        tenor = TENORS[label]
        coupon = day.yields[tenor]
        bond = FixedRateBond.us_treasury(
            issue_date=day.day, maturity_date=tenor.maturity_from(day.day), coupon_rate=coupon
        )
        hedges.append((label, coupon, bond))
        hedge_krds.append(key_rate_durations(bond_curve_pricer(bond, day.day), curve))
    convention = YieldConvention.street(_SEMI)
    position_yield = yield_from_clean_price(
        position,
        settlement,
        clean_price_from_curve_with_spread(
            position, curve, settlement, 0.0, compounding=Compounding.COMPOUNDED, frequency=_SEMI
        ),
        convention,
    )
    position_dv01 = analytic_risk(position, settlement, position_yield, convention).dv01
    if mode == "dv01":
        if len(tenors) != 1:
            msg = f"a DV01 hedge uses exactly one hedge tenor; received {tenors}"
            raise PayloadError(msg)
        _, coupon, bond = hedges[0]
        hedge_dv01 = analytic_risk(bond, day.day, coupon, convention).dv01
        notionals: tuple[float, ...] = (
            dv01_hedge(position_dv01=position_dv01, hedge_dv01=hedge_dv01),
        )
        residual = residual_key_rates(position_krds, hedge_krds, notionals)
        net = position_dv01 + notionals[0] * hedge_dv01
    elif mode == "key-rate":
        result = key_rate_hedge(
            position_krds, hedge_krds, [TENORS[t].maturity_from(day.day) for t in tenors]
        )
        notionals, residual = result.notionals, result.residual_dv01
        net = sum(dv01 for _, dv01 in residual)
    else:
        msg = f"mode must be 'dv01' or 'key-rate'; received {mode!r}"
        raise PayloadError(msg)
    before = {k.pillar_date: k.dv01 for k in position_krds}
    return {
        "positionDv01": position_dv01 * scale,
        "netDv01": net * scale,
        "hedges": [
            {
                "tenor": label,
                "coupon": coupon * 100.0,
                "face": n * face,
                "maturity": bond.schedule.periods[-1].payment_date.isoformat(),
            }
            for (label, coupon, bond), n in zip(hedges, notionals, strict=True)
        ],
        "keyRates": [
            {
                "tenor": labels.get(d, d.isoformat()),
                "date": d.isoformat(),
                "before": before[d] * scale,
                "after": after * scale,
            }
            for d, after in residual
        ],
    }


# ---------------------------------------------------------------------------
# the coursework models
# ---------------------------------------------------------------------------


def _frequency(spec: Mapping[str, object]) -> Frequency:
    value = _whole(spec, "frequency")
    if value not in _FREQUENCIES:
        msg = f"frequency must be one of {list(_FREQUENCIES)} payments a year; received {value}"
        raise PayloadError(msg)
    return _FREQUENCIES[value]


def _yield_grid(low: float, high: float, step: float) -> list[float]:
    count = round((high - low) / step)
    return [round(low + i * step, 10) for i in range(count + 1)]


def _basics_price(p: Mapping[str, object]) -> Mapping[str, object]:
    price = textbook_price(
        face=_num(p, "face"),
        coupon_rate=_pct(_num(p, "coupon")),
        years=_whole(p, "years"),
        frequency=_frequency(p),
        ytm=_pct(_num(p, "ytm")),
    )
    return {"price": price}


def _pair_curve(
    p: Mapping[str, object], a: tuple[float, int], b: tuple[float, int]
) -> list[Mapping[str, object]]:
    face, freq = _num(p, "face"), _frequency(p)
    return [
        {
            "ytm": y,
            "a": textbook_price(
                face=face, coupon_rate=a[0], years=a[1], frequency=freq, ytm=_pct(y)
            ),
            "b": textbook_price(
                face=face, coupon_rate=b[0], years=b[1], frequency=freq, ytm=_pct(y)
            ),
        }
        for y in _yield_grid(1.0, 20.0, 1.0)
    ]


def _basics_coupon(p: Mapping[str, object]) -> Mapping[str, object]:
    years = _whole(p, "years")
    low, high = _pct(_num(p, "lowCoupon")), _pct(_num(p, "highCoupon"))
    face, freq, ytm = _num(p, "face"), _frequency(p), _pct(_num(p, "ytm"))
    return {
        "low": textbook_price(face=face, coupon_rate=low, years=years, frequency=freq, ytm=ytm),
        "high": textbook_price(face=face, coupon_rate=high, years=years, frequency=freq, ytm=ytm),
        "curve": [
            {"ytm": r["ytm"], "low": r["a"], "high": r["b"]}
            for r in _pair_curve(p, (low, years), (high, years))
        ],
    }


def _basics_maturity(p: Mapping[str, object]) -> Mapping[str, object]:
    coupon = _pct(_num(p, "coupon"))
    short, long_ = _whole(p, "shortYears"), _whole(p, "longYears")
    face, freq, ytm = _num(p, "face"), _frequency(p), _pct(_num(p, "ytm"))
    return {
        "short": textbook_price(
            face=face, coupon_rate=coupon, years=short, frequency=freq, ytm=ytm
        ),
        "long": textbook_price(face=face, coupon_rate=coupon, years=long_, frequency=freq, ytm=ytm),
        "curve": [
            {"ytm": r["ytm"], "short": r["a"], "long": r["b"]}
            for r in _pair_curve(p, (coupon, short), (coupon, long_))
        ],
    }


def _basics_time_path(p: Mapping[str, object]) -> Mapping[str, object]:
    years, face, freq, ytm = (
        _whole(p, "years"),
        _num(p, "face"),
        _frequency(p),
        _pct(_num(p, "ytm")),
    )
    low = price_path(
        face=face,
        coupon_rate=_pct(_num(p, "lowCoupon")),
        years=years,
        frequency=freq,
        ytm_by_year=[ytm] * years,
    )
    high = price_path(
        face=face,
        coupon_rate=_pct(_num(p, "highCoupon")),
        years=years,
        frequency=freq,
        ytm_by_year=[ytm] * years,
    )
    return {
        "path": [
            {"yearsLeft": years - k, "low": lo, "high": hi}
            for k, (lo, hi) in enumerate(zip(low, high, strict=True))
        ]
    }


def _basics_yield_change(p: Mapping[str, object]) -> Mapping[str, object]:
    years, face, freq = _whole(p, "years"), _num(p, "face"), _frequency(p)
    coupon, old, new = (
        _pct(_num(p, "coupon")),
        _pct(_num(p, "ytm")),
        _pct(_num(p, "newYtm")),
    )
    change = _whole(p, "yearOfChange")
    actual = price_path(
        face=face,
        coupon_rate=coupon,
        years=years,
        frequency=freq,
        ytm_by_year=[new if k >= change else old for k in range(years)],
    )
    before = price_path(
        face=face, coupon_rate=coupon, years=years, frequency=freq, ytm_by_year=[old] * years
    )
    after = price_path(
        face=face, coupon_rate=coupon, years=years, frequency=freq, ytm_by_year=[new] * years
    )
    return {
        "path": [
            {"yearsLeft": years - k, "oldYield": b, "newYield": a, "actual": x}
            for k, (b, a, x) in enumerate(zip(before, after, actual, strict=True))
        ]
    }


def _basics_duration(p: Mapping[str, object]) -> Mapping[str, object]:
    face, coupon, years, freq = (
        _num(p, "face"),
        _pct(_num(p, "coupon")),
        _whole(p, "years"),
        _frequency(p),
    )
    risk = textbook_risk(
        face=face, coupon_rate=coupon, years=years, frequency=freq, ytm=_pct(_num(p, "ytm"))
    )
    curve = []
    for y in _yield_grid(0.5, 15.0, 0.5):
        r = textbook_risk(face=face, coupon_rate=coupon, years=years, frequency=freq, ytm=_pct(y))
        curve.append(
            {
                "ytm": y,
                "macaulay": r.macaulay_duration,
                "modified": r.modified_duration,
                "convexity": r.convexity,
            }
        )
    return {
        "macaulay": risk.macaulay_duration,
        "modified": risk.modified_duration,
        "convexity": risk.convexity,
        "dv01": risk.dv01,
        "curve": curve,
    }


def _basics_tangent(p: Mapping[str, object]) -> Mapping[str, object]:
    face, coupon, years, freq = (
        _num(p, "face"),
        _pct(_num(p, "coupon")),
        _whole(p, "years"),
        _frequency(p),
    )
    ytm = _pct(_num(p, "ytm"))
    main = tangent_estimates(
        face=face,
        coupon_rate=coupon,
        years=years,
        frequency=freq,
        ytm=ytm,
        shift=_pct(_num(p, "shift")),
    )
    lines = []
    for shift in _yield_grid(-6.0, 6.0, 0.25):
        if ytm + _pct(shift) <= -0.99:  # noqa: PLR2004 - keep yields meaningful
            continue
        e = tangent_estimates(
            face=face, coupon_rate=coupon, years=years, frequency=freq, ytm=ytm, shift=_pct(shift)
        )
        lines.append(
            {
                "ytm": ytm * 100.0 + shift,
                "truePrice": e.true_price,
                "duration": e.duration_estimate,
                "durationConvexity": e.duration_convexity_estimate,
            }
        )
    return {
        "price": main.price,
        "modified": main.modified_duration,
        "convexity": main.convexity,
        "durationEstimate": main.duration_estimate,
        "durationConvexityEstimate": main.duration_convexity_estimate,
        "truePrice": main.true_price,
        "errorDuration": main.error_duration,
        "errorDurationConvexity": main.error_duration_convexity,
        "lines": lines,
    }


def _basics_bootstrap(p: Mapping[str, object]) -> Mapping[str, object]:
    pars = [_pct(_rate(raw, "each of parYields")) for raw in _list(p, "parYields")]
    spots = bootstrap_textbook(pars, _frequency(p), bill_periods=_whole(p, "billPeriods"))
    return {"spots": [s * 100.0 for s in spots]}


_BASICS: Mapping[str, Callable[[Mapping[str, object]], Mapping[str, object]]] = {
    "price": _basics_price,
    "coupon": _basics_coupon,
    "maturity": _basics_maturity,
    "time-path": _basics_time_path,
    "yield-change": _basics_yield_change,
    "duration": _basics_duration,
    "tangent": _basics_tangent,
    "bootstrap": _basics_bootstrap,
}


def _basics_route(payload: Mapping[str, object]) -> Mapping[str, object]:
    model = field_str(payload, "model")
    if model not in _BASICS:
        msg = f"unknown model {model!r}; known: {list(_BASICS)}"
        raise PayloadError(msg)
    return _BASICS[model](payload)


def _rates(payload: Mapping[str, object], name: str) -> tuple[float, ...]:
    return tuple(_pct(_rate(raw, f"each of {name}")) for raw in _list(payload, name))


def _rate_tree_route(payload: Mapping[str, object]) -> Mapping[str, object]:
    volatility = _pct(_num(payload, "volatility"))
    if "lowestRates" in payload:
        tree = RateTree(volatility=volatility, lowest_rates=_rates(payload, "lowestRates"))
    else:
        tree = calibrate_rate_tree(_rates(payload, "parYields"), volatility=volatility)
    option = field_str(payload, "option")
    if option not in ("call", "put", "none"):
        msg = f"option must be 'call', 'put' or 'none'; received {option!r}"
        raise PayloadError(msg)
    strike = _opt_num(payload, "strike")
    if option != "none" and strike is None:
        msg = f"a {option} needs a strike"
        raise PayloadError(msg)
    result = value_on_tree(
        tree,
        face=_num(payload, "face"),
        coupon_rate=_pct(_num(payload, "coupon")),
        years=_whole(payload, "years"),
        call_price=strike if option == "call" else None,
        put_price=strike if option == "put" else None,
        first_exercise_year=_whole(payload, "firstExerciseYear"),
    )
    return {
        "value": result.value,
        "straightValue": result.straight_value,
        "optionValue": result.option_value,
        "lowestRates": [r * 100.0 for r in tree.lowest_rates],
        "nodes": [
            [{"rate": n.rate * 100.0, "value": n.value, "exercised": n.exercised} for n in level]
            for level in result.nodes
        ],
    }


def _convertible_route(payload: Mapping[str, object]) -> Mapping[str, object]:
    terms = ConvertibleTerms(
        face=_num(payload, "face"),
        coupon_rate=_pct(_num(payload, "coupon")),
        conversion_ratio=_num(payload, "conversionRatio"),
        years=_whole(payload, "years"),
        coupon_on_conversion=field_bool(payload, "couponOnConversion"),
    )
    market = ConvertibleMarket(
        stock_price=_num(payload, "stockPrice"),
        volatility=_pct(_num(payload, "volatility")),
        rate=_pct(_num(payload, "rate")),
        dividend_yield=_pct(_num(payload, "dividendYield")),
    )
    result = value_convertible(terms, market)
    return {
        "value": result.value,
        "upProbability": result.up_probability,
        "nodes": [
            [
                {
                    "stock": n.stock,
                    "hold": n.hold,
                    "convert": n.convert,
                    "value": n.value,
                    "converts": n.converts,
                }
                for n in level
            ]
            for level in result.nodes
        ],
    }


# ---------------------------------------------------------------------------
# curve factors (PCA)
# ---------------------------------------------------------------------------

_HEDGE_LABELS = ("1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr")


def _history_days(spec: Mapping[str, object]) -> tuple[list[TreasuryDay], list[Tenor]]:
    """Read the window's stored days; a null cell means the Treasury did not publish it."""
    raw_days = _list(spec, "days")
    labels = [str(t) for t in _list(spec, "tenors")]
    rows = field_sequence(spec, "yields")
    for label in labels:
        if label not in TENORS:
            msg = f"unknown maturity {label!r}; known: {list(TENORS)}"
            raise PayloadError(msg)
    if len(set(labels)) != len(labels):
        msg = f"a maturity appears twice in {labels}"
        raise PayloadError(msg)
    if len(rows) != len(raw_days):
        msg = f"{len(rows)} rows of yields for {len(raw_days)} days"
        raise PayloadError(msg)
    days: list[TreasuryDay] = []
    for text, row in zip(raw_days, rows, strict=True):
        try:
            day = date.fromisoformat(str(text))
        except ValueError as error:
            msg = f"{text!r} is not a date (YYYY-MM-DD)"
            raise PayloadError(msg) from error
        if not isinstance(row, list) or len(row) != len(labels):
            msg = f"{day}: needs one yield (or null) for each of {labels}"
            raise PayloadError(msg)
        yields = {
            TENORS[label]: _pct(_rate(value, f"{day} yield for {label}"))
            for label, value in zip(labels, row, strict=True)
            if value is not None
        }
        days.append(TreasuryDay(day=day, yields=yields))
    return days, sorted((TENORS[label] for label in labels), key=lambda t: t.sort_key)


def _hedge_labels(payload: Mapping[str, object]) -> list[str]:
    labels = [str(t) for t in _list(payload, "hedgeTenors")]
    if len(labels) != 2 or len(set(labels)) != 2:  # noqa: PLR2004 - level and slope
        msg = f"the factor hedge uses exactly two different hedge tenors; received {labels}"
        raise PayloadError(msg)
    for label in labels:
        if label not in _HEDGE_LABELS:
            msg = f"hedge tenor {label!r} is not one of {list(_HEDGE_LABELS)}"
            raise PayloadError(msg)
    return labels


def _check_hedges_kept(labels: Sequence[str], built: TreasuryCurve) -> None:
    for label in labels:
        if TENORS[label] not in built.used:
            choices = [t.label for t in built.used if t.label in _HEDGE_LABELS]
            msg = (
                f"hedge tenor {label} was not published on every day of this window; "
                f"choose from {', '.join(choices)}"
            )
            raise PayloadError(msg)


def _factor_row(
    name: str,
    hedges: Sequence[tuple[str, float]],
    dv01s: Sequence[KeyRateDuration],
    pca: CurvePCA,
    face: float,
) -> Mapping[str, object]:
    scale = face / 100.0
    return {
        "name": name,
        "hedges": [{"tenor": label, "face": n * face} for label, n in hedges],
        "exposures": [e * scale for e in factor_exposures(dv01s, pca)],
        "dailyRisk": pnl_volatility(dv01s, pca) * scale,
    }


def _factor_position(
    payload: Mapping[str, object], pca: CurvePCA, built: TreasuryCurve, last: TreasuryDay
) -> Mapping[str, object]:
    """Return the bond section: exposures and the hedge comparison, or why there are none.

    Problems the window causes (the bond outruns the window's curve, a hedge tenor was
    dropped, the hedges cannot be told apart) come back as ``problem`` so the PCA itself
    still shows; malformed input is still refused.
    """
    spec = field_mapping(payload, "position")
    face = _num(payload, "faceAmount")
    labels = _hedge_labels(payload)
    day = last.day
    try:
        bond, settlement = _position_bond(spec, day)
    except PayloadError:
        raise  # malformed terms, such as an unknown preset, are the request's fault
    except ValueError as error:
        return {"problem": str(error)}  # a bond that has matured by the curve day
    curve = built.curve
    try:
        _check_within_curve(bond, settlement, curve)
        _check_hedges_kept(labels, built)
        jacobian = quote_jacobian(built)
        position = par_yield_dv01s(bond_curve_pricer(bond, settlement), built, jacobian)
        hedge_bonds = [
            FixedRateBond.us_treasury(
                issue_date=day,
                maturity_date=TENORS[label].maturity_from(day),
                coupon_rate=last.yields[TENORS[label]],
            )
            for label in labels
        ]
        hedges = [par_yield_dv01s(bond_curve_pricer(b, day), built, jacobian) for b in hedge_bonds]
        maturity = bond.schedule.periods[-1].payment_date
        near = min(
            range(len(labels)),
            key=lambda i: abs((TENORS[labels[i]].maturity_from(day) - maturity).days),
        )
        dv01_n = dv01_hedge(
            position_dv01=sum(k.dv01 for k in position),
            hedge_dv01=sum(k.dv01 for k in hedges[near]),
        )
        key_rate = key_rate_hedge(
            position, hedges, [TENORS[label].maturity_from(day) for label in labels]
        )
        factor = factor_hedge(position, hedges, pca)
    except (PayloadError, ValueError) as error:
        return {"problem": str(error)}
    pairs = list(zip(labels, key_rate.notionals, strict=True))
    return {
        "settlement": settlement.isoformat(),
        "faceAmount": face,
        "dv01s": [
            {"tenor": t.label, "dv01": k.dv01 * face / 100.0}
            for t, k in zip(built.used, position, strict=True)
        ],
        "exposures": [e * face / 100.0 for e in factor_exposures(position, pca)],
        "system": {
            "matrix": [list(row) for row in factor.matrix],
            "target": list(factor.target),
        },
        "rows": [
            _factor_row("unhedged", [], position, pca, face),
            _factor_row(
                "dv01",
                [(labels[near], dv01_n)],
                combined_dv01s(position, [hedges[near]], [dv01_n]),
                pca,
                face,
            ),
            _factor_row(
                "key-rate", pairs, combined_dv01s(position, hedges, key_rate.notionals), pca, face
            ),
            _factor_row(
                "level-slope",
                list(zip(labels, factor.notionals, strict=True)),
                combined_dv01s(position, hedges, factor.notionals),
                pca,
                face,
            ),
        ],
    }


def _pca_route(payload: Mapping[str, object]) -> Mapping[str, object]:
    days, candidates = _history_days(field_mapping(payload, "history"))
    chosen = common_tenors(days, candidates)
    pca = curve_pca(yield_history(days, chosen.kept))
    last = days[-1]
    built = treasury_curve(
        TreasuryDay(day=last.day, yields={t: last.yields[t] for t in chosen.kept}),
        _scheme(payload),
    )
    position = payload.get("position")
    return {
        "day": last.day.isoformat(),
        "from": days[0].day.isoformat(),
        "observations": pca.observations,
        "tenors": [
            {"tenor": t.label, "years": built.curve.time_to(t.maturity_from(last.day))}
            for t in pca.tenors
        ],
        "dropped": [
            {"tenor": d.tenor.label, "firstMissing": d.first_missing.isoformat()}
            for d in chosen.dropped
        ],
        "eigenvalues": list(pca.eigenvalues),
        "explained": list(pca.explained),
        "explainedFirstThree": pca.explained_first_three,
        "explainedRest": pca.explained_rest,
        "dailySd": list(pca.daily_sd[:3]),
        "loadings": [list(pca.loadings[k]) for k in range(3)],
        "moves": {
            "days": [d.isoformat() for d in pca.move_days],
            "level": list(pca.paths[0]),
            "slope": list(pca.paths[1]),
            "curvature": list(pca.paths[2]),
        },
        "position": None if position is None else _factor_position(payload, pca, built, last),
    }


ROUTES: Mapping[str, Callable[[Mapping[str, object]], Mapping[str, object]]] = {
    "pca": lambda p: _engine(lambda: _pca_route(p)),
    "treasury-curve": lambda p: _engine(lambda: _treasury_curve_route(p)),
    "bond": lambda p: _engine(lambda: _bond_route(p)),
    "hedge": lambda p: _engine(lambda: _hedge_route(p)),
    "basics": lambda p: _engine(lambda: _basics_route(p)),
    "rate-tree": lambda p: _engine(lambda: _rate_tree_route(p)),
    "convertible": lambda p: _engine(lambda: _convertible_route(p)),
}

__all__ = ["ROUTES"]
