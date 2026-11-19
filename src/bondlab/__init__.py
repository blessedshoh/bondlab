"""bondlab: typed, dependency-light fixed income pricing and risk analytics.

A wrong number is worse than a missing one. Day count conventions and settlement
mechanics are treated as the product; nothing in the public API accepts a market
convention implicitly.

Examples
--------
>>> from datetime import date
>>> from bondlab import (
...     FixedRateBond,
...     Frequency,
...     YieldConvention,
...     analytic_risk,
...     clean_price_from_yield,
...     yield_from_clean_price,
... )
>>> bond = FixedRateBond.us_treasury(
...     issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
... )
>>> convention = YieldConvention.street(Frequency.SEMIANNUAL)
>>> settlement = bond.settlement_date(date(2026, 8, 3))
>>> price = clean_price_from_yield(bond, settlement, 0.045, convention)
>>> round(yield_from_clean_price(bond, settlement, price, convention), 12)
0.045
>>> round(analytic_risk(bond, settlement, 0.045, convention).modified_duration, 2) > 0
True
"""

from bondlab.cashflows import Cashflow, CashflowKind, CashflowLeg
from bondlab.conventions.quoting import Compounding, YieldConvention
from bondlab.conventions.registry import CALENDARS, DAY_COUNTS, MARKETS, MarketConventions
from bondlab.curves.bootstrap import BondQuote, DepositQuote, ParSwapQuote, bootstrap
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.curves.interpolation import (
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
    parse_treasury_csv,
    treasury_curve,
    treasury_par_yield,
)
from bondlab.instruments.base import Bond, Instrument
from bondlab.instruments.callable_bond import CallableBond, ExerciseRight
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.instruments.frn import FloatingRateNote, discount_margin
from bondlab.instruments.textbook import TEXTBOOK_ISSUE_DATE, textbook_bond, textbook_bond_periods
from bondlab.instruments.zero_coupon import treasury_bill, zero_coupon_bond
from bondlab.markets.uzbekistan import (
    UZ_COUPON_PERIOD_DAYS,
    UZ_NOMINAL_SUM,
    UZ_SETTLEMENT_DAYS,
    uz_bill_price_from_yield,
    uz_bill_yield_from_price,
    uz_coupon_schedule,
    uz_treasury_bill,
    uz_treasury_bond,
    uz_yield_convention,
)
from bondlab.models.convertible import (
    ConvertibleMarket,
    ConvertibleNode,
    ConvertibleTerms,
    ConvertibleValuation,
    value_convertible,
)
from bondlab.models.hull_white import HullWhite1F
from bondlab.models.kwf_tree import (
    RateTree,
    TreeNode,
    TreeValuation,
    calibrate_rate_tree,
    value_on_tree,
)
from bondlab.models.oas import (
    build_lattice_for,
    effective_convexity,
    effective_duration,
    lattice_clean_price,
    lattice_dirty_price,
    oas_from_clean_price,
    option_value,
)
from bondlab.models.trinomial import TrinomialLattice
from bondlab.pricing.curve_pricing import (
    CashflowRow,
    cashflow_table,
    clean_price_from_curve,
    clean_price_from_curve_with_spread,
    dirty_price_from_curve,
)
from bondlab.pricing.spreads import asset_swap_spread, g_spread, i_spread, z_spread
from bondlab.pricing.textbook import (
    TangentEstimate,
    bootstrap_textbook,
    price_path,
    tangent_estimates,
    textbook_convention,
    textbook_price,
    textbook_risk,
)
from bondlab.pricing.yield_pricing import (
    clean_price_from_yield,
    current_yield,
    dirty_price_from_yield,
    simple_yield,
    yield_from_clean_price,
    yield_from_dirty_price,
)
from bondlab.risk.analytic import (
    AnalyticRisk,
    analytic_risk,
    convexity,
    dv01,
    macaulay_duration,
    modified_duration,
    pv01,
)
from bondlab.risk.bump import (
    bond_curve_pricer,
    curve_convexity,
    curve_duration,
    curve_dv01,
    key_rate_durations,
)
from bondlab.risk.hedge import KeyRateHedge, dv01_hedge, key_rate_hedge, residual_key_rates
from bondlab.time.calendars import (
    HolidayCalendar,
    JointCalendar,
    Target,
    UnitedKingdom,
    UnitedStates,
    Uzbekistan,
    WeekendOnly,
)
from bondlab.time.conventions import BusinessDayConvention, add_business_days, adjust
from bondlab.time.daycount import (
    Act360,
    Act365Fixed,
    Act365Leap,
    ActActICMA,
    ActActISDA,
    CouponPeriod,
    DayCount,
    NoLeap365,
    Thirty360,
    ThirtyE360,
    ThirtyE360ISDA,
)
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration, Schedule, SchedulePeriod

__version__ = "0.1.0"

__all__ = [
    "CALENDARS",
    "DAY_COUNTS",
    "MARKETS",
    "TENORS",
    "TEXTBOOK_ISSUE_DATE",
    "UZ_COUPON_PERIOD_DAYS",
    "UZ_NOMINAL_SUM",
    "UZ_SETTLEMENT_DAYS",
    "Act360",
    "Act365Fixed",
    "Act365Leap",
    "ActActICMA",
    "ActActISDA",
    "AnalyticRisk",
    "Bond",
    "BondQuote",
    "BusinessDayConvention",
    "CallableBond",
    "Cashflow",
    "CashflowKind",
    "CashflowLeg",
    "CashflowRow",
    "Compounding",
    "ConvertibleMarket",
    "ConvertibleNode",
    "ConvertibleTerms",
    "ConvertibleValuation",
    "CouponPeriod",
    "DateGeneration",
    "DayCount",
    "DepositQuote",
    "DiscountCurve",
    "ExerciseRight",
    "FixedRateBond",
    "FloatingRateNote",
    "Frequency",
    "HolidayCalendar",
    "HullWhite1F",
    "Instrument",
    "JointCalendar",
    "KeyRateHedge",
    "LinearOnLogDiscount",
    "LinearOnZeroRate",
    "MarketConventions",
    "MonotoneConvex",
    "MonotoneCubicSpline",
    "NaturalCubicSpline",
    "NelsonSiegel",
    "NoLeap365",
    "ParSwapQuote",
    "RateTree",
    "Schedule",
    "SchedulePeriod",
    "TangentEstimate",
    "Target",
    "Tenor",
    "Thirty360",
    "ThirtyE360",
    "ThirtyE360ISDA",
    "TreasuryCurve",
    "TreasuryDay",
    "TreeNode",
    "TreeValuation",
    "TrinomialLattice",
    "UnitedKingdom",
    "UnitedStates",
    "Uzbekistan",
    "WeekendOnly",
    "YieldConvention",
    "__version__",
    "add_business_days",
    "adjust",
    "analytic_risk",
    "asset_swap_spread",
    "bond_curve_pricer",
    "bootstrap",
    "bootstrap_textbook",
    "build_lattice_for",
    "calibrate_rate_tree",
    "cashflow_table",
    "clean_price_from_curve",
    "clean_price_from_curve_with_spread",
    "clean_price_from_yield",
    "convexity",
    "current_yield",
    "curve_convexity",
    "curve_duration",
    "curve_dv01",
    "dirty_price_from_curve",
    "dirty_price_from_yield",
    "discount_margin",
    "dv01",
    "dv01_hedge",
    "effective_convexity",
    "effective_duration",
    "g_spread",
    "i_spread",
    "key_rate_durations",
    "key_rate_hedge",
    "lattice_clean_price",
    "lattice_dirty_price",
    "macaulay_duration",
    "modified_duration",
    "oas_from_clean_price",
    "option_value",
    "parse_treasury_csv",
    "price_path",
    "pv01",
    "residual_key_rates",
    "simple_yield",
    "tangent_estimates",
    "textbook_bond",
    "textbook_bond_periods",
    "textbook_convention",
    "textbook_price",
    "textbook_risk",
    "treasury_bill",
    "treasury_curve",
    "treasury_par_yield",
    "uz_bill_price_from_yield",
    "uz_bill_yield_from_price",
    "uz_coupon_schedule",
    "uz_treasury_bill",
    "uz_treasury_bond",
    "uz_yield_convention",
    "value_convertible",
    "value_on_tree",
    "yield_from_clean_price",
    "yield_from_dirty_price",
    "z_spread",
    "zero_coupon_bond",
]
