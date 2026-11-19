"""Value a callable bond on a Hull-White lattice and solve its OAS.

Shows the two properties that make the lattice trustworthy: it reproduces the input
curve exactly, and a call struck out of reach leaves the bond untouched.

Run: ``.venv/Scripts/python examples/oas_on_a_callable.py``
"""

from datetime import date, timedelta

from bondlab import (
    Act365Fixed,
    CallableBond,
    Compounding,
    DiscountCurve,
    FixedRateBond,
    Frequency,
    HullWhite1F,
    MonotoneConvex,
    build_lattice_for,
    clean_price_from_curve,
    effective_convexity,
    effective_duration,
    lattice_dirty_price,
    oas_from_clean_price,
)

REFERENCE = date(2026, 8, 3)


def main() -> None:
    years = (0.5, 1, 2, 3, 5, 7, 10, 20, 30)
    curve = DiscountCurve.from_zero_rates(
        reference_date=REFERENCE,
        pillar_dates=[REFERENCE + timedelta(days=round(365 * y)) for y in years],
        zero_rates=[0.0430 + 0.0004 * y**0.5 for y in years],
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
        day_count=Act365Fixed(),
        scheme=MonotoneConvex(),
    )
    model = HullWhite1F(curve=curve, mean_reversion=0.05, volatility=0.011)

    underlying = FixedRateBond.us_treasury(
        issue_date=REFERENCE, maturity_date=date(2036, 8, 3), coupon_rate=0.055
    )
    option_free = clean_price_from_curve(underlying, curve, REFERENCE)

    call_dates = tuple(
        d for d in underlying.schedule.accrual_dates if date(2029, 8, 3) <= d < date(2036, 8, 3)
    )
    bond = CallableBond.bermudan_callable(underlying, call_dates, 100.0)
    lattice = build_lattice_for(bond, model, steps_per_year=12)

    calibration = max(
        abs(lattice.discount_factor(m) - curve.df(lattice.dates[m]))
        for m in range(lattice.slice_count)
    )
    widest = max(lattice.node_count(m) for m in range(lattice.slice_count))
    print(f"Lattice slices              {lattice.slice_count}")
    print(f"Widest slice                {widest} nodes")
    print(f"Curve calibration error     {calibration:.3e}   (must be ~0)")

    valuation = lattice_dirty_price(bond, lattice, REFERENCE, 0.0)
    print(f"\nOption-free clean price     {option_free:>12.6f}")
    print(f"Callable clean price        {valuation.clean_price:>12.6f}")
    print(f"Embedded call value         {valuation.option_value:>12.6f}")
    print(f"Exercise probability        {valuation.exercise_probability:>12.4%}")

    market = valuation.clean_price - 0.75
    oas = oas_from_clean_price(bond, lattice, REFERENCE, market)
    print(f"\nMarket price {market:.6f} implies an OAS of {oas * 1e4:.2f} bp")

    print(
        f"Effective duration          "
        f"{effective_duration(bond, model, REFERENCE, oas, steps_per_year=12):>12.6f} y"
    )
    print(
        f"Effective convexity         "
        f"{effective_convexity(bond, model, REFERENCE, oas, steps_per_year=12):>12.4f}"
    )

    unreachable = CallableBond.american_callable(underlying, date(2029, 8, 3), 1.0e6)
    far_lattice = build_lattice_for(unreachable, model, steps_per_year=12)
    far = lattice_dirty_price(unreachable, far_lattice, REFERENCE, 0.0)
    print(
        f"\nUnreachable strike reproduces the option-free value to "
        f"{abs(far.clean_price - option_free):.2e}"
    )


if __name__ == "__main__":
    main()
