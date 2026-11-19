"""Bootstrap a curve from deposits and par bonds under every interpolation scheme.

Shows the property that matters: each scheme reprices its own inputs to the
floating-point floor, including the non-local ones that need refinement sweeps.

Run: ``.venv/Scripts/python examples/bootstrap_a_curve.py``
"""

from datetime import date, timedelta

from bondlab import (
    Act360,
    Act365Fixed,
    BondQuote,
    Compounding,
    DepositQuote,
    FixedRateBond,
    Frequency,
    LinearOnLogDiscount,
    LinearOnZeroRate,
    MonotoneConvex,
    MonotoneCubicSpline,
    NaturalCubicSpline,
    bootstrap,
    clean_price_from_curve,
)
from bondlab.curves.bootstrap import BootstrapInstrument

REFERENCE = date(2026, 8, 3)


def main() -> None:
    deposits = [
        DepositQuote(maturity_date=REFERENCE + timedelta(days=days), rate=rate, day_count=Act360())
        for days, rate in ((30, 0.0425), (91, 0.0430), (182, 0.0435))
    ]
    bonds = [
        BondQuote(
            bond=FixedRateBond.us_treasury(
                issue_date=REFERENCE,
                maturity_date=date(REFERENCE.year + years, REFERENCE.month, REFERENCE.day),
                coupon_rate=coupon,
            ),
            clean_price=100.0,
            settlement_date=REFERENCE,
        )
        for years, coupon in ((2, 0.0440), (5, 0.0450), (10, 0.0460), (30, 0.0470))
    ]
    instruments: list[BootstrapInstrument] = [*deposits, *bonds]

    print(f"{'scheme':<24} {'max reprice error':>20} {'10y zero (cont.)':>20}")
    for scheme in (
        LinearOnLogDiscount(),
        LinearOnZeroRate(),
        MonotoneConvex(),
        NaturalCubicSpline(),
        MonotoneCubicSpline(),
    ):
        curve = bootstrap(
            reference_date=REFERENCE,
            day_count=Act365Fixed(),
            scheme=scheme,
            instruments=instruments,
        )
        worst = max(abs(i.pricing_error(curve)) for i in instruments)
        ten_year = curve.zero_rate(
            date(2036, 8, 3),
            compounding=Compounding.CONTINUOUS,
            frequency=Frequency.ANNUAL,
        )
        print(f"{scheme.name:<24} {worst:>20.3e} {ten_year * 100:>19.6f}%")

    curve = bootstrap(
        reference_date=REFERENCE,
        day_count=Act365Fixed(),
        scheme=MonotoneConvex(),
        instruments=instruments,
    )
    off_curve = FixedRateBond.us_treasury(
        issue_date=REFERENCE, maturity_date=date(2033, 8, 3), coupon_rate=0.0455
    )
    print(
        f"\nA 7y 4.55% priced off the fitted curve: "
        f"{clean_price_from_curve(off_curve, curve, REFERENCE):.6f}"
    )


if __name__ == "__main__":
    main()
