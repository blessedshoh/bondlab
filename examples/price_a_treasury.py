"""Price a US Treasury, and show what the preset actually assumed.

Run: ``.venv/Scripts/python examples/price_a_treasury.py``
"""

from datetime import date

from bondlab import (
    MARKETS,
    FixedRateBond,
    Frequency,
    YieldConvention,
    analytic_risk,
    clean_price_from_yield,
    yield_from_clean_price,
)


def main() -> None:
    bond = FixedRateBond.us_treasury(
        issue_date=date(2024, 2, 15),
        maturity_date=date(2034, 2, 15),
        coupon_rate=0.04,
    )
    convention = YieldConvention.street(Frequency.SEMIANNUAL)
    settlement = bond.settlement_date(date(2026, 8, 3))

    print("Conventions in force (nothing here was defaulted silently)")
    for label, value in MARKETS["UST"].describe():
        print(f"  {label:<24} {value}")

    clean = clean_price_from_yield(bond, settlement, 0.045, convention)
    accrued = bond.accrued_interest(settlement)
    risk = analytic_risk(bond, settlement, 0.045, convention)

    print(f"\nSettlement (T+1)          {settlement}")
    print(f"Clean price               {clean:>14.6f}")
    print(f"Accrued interest          {accrued:>14.6f}")
    print(f"Dirty price               {clean + accrued:>14.6f}")
    print(f"Macaulay duration         {risk.macaulay_duration:>14.6f} y")
    print(f"Modified duration         {risk.modified_duration:>14.6f} y")
    print(f"DV01 (per 100 face)       {risk.dv01:>14.6f}")
    print(f"Convexity                 {risk.convexity:>14.6f}")

    recovered = yield_from_clean_price(bond, settlement, clean, convention)
    print(f"\nRound trip yield          {recovered:.15f}  (error {abs(recovered - 0.045):.2e})")

    street = clean_price_from_yield(bond, settlement, 0.045, convention)
    true = clean_price_from_yield(
        bond, settlement, 0.045, YieldConvention.true_yield(Frequency.SEMIANNUAL)
    )
    print(f"\nStreet vs true yield price difference: {street - true:.2e}")
    print("(zero outside the final coupon period, by construction)")


if __name__ == "__main__":
    main()
