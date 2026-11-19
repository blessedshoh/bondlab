"""Uzbek government securities: the published schedule, and the CBU curve.

Reproduces the Central Bank's own auction terms for 28044UMFS and shows why a
calendar-month roll is the wrong tool for this market.

Run: ``.venv/Scripts/python examples/uzbek_government_bonds.py``
"""

from datetime import date

from bondlab import (
    BusinessDayConvention,
    Compounding,
    DateGeneration,
    Frequency,
    NelsonSiegel,
    Schedule,
    Uzbekistan,
    analytic_risk,
    clean_price_from_curve,
    clean_price_from_yield,
    uz_bill_price_from_yield,
    uz_coupon_schedule,
    uz_treasury_bond,
    uz_yield_convention,
    yield_from_clean_price,
    z_spread,
)
from bondlab.markets.uzbekistan import UZ_NOMINAL_SUM

# 28044UMFS, ISIN UZA000005951, auctioned 2 June 2026.
AUCTION = date(2026, 6, 2)
VALUE = date(2026, 6, 4)
REDEMPTION = date(2029, 6, 3)
COUPON = 0.13
PUBLISHED = [
    date(2026, 12, 3),
    date(2027, 6, 3),
    date(2027, 12, 2),
    date(2028, 6, 1),
    date(2028, 11, 30),
    date(2029, 6, 3),
]


def main() -> None:
    print("28044UMFS  ISIN UZA000005951  13.00%  1,095 days  nominal 1,000,000 sum\n")

    schedule = uz_coupon_schedule(value_date=VALUE, redemption_date=REDEMPTION)
    monthly = Schedule.generate(
        effective_date=VALUE,
        maturity_date=REDEMPTION,
        frequency=Frequency.SEMIANNUAL,
        calendar=Uzbekistan(),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        termination_business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=True,
        first_coupon_date=None,
        penultimate_coupon_date=None,
    )

    print(f"{'#':>2}  {'published':<12} {'182-day roll':<14} {'month roll':<12} {'days':>5}  error")
    previous = VALUE
    for index, (published, rolled, monthly_date) in enumerate(
        zip(PUBLISHED, schedule.accrual_dates[1:], monthly.accrual_dates[1:], strict=True), 1
    ):
        drift = (monthly_date - published).days
        flag = "" if drift == 0 else f"  <- month roll off by {drift:+d}d"
        print(
            f"{index:>2}  {published!s:<12} {rolled!s:<14} {monthly_date!s:<12} "
            f"{(published - previous).days:>5}{flag}"
        )
        previous = published
    print("\n182 days is 26 weeks exactly, so every regular coupon keeps the value date's weekday:")
    print("  " + ", ".join(d.strftime("%a %d %b %Y") for d in PUBLISHED[:3]) + " ...")

    bond = uz_treasury_bond(value_date=VALUE, redemption_date=REDEMPTION, coupon_rate=COUPON)
    print(f"\nT+2 from the auction on {AUCTION} settles {bond.settlement_date(AUCTION)}", end="")
    print(f"  (published value date {VALUE})")

    # The CBU publishes these four parameters weekly; these are illustrative.
    curve_model = NelsonSiegel(beta0=0.145, beta1=-0.025, beta2=0.030, decay=0.60)
    print("\nCBU Nelson-Siegel curve (continuously compounded):")
    for label, value in curve_model.describe():
        print(f"  {label:<24} {value}")
    print(f"\n  {'tenor':>6} {'zero %':>9} {'fwd %':>9} {'par %':>9}")
    for years in (0.25, 1, 2, 3, 5, 10):
        print(
            f"  {years:>6} {curve_model.zero_rate(years) * 100:>9.4f} "
            f"{curve_model.instantaneous_forward(years) * 100:>9.4f} "
            f"{curve_model.par_yield(years) * 100:>9.4f}"
        )

    settlement = date(2026, 9, 15)
    curve = curve_model.to_discount_curve(
        reference_date=settlement,
        pillar_dates=[settlement.replace(year=settlement.year + y) for y in (1, 2, 3)]
        + [date(2033, 9, 15), date(2036, 9, 15)],
    )
    clean = clean_price_from_curve(bond, curve, settlement)
    ytm = yield_from_clean_price(bond, settlement, clean, uz_yield_convention())
    risk = analytic_risk(bond, settlement, ytm, uz_yield_convention())
    spread = z_spread(
        bond,
        curve,
        settlement,
        clean,
        compounding=Compounding.CONTINUOUS,
        frequency=Frequency.ANNUAL,
    )

    print(f"\nValued for settlement {settlement}:")
    print(f"  clean price            {clean:>12.6f}   ({clean / 100 * UZ_NOMINAL_SUM:>13,.0f} sum)")
    print(f"  accrued interest       {bond.accrued_interest(settlement):>12.6f}")
    print(f"  yield ({uz_yield_convention().description})")
    print(f"                         {ytm * 100:>12.6f} %")
    print(f"  modified duration      {risk.modified_duration:>12.6f} y")
    print(f"  DV01                   {risk.dv01:>12.6f}")
    print(f"  Z-spread vs CBU curve  {spread * 1e4:>12.6f} bp   (zero off its own curve)")

    print("\n364-day discount bill, auction yield 12.80%:")
    price = uz_bill_price_from_yield(
        value_date=date(2025, 1, 16), redemption_date=date(2026, 1, 15), annual_yield=0.1280
    )
    print(f"  price {price:.6f} per 100  =  {price / 100 * UZ_NOMINAL_SUM:,.2f} sum per security")
    print(f"  discount from par        {(100 - price) / 100 * UZ_NOMINAL_SUM:,.2f} sum")

    print("\nA yield quoted flat at the coupon still does not give par, because the")
    print("final period is 185 days rather than 182:")
    at_coupon = clean_price_from_yield(bond, VALUE, COUPON, uz_yield_convention())
    print(f"  clean at 13.00% on the value date  {at_coupon:.6f}")


if __name__ == "__main__":
    main()
