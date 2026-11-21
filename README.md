# bondlab

Typed, dependency-light fixed income pricing and risk analytics for Python.

Core runtime dependencies: `numpy`, `scipy`. Nothing else. `mypy --strict` passes with
zero `# type: ignore`. **No market convention is ever defaulted silently** — a bond
cannot be constructed without an explicit day count, frequency, business day
convention, and calendar.

```python
from datetime import date
from bondlab import (
    FixedRateBond,
    Frequency,
    YieldConvention,
    analytic_risk,
    clean_price_from_yield,
    yield_from_clean_price,
)

bond = FixedRateBond.us_treasury(  # conventions filled in visibly
    issue_date=date(2024, 2, 15), maturity_date=date(2034, 2, 15), coupon_rate=0.04
)
convention = YieldConvention.street(Frequency.SEMIANNUAL)  # street != true yield
settlement = bond.settlement_date(date(2026, 8, 3))  # T+1 on the SIFMA calendar

price = clean_price_from_yield(bond, settlement, 0.045, convention)
risk = analytic_risk(bond, settlement, 0.045, convention)
print(f"{price:.6f}  accrued {bond.accrued_interest(settlement):.6f}")
print(f"mod dur {risk.modified_duration:.4f}  DV01 {risk.dv01:.6f}  cvx {risk.convexity:.2f}")
print(yield_from_clean_price(bond, settlement, price, convention))  # round-trips to 1e-15
```

There is also a calculator UI:

```bash
python -m bondlab.ui
```

bondlab is also the engine behind the **fixed income lab** at
[bonds.blessedshoh.dev](https://bonds.blessedshoh.dev): the day's Treasury curve, a bond
pricer with key-rate durations, DV01 and key-rate hedging, and the models from my fixed
income derivatives course, each checked against the original workbook.

## Learn it

| Walkthrough | Then try |
|---|---|
| `walkthroughs/01_bond_maths.ipynb`: price as discounted cash flows, the coupon and maturity effects, pull to par, duration, convexity and the tangent | `exercises/bond_maths.py` |
| `walkthroughs/02_curves_and_key_rate_risk.ipynb`: bootstrapping, interpolation and forwards, Nelson-Siegel, key-rate durations, DV01 and key-rate hedges | `exercises/curves.py` |

Each walkthrough works the maths by hand, checks it against bondlab, and ends with five
check-yourself questions. Each exercise is a file of blank functions; its tests compare
your answers with bondlab on the workbook's cases and on random inputs:

```bash
.venv/Scripts/python -m pytest exercises/test_bond_maths.py
```

---

## What it does

| Area | Covered |
|---|---|
| Instruments | Fixed-rate bullet, step-up, amortizing (sinking fund), zero-coupon, bills, floating-rate notes (with cap/floor), callable and putable bonds (Bermudan and American) |
| Conventions | 9 day counts, 5 business day conventions, 5 holiday calendars, EOM roll, front and back stubs (short and long), settlement lag, ex-dividend |
| Price ↔ yield | Both directions, street and true yield, simple yield, current yield, clean/dirty, negative accrued in ex-dividend periods |
| Analytic risk | Macaulay, modified duration, DV01, PV01, convexity, yield value of a price change — all closed form |
| Curves | Bootstrapping from deposits, par bonds and par swaps; 5 interpolation schemes including Hagan–West monotone convex |
| Spreads | G-spread, I-spread, Z-spread, par-par asset swap spread, FRN discount margin |
| Models | Hull-White 1F, trinomial lattice with curve-fitted displacement, OAS, effective duration and convexity |
| Curves (parametric) | Nelson-Siegel in the Diebold-Li form, with fitting — the model the Central Bank of Uzbekistan publishes its official curve in |
| Uzbekistan | Dedicated module for UMFS bonds and bills: the 182-day coupon roll, T+2, 1,000,000 sum nominal, and the CBU yield curve |
| Bumped risk | Key rate durations, parallel and non-parallel scenario shocks |
| Hedging | DV01 hedge, key-rate hedge (one instrument per pillar, singular systems refused), residual key-rate risk |
| Curve factors | PCA of daily Treasury par-yield changes (level, slope, curvature), par-yield DV01s, factor exposures, a level/slope hedge and historical P&L risk |
| Treasury data | Parser for the Treasury's daily par yield CSVs (every format since 1990) and curve construction from one day |
| Coursework models | Kalotay-Williams-Fabozzi rate tree for callable and putable bonds, Cox-Ross-Rubinstein convertible bond tree, textbook pricing, duration, tangent and bootstrapping, all tested against the original workbooks |

## Supported conventions

**Day counts** — every one implements the published definition, not a numerically
convenient approximation.

| Convention | Source | Notes |
|---|---|---|
| 30/360 (Bond Basis) | ISDA 2006 §4.16(f) | |
| 30E/360 (Eurobond) | ISDA 2006 §4.16(g) | |
| 30E/360 (ISDA) | ISDA 2006 §4.16(h) | February termination-date exception honoured |
| ACT/360 | ISDA 2006 §4.16(e) | |
| ACT/365F | ISDA 2006 §4.16(d) | |
| ACT/365L | ISDA 2006 §4.16(i) | Denominator from the payment date; **requires the coupon period** |
| ACT/ACT (ISDA) | ISDA 2006 §4.16(b) | Days apportioned to calendar years |
| ACT/ACT (ICMA) | ICMA Rule 251 | Stubs decomposed into notional periods; **requires the coupon period** |
| NL/365 | Fabozzi Ch. 5 | 29 February excluded |

`DayCount.year_fraction(start, end, period)` takes `period` as a **required** argument
with no default. The two conventions that cannot be evaluated from a date pair alone
raise an actionable error rather than guessing:

```python
ActActICMA().year_fraction(date(2025, 1, 15), date(2025, 7, 15), None)
# ValueError: ACT/ACT ICMA requires the enclosing coupon period to determine its
#             denominator; pass period=CouponPeriod(...) rather than None
```

**Calendars** — `WeekendOnly`, `UnitedStates` (SIFMA bond market, so Good Friday is
included and the Federal Reserve calendar is not), `Target`, `UnitedKingdom` (with
non-colliding Christmas/Boxing Day substitutes), `Uzbekistan`, and `JointCalendar` for
multi-centre settlement.

**Markets** — named bundles in `bondlab.MARKETS`: `UST`, `GILT`, `BUND`, `JGB`,
`EUR_CORP`, `USD_CORP`. A bundle is not a default; it is a description you ask for by
name and can print next to a term sheet:

```python
for label, value in MARKETS["GILT"].describe():
    print(f"{label:24} {value}")
```

## Uzbek government securities

Uzbek treasury securities (UMFS) get their own module, `bondlab.markets.uzbekistan`,
because their coupon schedule cannot be expressed by the generic conventions — not
because their parameter values happen to differ.

**Everything else in this library rolls coupon dates in whole calendar months.** Uzbek
bonds step in fixed **182-day** increments from the value date, with the residual
absorbed by a longer final period, so the dates drift backwards through the calendar
instead of landing on an anniversary. The Central Bank's published schedule for
**28044UMFS** (ISIN UZA000005951, auctioned 2 June 2026, 13.00%, 1,095 days) settles it:

| # | Published | 182-day roll | Calendar-month roll | Days |
|---|---|---|---|---|
| 1 | 2026-12-03 | 2026-12-03 | 2026-12-03 | 182 |
| 2 | 2027-06-03 | 2027-06-03 | 2027-06-03 | 182 |
| 3 | 2027-12-02 | 2027-12-02 | 2027-12-**03** ✗ | 182 |
| 4 | 2028-06-01 | 2028-06-01 | 2028-06-**03** ✗ | 182 |
| 5 | 2028-11-30 | 2028-11-30 | 2028-1**2-03** ✗ | 182 |
| 6 | 2029-06-03 | 2029-06-03 | 2029-06-03 | 185 |

A month roll agrees on the first two coupons and then drifts by up to three days, which
misstates accrued interest on every trade after the second coupon. 182 days is also
exactly 26 weeks, so every regular coupon inherits the value date's weekday — all five
regular coupons above are Thursdays, like the 2026-06-04 value date — which is why a
regular coupon can never land on a weekend.

```python
from datetime import date
from bondlab import uz_treasury_bond, uz_yield_convention, clean_price_from_yield

bond = uz_treasury_bond(
    value_date=date(2026, 6, 4), redemption_date=date(2029, 6, 3), coupon_rate=0.13
)
bond.settlement_date(date(2026, 6, 2))  # T+2 -> 2026-06-04, the published value date
clean_price_from_yield(bond, date(2026, 9, 15), 0.146, uz_yield_convention())
```

### The CBU yield curve

The Central Bank publishes its government securities curve as a **Nelson-Siegel** model
in the Diebold–Li parameterisation, on **continuous compounding**, every Wednesday by
10:00 — including the parameters themselves. `bondlab.NelsonSiegel` is that curve, so a
UZS position can be valued on the official parameters rather than a private refit:

```python
from bondlab import NelsonSiegel

curve = NelsonSiegel(beta0=0.145, beta1=-0.025, beta2=0.030, decay=0.60)
curve.zero_rate(3.0), curve.instantaneous_forward(3.0), curve.par_yield(3.0)
curve.to_discount_curve(reference_date=..., pillar_dates=[...])  # feeds the whole library
```

Two things in the published methodology are handled explicitly rather than worked around,
both documented in the module:

- **λ is written two different ways.** Paragraph 5(a) writes the forward with `exp(−τ/λ)`
  (λ a time scale) and 5(c) writes the zero curve with `exp(−λτ)` (λ a rate). These are
  reciprocals. The module implements the Diebold–Li form of 5(c), since that is the paper
  the methodology cites, and offers `NelsonSiegel.with_time_scale(...)` for the other.
- **The forward identity in paragraph 4(a) is a typo.** It prints `F(τ) = −y′(τ)/y(τ)`,
  which is not a rate and does not follow from `D(τ) = exp(−τy(τ))`. The relation that
  does follow — `f(τ) = y(τ) + τ y′(τ)` — is what is implemented, and a test checks it.

### What is sourced, and what is not

Taken from CBU auction announcements: nominal **1,000,000 sum** per security, **T+2**
settlement, tenors quoted in **days** (364-day bills, 1,095-day bonds), the 182-day roll,
and two-decimal auction rounding.

**Not published anywhere I could find: the accrued-interest day count.** The presets fill
in ACT/365F and say so in their own docstrings — under Invariant 3 a preset is a statement
of what was assumed, not a claim that the assumption is right. Check it against the term
sheet before trading off these numbers.

The earlier `UZ_GCB` registry bundle and `FixedRateBond.uz_gcb` preset were **removed
rather than corrected**: a `MarketConventions` bundle can only express parameter values
for the generic month roll, so any bundle for this market would necessarily generate the
wrong schedule. No preset is better than a wrong one.

```bash
.venv/Scripts/python examples/uzbek_government_bonds.py
```

## Design decisions, and why

These were decided deliberately rather than by drift. `CLAUDE.md` records them as
binding.

**`Protocol`, never `ABC`.** There is no shared implementation to inherit — `Thirty360`
and `ActActISDA` have nothing in common but a signature. Structural typing lets a desk
supply its own `HolidayCalendar` from an internal holiday service without importing
anything from `bondlab`.

**The curve stores log discount factors.** A discount factor is convention-free; a zero
rate does not exist as a number until you name a compounding. `-ln P / t` is 0/0 at the
reference date, which is exactly where deposit bootstrapping lives. And forwards become
differences of stored values, so a curve's forwards and its discount factors cannot
disagree in the eighth decimal. Consequently `curve.df(d)` takes no convention at all,
while `curve.zero_rate(d, compounding=..., frequency=...)` requires one with no default.

**Risk measures are free functions, not methods.** Six instrument types times a dozen
risk measures is a combinatorial method explosion recompiled onto every new instrument.
More importantly, effective duration needs a *market* — as a method it would either
smuggle market state into a frozen instrument or take the market as an argument anyway.
The line drawn: **instruments describe, functions compute.** An instrument owns only
what its own contract defines with zero market input (`schedule`, `cashflows()`,
`accrued_interest(settlement)`).

**Scalar public API.** `numpy` lives inside single-instrument discounting and inside
curve and lattice internals. `curve.discount_factors(dates)` is the one public
array-valued method, and it exists because the Z-spread and OAS solvers evaluate a whole
leg per iteration. Cross-instrument vectorization is deferred until benchmarks justify
the API complexity.

## Things that are easy to get wrong, and what this does instead

**Street time is measured in coupon periods, not day-count years.** A full coupon period
is exactly `1/f` of a year no matter how many days it contains. Measuring it with an
ACT/365 year fraction instead reprices every bond by a few basis points.

**Ex-dividend accrued interest is negative.** A gilt settling inside its seven business
day ex-dividend period rebates the unearned coupon, so the clean price exceeds the dirty
price. `bond.accrued_interest(settlement)` returns a negative number and the forgone
coupon is dropped from the price.

**A bootstrap with a non-local interpolator needs more than one pass.** Adding a later
pillar under monotone convex or any spline moves the curve *behind* it, so the
sequential pass leaves earlier instruments mispriced by ~1e-4. `bootstrap()` sweeps to a
fixed point; every scheme then reprices its inputs to the floating-point floor.

**A bumped curve must be re-fitted under the base curve's own scheme.** Otherwise the
interpolation difference sits in the numerator of the finite difference and does not
cancel. Getting this wrong turns an effective convexity of `+72` into `-4745`.
`DiscountCurve` carries its scheme so `shifted()` cannot get it wrong.

**Effective convexity of a callable bond is not a 1bp number.** The exercise boundary is
discrete — lattice nodes flip in and out of exercise as the curve moves — and a second
difference divides by `bump²`, amplifying those kinks by 10⁸ at 1bp. On a 10y bond
callable at par the estimate runs −909 at 1bp, −259 at 5bp, −99 at 25bp and settles near
−56 by 50bp. The default bump for convexity is therefore **50bp** while duration stays at
1bp, the UI reports which bump produced each number, and a test pins the option-free case
at 72.30 across every bump size — which is how you can tell the instability belongs to the
option and not to the machinery.

**Hull-White branching should not be a hard-coded switch.** With space step `√(3V)` and
descendants chosen by rounding, every probability is positive automatically and Hull's
upper/lower branching switch *emerges* — the tree stops widening by itself, with no
`j_max` constant to tune. The lattice time grid is the union of every coupon and
exercise date with a filler grid, so a Bermudan call is never valued a few days early.

## Correctness

Expected values in the test suite come from an external source, a closed-form identity,
or an independently-derived property — never from the implementation's own output.

| Property | Tolerance |
|---|---|
| ISDA 2006 §4.16 worked examples, every day count | exact |
| Price → yield → price round trip (Hypothesis, randomized bonds) | 1e-12 |
| Analytic duration/convexity vs central difference | 1e-6 / 1e-4 |
| Bootstrapped curve reprices its own inputs, all 5 schemes | 1e-11 |
| Monotone convex forward positivity and pillar exactness | exact |
| Z-spread of a bond priced off its own curve | 1e-12 |
| FRN discount margin round trip | 1e-10 |
| **Lattice reprices zeros to the input curve** | **1e-8** |
| Callable with unreachable strike → option-free value | 1e-10 |
| OAS → price → OAS round trip | 1e-10 |
| Option-free effective convexity, bump-invariant 1bp–100bp | 0.2% |
| UI output equals library output, per market and per yield | exact |

**393 tests, 88% branch coverage**, of which three property suites run under Hypothesis
over randomized valid instruments. Two of the bugs listed above were found that way, not
by inspection: the simple-interest pole on a long zero, and the entitlement of a coupon
whose payment was rolled past settlement.

QuantLib parity tests live in `tests/parity/`, are marked `@pytest.mark.parity`, and are
excluded from the default run. QuantLib is a **test oracle only** and never a runtime
dependency. CI additionally enforces the invariants mechanically: it fails the build on
any `# type: ignore`, any `import pandas` under `src/bondlab/`, and any mention of
QuantLib outside `tests/parity/`.

## Commands

```bash
.venv/Scripts/python -m pytest
```

```bash
.venv/Scripts/python -m mypy
```

```bash
.venv/Scripts/python -m ruff check .
```

```bash
.venv/Scripts/python -m bondlab.ui
```

The UI is an optional, **stdlib-only** subpackage. It imports the core; the core never
imports it, and it computes nothing — every number on the page comes from a library call
(`src/bondlab/ui/service.py` is a translation layer with no arithmetic in it).

## Licence

MIT.
