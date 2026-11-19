# bondlab — engineering contract

Fixed income pricing and risk analytics for a desk. **A wrong number is worse than a
missing one.** Correctness of day count conventions and settlement mechanics outranks
feature count, performance, and elegance, in that order.

This file is the contract every session inherits. It is normative, not advisory.

---

## Invariants

1. **Dependency floor.** Core runtime dependencies are `numpy` and `scipy`. Nothing
   else, ever. No `pandas` in `src/bondlab/` outside `ui/`. Adding any runtime
   dependency requires explicit human sign-off before the import is written.
   `bondlab.ui` is an optional, **stdlib-only** presentation layer — it may import from
   the core, never the reverse.
2. **`mypy --strict` passes with zero `# type: ignore` and zero per-module overrides.**
   No `Any` anywhere. If a third-party stub is inadequate, wrap it in a typed adapter
   under `src/bondlab/_external/` — do not suppress.
3. **Never silently default a market convention.** A bond cannot be constructed without
   an explicit day count, frequency, business day convention, and calendar. There are no
   default argument values for convention parameters anywhere in the public API.
   Presets are *named factories* that fill conventions in explicitly and visibly:
   `FixedRateBond.us_treasury(...)`, `uz_treasury_bond(...)`. The preset's body is
   the documentation of what it assumed. Where a preset would have to *guess* an
   unpublished convention, it fills the value in and says in its own docstring that the
   value is assumed and where to check it.
4. **All value objects are `@dataclass(frozen=True, slots=True)`.** No mutable global
   state. The only module-level singleton permitted is the convention registry in
   `conventions/registry.py`, which is explicit, documented, and read-only after import.
5. **Dates are `datetime.date`.** Never `datetime.datetime`, never a string, never a
   float-as-year-fraction in a public signature. Year fractions are outputs of a
   `DayCount`, never inputs to a public API.
6. **Every public function's docstring states the formula and cites a source.** The
   numpydoc `References` section is where the citation goes. Acceptable sources:
   ISDA 2006 Definitions; ICMA Rule 251; Fabozzi, *Handbook of Fixed Income Securities*;
   Hull, *Options, Futures and Other Derivatives*; Andersen & Piterbarg,
   *Interest Rate Modeling*; Hagan & West (2006). Cite the specific section or rule
   number, not just the book.
7. **Errors are actionable.** They name the offending values.
   Good: `ValueError("maturity 2030-01-15 precedes settlement 2031-03-02")`
   Bad:  `ValueError("bad input")`
8. **TDD.** A test must never assert the implementation's own output as its expected
   value — expected values come from a cited external source, a closed-form identity, or
   an independently-derived property.

## Anti-patterns

- Pricing logic in a notebook, a script, or a `main()`.
- `utils.py`, `helpers.py`, `misc.py`, `common.py`. Every module has a domain name.
- A float year fraction where a `date` belongs.
- Wrapping QuantLib and calling it an implementation. **QuantLib is a test oracle only.**
  It appears solely in the `parity` dependency group and solely under `tests/parity/`.
- `except Exception:` to make a test pass.
- Pricing logic inside `ui/`. The UI is a transport and a renderer; it computes nothing.

---

## Settled design decisions

| Decision | Resolution |
|---|---|
| Abstraction mechanism | `Protocol`, never `ABC`. Structural typing so third parties can supply calendars and day counts without importing from us. Conformance is enforced by a parametrised test suite. |
| `DayCount` signature | `year_fraction(start, end, period: CouponPeriod \| None)` — `period` is **required, no default**. ACT/ACT ICMA and ACT/365L raise an actionable error when handed `None`. |
| `DiscountCurve` storage | Canonical representation is **log discount factors** on a pillar time grid. Convention-free, no `t→0` singularity, forwards are exact differences. Interpolators declare their own working space and convert on fit. |
| Compounding | The curve stores none; `zero_rate()` requires `compounding` and `frequency` with no defaults. `df()` takes neither. A yield carries `YieldConvention(compounding, frequency, day_count)` as data. Yields are returned as bare `float` from functions that took an explicit convention. |
| Risk measures | **Free functions** `(instrument, market) -> float` in `risk/`. Instruments describe, functions compute. An instrument owns only what its own contract defines with zero market input: `schedule`, `cashflows()`, `accrued_interest(settlement)`. |
| Vectorization | Public API is scalar. `numpy` lives inside single-instrument discounting and inside curve/lattice internals. `curve.discount_factors(dates) -> NDArray` is the one public array method. |
| Market-specific mechanics | A market gets a module under `markets/` only when its *rules* cannot be expressed by the generic conventions — not when its parameter values merely differ. Uzbek bonds qualify: they roll coupons in fixed 182-day steps, not calendar months. A market whose rules do fit gets a `MarketConventions` bundle in the registry instead, and a market that would need a bundle telling a lie gets **neither** (see the note in `conventions/registry.py`). |

---

## Layout

```
src/bondlab/
  time/          frequency, daycount, calendars, conventions, schedule
  cashflows.py   Cashflow, CashflowLeg, redemption
  instruments/   base, fixed_rate_bond, zero_coupon, frn, callable_bond
  pricing/       solvers, yield_pricing, curve_pricing, spreads
  curves/        interpolation, discount_curve, bootstrap
  models/        hull_white, trinomial, oas
  risk/          analytic, bump
  conventions/   registry
  markets/       market modules whose *mechanics*, not merely whose parameters,
                 differ from the generic conventions (uzbekistan: 182-day coupon roll)
  ui/            OPTIONAL stdlib-only web front end. Imports core; core never imports it.
tests/  golden/ (CSV + provenance column)  property/ (Hypothesis)  parity/ (QuantLib)
```

`time/` is load-bearing. Every price in this library is downstream of its correctness.

## Commands

```bash
.venv/Scripts/python -m pytest            # default run, parity excluded
.venv/Scripts/python -m mypy
.venv/Scripts/python -m ruff check .
.venv/Scripts/python -m bondlab.ui        # launch the calculator UI on :8765
```
