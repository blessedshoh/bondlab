"""Exercise 2: curves and key-rate risk.

Fill in each function below, then check your work against bondlab:

    pytest exercises/test_curves.py

Rules of the game
-----------------
- Work from walkthroughs/02_curves_and_key_rate_risk.ipynb, not from bondlab's
  source (src/bondlab/pricing/textbook.py, curves/nelson_siegel.py and
  risk/hedge.py). Look there only after your version passes.
- Rates are decimals. numpy is allowed; for hedge_amounts, numpy.linalg.solve
  does the work once the system is set up.
"""

from __future__ import annotations


def bootstrap_spots(par_yields: list[float], frequency: int, bill_periods: int) -> list[float]:
    """Return the spot rate at each maturity, given the par yield at each one.

    par_yields[k] is the par yield of the bond paying k + 1 times, one period apart
    (a period is 1/m years). The first `bill_periods` maturities are bills: a single
    payment, so their yields already are spot rates. Each longer bond is worth 100:

        100 = sum_{t<n} (100 c/m) / (1 + z_t/m)^t  +  (100 + 100 c/m) / (1 + z_n/m)^n

    where c is its par yield and z_t the spot rates already found. Solve for z_n.
    """
    raise NotImplementedError("your turn")


def nelson_siegel_zero(t: float, beta0: float, beta1: float, beta2: float, decay: float) -> float:
    """Return the Nelson-Siegel continuously compounded zero rate at t years.

    z(t) = b0 + b1 (1 - e^{-lt}) / (lt) + b2 [(1 - e^{-lt}) / (lt) - e^{-lt}]

    with l the decay. At t = 0 the limit is b0 + b1: handle it without dividing by zero.
    """
    raise NotImplementedError("your turn")


def hedge_amounts(position: list[float], hedges: list[list[float]]) -> list[float]:
    """Return how much of each hedge to hold so the chosen pillars' DV01s are zero.

    position[t]  the position's DV01 at chosen pillar t
    hedges[t][h] hedge h's DV01 (per unit held) at chosen pillar t

    Solve A n = -b, with A = hedges and b = position. One hedge per chosen pillar.
    Edge case: raise ValueError when the hedges cannot be told apart (A is singular).
    """
    raise NotImplementedError("your turn")
