"""Kalotay-Williams-Fabozzi binomial rate tree, pinned to the coursework workbooks.

Expected values: ``FixedIncomeDeriv_ All_Models.xlsm`` (sheet ``Binomial Tree``) and
``FI_final_ShohruhM.xlsx`` (sheet ``Q1``), both built independently in Excel. The
workbooks hold each level's lowest-node rate as a typed number (found by Goal Seek), so
those tests build the tree from the same rates; calibration is tested separately.
"""

from __future__ import annotations

import math
from itertools import pairwise

import pytest

from bondlab.models.kwf_tree import RateTree, calibrate_rate_tree, value_on_tree


def test_workbook_callable() -> None:
    tree = RateTree(volatility=0.10, lowest_rates=(0.035, 0.0407361919503, 0.0324627558493))
    result = value_on_tree(
        tree,
        face=100.0,
        coupon_rate=0.04,
        years=3,
        call_price=100.0,
        put_price=None,
        first_exercise_year=1,
    )
    assert result.value == pytest.approx(99.8150009406, abs=1e-9)  # Binomial Tree!H18
    assert tree.level_rates(1)[1] == pytest.approx(0.0497552972051, abs=1e-12)  # K17
    assert tree.level_rates(2)[2] == pytest.approx(0.0484287409295, abs=1e-12)  # N14
    assert result.option_value == pytest.approx(result.straight_value - result.value, abs=1e-12)


def test_nvidia_callable() -> None:
    tree = RateTree(
        volatility=0.1416,
        lowest_rates=(
            0.04858,
            0.04429295078145,
            0.03702950670663,
            0.03191253030166,
            0.02753050362923,
        ),
    )
    result = value_on_tree(
        tree,
        face=1000.0,
        coupon_rate=0.05,
        years=5,
        call_price=985.0,
        put_price=None,
        first_exercise_year=3,
    )  # Q1: no call check in years 1-2 (K24, N21)
    assert result.value == pytest.approx(982.2212369016, abs=1e-8)  # FI_final_ShohruhM.xlsx, Q1!C21


def test_calibrated_tree_reprices_its_par_curve() -> None:
    par = (0.035, 0.042, 0.047, 0.052)
    tree = calibrate_rate_tree(par, volatility=0.10)
    assert len(tree.lowest_rates) == len(par)
    assert tree.lowest_rates[0] == pytest.approx(0.035, abs=1e-15)
    for years, coupon in enumerate(par, start=1):
        straight = value_on_tree(
            tree,
            face=100.0,
            coupon_rate=coupon,
            years=years,
            call_price=None,
            put_price=None,
            first_exercise_year=1,
        )
        assert straight.value == pytest.approx(100.0, abs=1e-10)


def test_neighbouring_nodes_are_two_sigma_apart() -> None:
    tree = RateTree(volatility=0.12, lowest_rates=(0.03, 0.028, 0.026))
    rates = tree.level_rates(2)
    assert len(rates) == 3
    for low, high in pairwise(rates):
        assert high / low == pytest.approx(math.exp(2 * 0.12), rel=1e-14)


def test_unreachable_call_equals_straight() -> None:
    tree = calibrate_rate_tree((0.035, 0.042, 0.047), volatility=0.10)
    result = value_on_tree(
        tree,
        face=100.0,
        coupon_rate=0.06,
        years=3,
        call_price=1e6,
        put_price=None,
        first_exercise_year=1,
    )
    assert result.value == pytest.approx(result.straight_value, abs=1e-12)
    assert result.option_value == pytest.approx(0.0, abs=1e-12)


def test_put_floor() -> None:
    tree = calibrate_rate_tree((0.035, 0.042, 0.047), volatility=0.10)
    result = value_on_tree(
        tree,
        face=100.0,
        coupon_rate=0.02,
        years=3,
        call_price=None,
        put_price=100.0,
        first_exercise_year=1,
    )
    assert result.value >= result.straight_value
    assert result.option_value == pytest.approx(result.value - result.straight_value, abs=1e-12)
    exercised = [node for level in result.nodes for node in level if node.exercised]
    assert exercised
    assert all(node.value == pytest.approx(100.0, abs=1e-12) for node in exercised)


def test_bad_inputs_are_named() -> None:
    with pytest.raises(ValueError, match="volatility"):
        RateTree(volatility=-0.1, lowest_rates=(0.03,))
    tree = RateTree(volatility=0.1, lowest_rates=(0.03, 0.03))
    with pytest.raises(ValueError, match="years"):
        value_on_tree(
            tree,
            face=100.0,
            coupon_rate=0.04,
            years=3,
            call_price=None,
            put_price=None,
            first_exercise_year=1,
        )
    with pytest.raises(ValueError, match="first_exercise_year"):
        value_on_tree(
            tree,
            face=100.0,
            coupon_rate=0.04,
            years=2,
            call_price=100.0,
            put_price=None,
            first_exercise_year=0,
        )
    with pytest.raises(ValueError, match="both"):
        value_on_tree(
            tree,
            face=100.0,
            coupon_rate=0.04,
            years=2,
            call_price=100.0,
            put_price=100.0,
            first_exercise_year=1,
        )
