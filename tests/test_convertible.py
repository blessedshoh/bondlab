"""Convertible bond on a CRR stock tree, pinned to the coursework workbook.

Expected values: ``FixedIncomeDeriv_ All_Models.xlsm``, sheet ``Convertible Bond``,
built independently in Excel.
"""

from __future__ import annotations

import pytest

from bondlab.models.convertible import ConvertibleMarket, ConvertibleTerms, value_convertible

TERMS = ConvertibleTerms(
    face=1000.0, coupon_rate=0.10, conversion_ratio=15.0, years=3, coupon_on_conversion=True
)
MARKET = ConvertibleMarket(stock_price=100.0, volatility=0.20, rate=0.05, dividend_yield=0.09)


def test_workbook_convertible() -> None:
    result = value_convertible(TERMS, MARKET)
    assert result.value == pytest.approx(1504.0110866921, abs=1e-8)  # Convertible Bond!H4
    today = result.nodes[0][0]
    assert today.hold == pytest.approx(1504.0110866921, abs=1e-8)  # I18
    assert today.convert == pytest.approx(1500.0, abs=1e-12)  # I19
    assert not today.converts  # I21: "Hold"
    assert result.up_probability == pytest.approx(0.3527900730, abs=1e-10)  # C20


def test_tree_shape() -> None:
    result = value_convertible(TERMS, MARKET)
    assert [len(level) for level in result.nodes] == [1, 2, 3, 4]
    top = result.nodes[3][-1]
    assert top.stock == pytest.approx(100.0 * 1.2214027581602**3, rel=1e-12)  # three up moves


def test_deep_in_the_money_converts_everywhere() -> None:
    rich = ConvertibleMarket(stock_price=1000.0, volatility=0.20, rate=0.05, dividend_yield=0.09)
    result = value_convertible(TERMS, rich)
    assert all(node.converts for level in result.nodes[1:] for node in level)
    assert result.value == pytest.approx(result.nodes[0][0].convert, rel=1e-12)


def test_no_coupon_on_conversion_lowers_the_convert_value() -> None:
    without = ConvertibleTerms(
        face=1000.0, coupon_rate=0.10, conversion_ratio=15.0, years=3, coupon_on_conversion=False
    )
    assert value_convertible(without, MARKET).value <= value_convertible(TERMS, MARKET).value


def test_bad_inputs_are_named() -> None:
    with pytest.raises(ValueError, match="years"):
        ConvertibleTerms(
            face=1000.0, coupon_rate=0.1, conversion_ratio=15.0, years=0, coupon_on_conversion=True
        )
    with pytest.raises(ValueError, match="stock_price"):
        ConvertibleMarket(stock_price=-1.0, volatility=0.2, rate=0.05, dividend_yield=0.0)
    with pytest.raises(ValueError, match="probability"):
        value_convertible(
            TERMS,
            ConvertibleMarket(stock_price=100.0, volatility=0.01, rate=0.5, dividend_yield=0.0),
        )
