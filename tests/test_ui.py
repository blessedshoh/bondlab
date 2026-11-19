"""The calculator front end, exercised over real HTTP.

The most important test here is the last one: the page's numbers must equal the
library's numbers for the same inputs. That is the contract the UI exists under — it is
a transport and a renderer, and if it ever starts computing, this test fails.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from datetime import date
from http.server import ThreadingHTTPServer
from typing import cast

import pytest

from bondlab import (
    MARKETS,
    YieldConvention,
    analytic_risk,
    clean_price_from_yield,
)
from bondlab.ui.payloads import PayloadError, as_mapping, field_date, field_float, field_int
from bondlab.ui.server import _Handler
from bondlab.ui.service import handle


@pytest.fixture(scope="module")
def base_url() -> Iterator[str]:
    """Run the real server on an ephemeral loopback port for the module."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _post(base: str, route: str, body: Mapping[str, object]) -> Mapping[str, object]:
    request = urllib.request.Request(  # noqa: S310 - loopback, fixed scheme
        f"{base}/api/{route}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request) as response:  # noqa: S310
        return cast("Mapping[str, object]", json.loads(response.read()))


def _post_error(base: str, route: str, body: Mapping[str, object]) -> str:
    request = urllib.request.Request(  # noqa: S310
        f"{base}/api/{route}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request):  # noqa: S310
            pytest.fail("expected an HTTP error")
    except urllib.error.HTTPError as error:
        with error:
            payload = json.loads(error.read())
        return str(payload["error"])


BOND = {
    "market": "UST",
    "issueDate": "2024-02-15",
    "maturityDate": "2034-02-15",
    "couponRate": 4.0,
}


# --- transport -------------------------------------------------------------


def test_the_page_is_served_and_is_self_contained(base_url: str) -> None:
    """A strict CSP is only honest if the page really fetches nothing."""
    with urllib.request.urlopen(f"{base_url}/") as response:  # noqa: S310
        body = response.read().decode()
        headers = response.headers
    assert response.status == 200
    assert "Content-Security-Policy" in headers
    assert "nosniff" in headers["X-Content-Type-Options"]
    assert "<title>bondlab" in body
    for forbidden in ("http://", "https://", "cdn.", "<script src"):
        assert forbidden not in body


def test_unknown_paths_are_404(base_url: str) -> None:
    for path in ("/nope", "/api/"):
        request = urllib.request.Request(f"{base_url}{path}")  # noqa: S310
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)  # noqa: S310
        with caught.value as error:
            assert error.code in (404, 501)


def test_malformed_json_is_reported_not_swallowed(base_url: str) -> None:
    request = urllib.request.Request(  # noqa: S310
        f"{base_url}/api/price",
        data=b"{not json",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request)  # noqa: S310
    with caught.value as error:
        assert "malformed JSON" in json.loads(error.read())["error"]


# --- routes ----------------------------------------------------------------


def test_reference_route_serves_the_registry(base_url: str) -> None:
    """The UI must not hard-code a market; it asks the registry."""
    data = _post(base_url, "reference", {})
    codes = {m["code"] for m in cast("list[Mapping[str, object]]", data["markets"])}
    assert codes == set(MARKETS)
    assert "ACT/ACT ICMA" in cast("list[str]", data["dayCounts"])
    assert "MonotoneConvex" in cast("list[str]", data["schemes"])


def test_price_route_round_trips_price_and_yield(base_url: str) -> None:
    by_yield = _post(
        base_url, "price", {"bond": BOND, "settlement": "2026-08-03", "yieldPercent": 4.5}
    )
    by_price = _post(
        base_url,
        "price",
        {
            "bond": BOND,
            "settlement": "2026-08-03",
            "cleanPrice": by_yield["cleanPrice"],
        },
    )
    assert by_price["yieldPercent"] == pytest.approx(4.5, abs=1e-10)
    assert by_price["cleanPrice"] == pytest.approx(cast("float", by_yield["cleanPrice"]), abs=1e-10)


def test_price_route_returns_the_schedule_and_the_chart(base_url: str) -> None:
    data = _post(base_url, "price", {"bond": BOND, "settlement": "2026-08-03", "yieldPercent": 4.5})
    schedule = cast("list[Mapping[str, object]]", data["schedule"])
    assert len(schedule) == 20
    assert schedule[0]["accrualStart"] == "2024-02-15"
    assert len(cast("list[object]", data["priceYieldCurve"])) > 20


def test_price_route_reports_a_gilt_as_ex_dividend(base_url: str) -> None:
    data = _post(
        base_url,
        "price",
        {
            "bond": {
                "market": "GILT",
                "issueDate": "2020-06-07",
                "maturityDate": "2030-06-07",
                "couponRate": 4.5,
            },
            "settlement": "2025-05-29",
            "yieldPercent": 4.2,
        },
    )
    assert data["isExDividend"] is True
    assert cast("float", data["accruedInterest"]) < 0.0
    assert cast("float", data["cleanPrice"]) > cast("float", data["dirtyPrice"])


def test_curve_route_bootstraps_and_reports_its_own_fit_error(base_url: str) -> None:
    data = _post(
        base_url,
        "curve",
        {
            "referenceDate": "2026-08-03",
            "scheme": "MonotoneConvex",
            "deposits": [{"maturityDate": "2026-09-02", "rate": 4.25}],
            "bonds": [
                {"maturityDate": "2028-08-03", "couponRate": 4.4, "cleanPrice": 100},
                {"maturityDate": "2036-08-03", "couponRate": 4.6, "cleanPrice": 100},
            ],
        },
    )
    assert cast("float", data["repriceError"]) < 1e-11
    assert len(cast("list[object]", data["pillars"])) == 3
    assert len(cast("list[object]", data["samples"])) > 50


def test_oas_route_values_a_callable_and_names_its_bump_sizes(base_url: str) -> None:
    """An effective convexity without its bump size is not a usable number."""
    data = _post(
        base_url,
        "oas",
        {
            "referenceDate": "2026-08-03",
            "bond": {
                "market": "UST",
                "issueDate": "2026-08-03",
                "maturityDate": "2036-08-03",
                "couponRate": 5.5,
            },
            "firstCallDate": "2029-08-03",
            "callPrice": 100.0,
            "exerciseStyle": "bermudan",
            "marketCleanPrice": 98.0,
            "flatZeroPercent": 4.5,
            "slopePercent": 0.3,
            "meanReversion": 0.05,
            "volatilityPercent": 1.1,
            "stepsPerYear": 8,
        },
    )
    assert cast("float", data["calibrationError"]) < 1e-10
    assert cast("float", data["cleanPrice"]) == pytest.approx(98.0, abs=1e-8)
    assert cast("float", data["optionValue"]) > 0.0
    assert 0.0 <= cast("float", data["exerciseProbability"]) <= 1.0
    assert data["effectiveDurationBumpBp"] == pytest.approx(1.0)
    assert data["effectiveConvexityBumpBp"] == pytest.approx(50.0)


# --- errors are actionable at the boundary too ------------------------------


def test_an_unknown_route_names_the_ones_that_exist(base_url: str) -> None:
    message = _post_error(base_url, "nonsense", {})
    assert "unknown route" in message
    assert "price" in message


def test_a_core_validation_error_reaches_the_client_verbatim(base_url: str) -> None:
    """Invariant 7 has to survive the transport, or the UI is where errors go to die."""
    message = _post_error(
        base_url,
        "price",
        {
            "bond": {**BOND, "maturityDate": "2020-01-01"},
            "settlement": "2026-08-03",
            "yieldPercent": 4.5,
        },
    )
    assert "2020-01-01" in message
    assert "2024-02-15" in message


def test_a_missing_quote_says_what_was_expected(base_url: str) -> None:
    message = _post_error(base_url, "price", {"bond": BOND, "settlement": "2026-08-03"})
    assert "cleanPrice" in message
    assert "yieldPercent" in message


def test_a_bad_date_names_the_field_and_the_format(base_url: str) -> None:
    message = _post_error(
        base_url,
        "price",
        {"bond": BOND, "settlement": "not-a-date", "yieldPercent": 4.5},
    )
    assert "settlement" in message
    assert "2026-08-03" in message


# --- payload narrowing -----------------------------------------------------


def test_payload_helpers_name_the_offending_field() -> None:
    payload: Mapping[str, object] = {"a": "x", "b": 1.5, "c": True}
    assert field_float(payload, "b") == 1.5
    with pytest.raises(PayloadError, match="field 'a' must be a number"):
        field_float(payload, "a")
    with pytest.raises(PayloadError, match="field 'c' must be an integer"):
        field_int(payload, "c")
    with pytest.raises(PayloadError, match="missing required field 'z'"):
        field_date(payload, "z")
    with pytest.raises(PayloadError, match="must be a JSON object"):
        as_mapping([1, 2, 3])


def test_a_float_that_is_a_whole_number_is_accepted_as_an_integer() -> None:
    assert field_int({"n": 12.0}, "n") == 12


# --- the contract ----------------------------------------------------------


@pytest.mark.parametrize("market", ["UST", "GILT", "BUND", "USD_CORP"])
@pytest.mark.parametrize("ytm", [3.0, 4.5, 6.25])
def test_the_ui_reports_exactly_what_the_library_computes(market: str, ytm: float) -> None:
    """The UI computes nothing. Every number on the page is a library call.

    Checked against the service layer directly rather than over HTTP, so a failure here
    is unambiguously a divergence in the numbers and not a transport problem.
    """
    settlement = date(2026, 8, 3)
    bond = MARKETS[market].build(
        issue_date=date(2024, 2, 15),
        maturity_date=date(2034, 2, 15),
        coupon_rate=ytm / 100.0,
    )
    convention = YieldConvention.street(bond.frequency)
    expected_price = clean_price_from_yield(bond, settlement, ytm / 100.0, convention)
    expected_risk = analytic_risk(bond, settlement, ytm / 100.0, convention)

    served = handle(
        "price",
        {
            "bond": {
                "market": market,
                "issueDate": "2024-02-15",
                "maturityDate": "2034-02-15",
                "couponRate": ytm,
            },
            "settlement": settlement.isoformat(),
            "yieldPercent": ytm,
        },
    )
    assert served["cleanPrice"] == expected_price
    assert served["accruedInterest"] == bond.accrued_interest(settlement)
    assert served["macaulayDuration"] == expected_risk.macaulay_duration
    assert served["modifiedDuration"] == expected_risk.modified_duration
    assert served["dv01"] == expected_risk.dv01
    assert served["convexity"] == expected_risk.convexity


def test_the_service_layer_contains_no_arithmetic_on_prices() -> None:
    """A structural check on the invariant, not just a numerical one.

    ``service.py`` may scale units (rates to percent, spreads to basis points) and index
    into results. It must not contain the operators that would let it *derive* a price:
    exponentiation and the discounting primitives live in the library.

    Checked by parsing the module rather than by grepping it, so prose in a docstring
    cannot fail the test and code cannot pass it by being reformatted.
    """
    import ast  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    path = Path(__file__).parent.parent / "src/bondlab/ui/service.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            pytest.fail(f"exponentiation at line {node.lineno} of {path.name}")
        if isinstance(node, ast.Attribute) and node.attr in {"exp", "log", "sqrt", "power"}:
            pytest.fail(f"a transcendental call at line {node.lineno} of {path.name}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for name in names:
                root = name.split(".")[0]
                assert root not in {"numpy", "scipy", "math"}, (
                    f"{name!r} imported at line {node.lineno}: the UI layer does no maths"
                )


# --- Uzbekistan route ------------------------------------------------------


def test_uzbekistan_route_returns_the_published_182_day_schedule(base_url: str) -> None:
    """The UI must show the Central Bank's dates, not a calendar-month approximation."""
    data = _post(
        base_url,
        "uzbekistan",
        {
            "instrument": "bond",
            "valueDate": "2026-06-04",
            "redemptionDate": "2029-06-03",
            "couponRate": 13.0,
            "settlement": "2026-09-15",
            "curve": {"beta0": 14.5, "beta1": -2.5, "beta2": 3.0, "decay": 0.6},
        },
    )
    schedule = cast("list[Mapping[str, object]]", data["schedule"])
    assert [row["accrualEnd"] for row in schedule] == [
        "2026-12-03",
        "2027-06-03",
        "2027-12-02",
        "2028-06-01",
        "2028-11-30",
        "2029-06-03",
    ]
    assert [row["days"] for row in schedule] == [182, 182, 182, 182, 182, 185]
    assert [row["isStub"] for row in schedule] == [False] * 5 + [True]
    assert data["tenorDays"] == 1095
    assert data["settlementDays"] == 2
    assert data["nominalSum"] == 1_000_000


def test_uzbekistan_route_prices_flat_to_its_own_curve(base_url: str) -> None:
    data = _post(
        base_url,
        "uzbekistan",
        {
            "instrument": "bond",
            "valueDate": "2026-06-04",
            "redemptionDate": "2029-06-03",
            "couponRate": 13.0,
            "settlement": "2026-09-15",
            "curve": {"beta0": 14.5, "beta1": -2.5, "beta2": 3.0, "decay": 0.6},
        },
    )
    assert cast("float", data["zSpreadBasisPoints"]) == pytest.approx(0.0, abs=1e-6)
    assert data["cleanPrice"] == pytest.approx(cast("float", data["curveCleanPrice"]), abs=1e-9)
    assert cast("float", data["priceInSum"]) == pytest.approx(
        cast("float", data["cleanPrice"]) / 100.0 * 1_000_000, rel=1e-12
    )


def test_uzbekistan_route_prices_a_discount_bill(base_url: str) -> None:
    data = _post(
        base_url,
        "uzbekistan",
        {
            "instrument": "bill",
            "valueDate": "2025-01-16",
            "redemptionDate": "2026-01-15",
            "settlement": "2025-01-16",
            "yieldPercent": 12.8,
            "curve": {"beta0": 14.5, "beta1": -2.5, "beta2": 3.0, "decay": 0.6},
        },
    )
    assert data["tenorDays"] == 364
    assert data["accruedInterest"] == 0.0
    assert cast("float", data["cleanPrice"]) < 100.0
    assert data["yieldPercent"] == pytest.approx(12.8, abs=1e-10)


def test_uzbekistan_route_reports_the_curve_parameters(base_url: str) -> None:
    data = _post(
        base_url,
        "uzbekistan",
        {
            "instrument": "bond",
            "valueDate": "2026-06-04",
            "redemptionDate": "2029-06-03",
            "couponRate": 13.0,
            "settlement": "2026-09-15",
            "curve": {"beta0": 14.5, "beta1": -2.5, "beta2": 3.0, "decay": 0.6},
        },
    )
    labels = [row[0] for row in cast("list[list[str]]", data["curveParameters"])]
    assert any("long-run level" in label for label in labels)
    assert any("decay rate" in label for label in labels)
    assert len(cast("list[object]", data["curvePillars"])) == 8
    assert len(cast("list[object]", data["curveSamples"])) > 50


def test_uzbekistan_route_rejects_a_bill_with_no_quote(base_url: str) -> None:
    message = _post_error(
        base_url,
        "uzbekistan",
        {
            "instrument": "bill",
            "valueDate": "2025-01-16",
            "redemptionDate": "2026-01-15",
            "settlement": "2025-01-16",
            "curve": {"beta0": 14.5, "beta1": -2.5, "beta2": 3.0, "decay": 0.6},
        },
    )
    assert "yieldPercent" in message
    assert "cleanPrice" in message
