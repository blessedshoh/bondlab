"""Typed extraction of JSON request fields.

JSON decodes to :class:`object`, and the rest of the package refuses ``Any``. These
helpers are the boundary: they narrow untyped input to concrete types once, with an
actionable error naming the offending field, so that everything downstream is typed.

An unparseable field is a client error and must say which field and what was received —
"invalid input" is exactly the error message Invariant 7 exists to prevent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date

__all__ = [
    "PayloadError",
    "as_mapping",
    "field_bool",
    "field_date",
    "field_float",
    "field_int",
    "field_mapping",
    "field_sequence",
    "field_str",
    "optional_date",
    "optional_float",
]


class PayloadError(ValueError):
    """A malformed request field, named."""


def as_mapping(payload: object, *, what: str = "request body") -> Mapping[str, object]:
    """Narrow a decoded JSON value to an object mapping."""
    if not isinstance(payload, Mapping):
        msg = f"{what} must be a JSON object; received {type(payload).__name__}"
        raise PayloadError(msg)
    return {str(k): v for k, v in payload.items()}


def _require(payload: Mapping[str, object], name: str) -> object:
    if name not in payload:
        available = ", ".join(sorted(payload)) or "(none)"
        msg = f"missing required field {name!r}; the request supplied: {available}"
        raise PayloadError(msg)
    return payload[name]


def field_str(payload: Mapping[str, object], name: str) -> str:
    """Return a required string field."""
    value = _require(payload, name)
    if not isinstance(value, str):
        msg = f"field {name!r} must be a string; received {value!r}"
        raise PayloadError(msg)
    return value


def field_float(payload: Mapping[str, object], name: str) -> float:
    """Return a required numeric field."""
    value = _require(payload, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"field {name!r} must be a number; received {value!r}"
        raise PayloadError(msg)
    if not math.isfinite(value):
        msg = f"field {name!r} must be a finite number; received {value!r}"
        raise PayloadError(msg)
    return float(value)


def optional_float(payload: Mapping[str, object], name: str) -> float | None:
    """Return a numeric field, or ``None`` when absent or explicitly null."""
    value = payload.get(name)
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"field {name!r} must be a number or null; received {value!r}"
        raise PayloadError(msg)
    if not math.isfinite(value):
        msg = f"field {name!r} must be a finite number; received {value!r}"
        raise PayloadError(msg)
    return float(value)


def field_int(payload: Mapping[str, object], name: str) -> int:
    """Return a required integer field."""
    value = _require(payload, name)
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        msg = f"field {name!r} must be an integer; received {value!r}"
        raise PayloadError(msg)
    return value


def field_bool(payload: Mapping[str, object], name: str) -> bool:
    """Return a required boolean field."""
    value = _require(payload, name)
    if not isinstance(value, bool):
        msg = f"field {name!r} must be true or false; received {value!r}"
        raise PayloadError(msg)
    return value


def field_date(payload: Mapping[str, object], name: str) -> date:
    """Return a required ISO-8601 date field.

    Dates cross the wire as ``YYYY-MM-DD`` strings and become :class:`datetime.date`
    here. No :class:`~datetime.date` ever enters the core as a string (Invariant 5).
    """
    raw = field_str(payload, name)
    try:
        return date.fromisoformat(raw)
    except ValueError as error:
        msg = f"field {name!r} must be an ISO-8601 date such as 2026-08-03; received {raw!r}"
        raise PayloadError(msg) from error


def optional_date(payload: Mapping[str, object], name: str) -> date | None:
    """Return an ISO-8601 date field, or ``None`` when absent, null, or empty."""
    value = payload.get(name)
    if value is None or value == "":
        return None
    return field_date(payload, name)


def field_sequence(payload: Mapping[str, object], name: str) -> Sequence[object]:
    """Return a required array field."""
    value = _require(payload, name)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        msg = f"field {name!r} must be an array; received {value!r}"
        raise PayloadError(msg)
    return value


def field_mapping(payload: Mapping[str, object], name: str) -> Mapping[str, object]:
    """Return a required nested object field."""
    return as_mapping(_require(payload, name), what=f"field {name!r}")
