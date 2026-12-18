"""Part F: the order form matches the API schema; what-if presets go in one batch call.

REQ-F-4 REQ-F-6
"""
from __future__ import annotations

import typing

import pytest

from tests._dash_helpers import DASH, json_block, parse_index
from tests.conftest import require

pytestmark = pytest.mark.part_f


def _controls():
    p = parse_index()
    by = {}
    for c in p.controls:
        by.setdefault(c["name"], []).append(c)
    return p, by


def _literal(field: str) -> set:
    schemas = require("app.schemas")
    ann = schemas.OrderRequest.model_fields[field].annotation
    return set(typing.get_args(ann))


def _bounds(field: str) -> dict:
    schemas = require("app.schemas")
    out = {}
    for m in schemas.OrderRequest.model_fields[field].metadata:
        for k in ("ge", "gt", "le", "lt"):
            if getattr(m, k, None) is not None:
                out[k] = getattr(m, k)
    return out


def test_field_names_match_schema():  # REQ-F-4
    schemas = require("app.schemas")
    _, by = _controls()
    assert set(by) == set(schemas.OrderRequest.model_fields), set(by) ^ set(schemas.OrderRequest.model_fields)


def test_enums_match_schema():  # REQ-F-4
    p, by = _controls()
    assert set(v for v in p.options["city"] if v) == _literal("city")
    assert {c["value"] for c in by["weather"]} == _literal("weather")
    assert {c["value"] for c in by["payment_mode"]} == _literal("payment_mode")
    assert by["promo_used"][0]["type"] == "checkbox"


@pytest.mark.parametrize("field", ["items", "order_value_inr", "distance_km", "rider_load"])
def test_numeric_bounds_match_schema(field):  # REQ-F-4
    _, by = _controls()
    c = by[field][0]
    b = _bounds(field)
    if "ge" in b:
        assert float(c["min"]) == b["ge"]
    if "gt" in b:
        assert float(c["min"]) > b["gt"]
    assert float(c["max"]) == b["le"]
    optional = field in {"distance_km", "rider_load"}
    assert ("required" in c) is not optional


def test_restaurant_and_time_required():  # REQ-F-4
    _, by = _controls()
    assert "required" in by["restaurant_id"][0]
    assert by["order_ts"][0]["type"] == "datetime-local" and "required" in by["order_ts"][0]


EXPECTED_PRESETS = {
    "heavy_rain": {"weather": "heavy_rain"},
    "dinner_rush": {"time": "20:00"},
    "late_night": {"time": "23:30"},
    "promo_on": {"promo_used": 1},
    "long_distance": {"distance_km": 9},
    "large_order": {"items": 12, "order_value_inr": 2400},
}


def test_presets_are_the_six_in_the_spec():  # REQ-F-6
    presets = {p["id"]: p["set"] for p in json_block("presets")}
    assert presets == EXPECTED_PRESETS


def _apply(base: dict, change: dict) -> dict:
    o = dict(base)
    for k, v in change.items():
        if k == "time":
            o["order_ts"] = o["order_ts"][:11] + v + ":00"
        else:
            o[k] = v
    return o


def test_batch_of_base_plus_presets_validates():  # REQ-F-6
    schemas = require("app.schemas")
    base = json_block("defaults")
    orders = [base] + [_apply(base, p["set"]) for p in json_block("presets")]
    batch = schemas.BatchRequest(orders=orders)
    assert len(batch.orders) == 7


def test_whatif_uses_one_batch_call():  # REQ-F-6
    js = (DASH / "app.js").read_text()
    assert js.count("/predict/batch") == 1
