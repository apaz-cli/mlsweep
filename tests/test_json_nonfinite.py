"""NaN and inf metrics must reach the browser as valid JSON.

``JSON.parse`` rejects bare ``NaN``/``Infinity``.  The live view would drop
the whole event, and with it every other metric logged in the same call.
"""

import dataclasses
import json

from mlsweep._manager_http import _json_dumps


def _reject(token):
    raise ValueError(f"not JSON: {token}")


def _browser_parse(text):
    """Parse like the browser does, rejecting NaN and Infinity."""
    return json.loads(text, parse_constant=_reject)


def test_non_finite_floats_become_null():
    event = {"type": "metric", "data": {"loss": float("nan"), "lr": 1e-4,
                                        "grad": [float("inf"), -float("inf"), 2.0]}}
    text = _json_dumps(event)
    assert _browser_parse(text) == {
        "type": "metric", "data": {"loss": None, "lr": 1e-4, "grad": [None, None, 2.0]}}


def test_dataclasses_are_cleaned_too():
    @dataclasses.dataclass
    class Row:
        value: float

    assert _browser_parse(_json_dumps([Row(float("nan")), Row(1.5)])) == [{"value": None}, {"value": 1.5}]


def test_finite_values_are_unchanged():
    assert _json_dumps({"a": 1.0, "b": [1, "x", None]}) == json.dumps({"a": 1.0, "b": [1, "x", None]})
