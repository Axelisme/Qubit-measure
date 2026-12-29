"""Historical fixed detune and classified-count document contracts."""

import numpy as np
import pytest
from pydantic import JsonValue
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.datafile import Axis, DataVariable, JsonObject, Variable

from migrations.run_values import (
    ReadoutClassesSpec,
    RunValueAxis,
    RunValueSpec,
    decode_run_values,
    encode_detune,
)

SCALAR = RunValueSpec(
    field_name="fixed", wire_name="start", unit="s", scale=1e-6, allow_unknown=True
)
VECTOR = RunValueSpec(
    field_name="offsets",
    wire_name="applied_offsets",
    unit="Hz",
    scale=1e6,
    dtype=np.float64,
    allow_unknown=True,
    axis=RunValueAxis(variable=DataVariable("signals"), label="Tone"),
)
SIGNALS = {"signals": Variable(np.zeros(2), (Axis("Tone", "", np.array([2, 5])),), "V")}


def test_detune_encoding_keeps_tone_order_units_and_unknown() -> None:
    doc = encode_detune(SIGNALS, (VECTOR,), np.array([np.nan, -0.5]))
    assert doc == {
        "version": 1,
        "values": {"applied_offsets": {"unit": "Hz", "value": [None, -500000.0]}},
    }
    restored = decode_run_values({"run_values": doc}, (VECTOR,), SIGNALS)
    np.testing.assert_array_equal(
        restored.vector("offsets", dtype=np.float64), [np.nan, -0.5]
    )
    unknown = encode_detune({}, (SCALAR,), None)
    assert unknown == {"version": 1, "values": {"start": {"unit": "s", "value": None}}}


@pytest.mark.parametrize("document", [None, {"version": 1, "values": {}}])
def test_missing_document_and_entry_share_the_declared_unknown_policy(
    document: JsonObject | None,
) -> None:
    docs = {} if document is None else {"run_values": document}
    restored = decode_run_values(docs, (SCALAR, VECTOR), SIGNALS)
    assert restored.result_fields()["fixed"] is None
    np.testing.assert_array_equal(
        restored.vector("offsets", dtype=np.float64), [np.nan, np.nan]
    )
    with pytest.raises(ValueError, match="readout_classes.*missing"):
        decode_run_values(docs, (ReadoutClassesSpec(field_name="stats.classes"),), {})


@pytest.mark.parametrize("version", [True, 1.0, "1", 2, None])
def test_invalid_version_is_not_a_missing_document(version: JsonValue) -> None:
    document: JsonObject = {"values": {}}
    if version is not None:
        document["version"] = version
    with pytest.raises(ValueError, match=r"/docs/run_values/version"):
        decode_run_values({"run_values": document}, (SCALAR,), {})


@pytest.mark.parametrize(
    ("document", "suffix"),
    [
        ({"version": 1, "values": []}, "values"),
        ({"version": 1, "values": {"start": None}}, "values/start"),
        ({"version": 1, "values": {"start": {"value": 0.25}}}, "values/start/unit"),
        (
            {"version": 1, "values": {"start": {"unit": "us", "value": 0.25}}},
            "values/start/unit",
        ),
        ({"version": 1, "values": {"start": {"unit": "s"}}}, "values/start/value"),
        (
            {"version": 1, "values": {"start": {"unit": "s", "value": True}}},
            "values/start/value",
        ),
        (
            {"version": 1, "values": {"start": {"unit": "s", "value": "0.25"}}},
            "values/start/value",
        ),
        (
            {"version": 1, "values": {"start": {"unit": "s", "value": [0.25]}}},
            "values/start/value",
        ),
    ],
)
def test_malformed_declared_scalar_is_not_unknown(
    document: JsonObject, suffix: str
) -> None:
    with pytest.raises(ValueError, match=rf"/docs/run_values/{suffix}:"):
        decode_run_values({"run_values": document}, (SCALAR,), {})


@pytest.mark.parametrize("value", [None, [0.25], [[0.25], [None]], [False, None]])
def test_malformed_vector_is_not_replaced_with_unknown(value: JsonValue) -> None:
    document: JsonObject = {
        "version": 1,
        "values": {"applied_offsets": {"unit": "Hz", "value": value}},
    }
    with pytest.raises(
        ValueError, match=r"/docs/run_values/values/applied_offsets/value"
    ):
        decode_run_values({"run_values": document}, (VECTOR,), SIGNALS)


def test_classified_counts_require_ordered_distinct_labels_and_a_valid_table() -> None:
    classes = ReadoutClassesSpec(field_name="stats.classes")
    circle: JsonObject = {"labels": ["e", "g", "other"], "confusion": None}
    document: JsonObject = {
        "version": 1,
        "values": {"readout_classes": {"value": [circle]}},
    }
    restored = decode_run_values({"run_values": document}, (classes,), {})
    assert restored.readout_classes("stats.classes") == (
        ReadoutClasses(("e", "g", "other"), None),
    )
    circle["labels"] = ["g", "g", "other"]
    with pytest.raises(ValueError, match="readout_classes/value.*distinct"):
        decode_run_values({"run_values": document}, (classes,), {})
    circle["labels"] = ["e", "g"]
    circle["confusion"] = [[1.0, 0.0]]
    with pytest.raises(ValueError, match="readout_classes/value.*shape"):
        decode_run_values({"run_values": document}, (classes,), {})
