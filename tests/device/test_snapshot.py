"""Historical scalar projection uses the public Info value/unit contract."""

from __future__ import annotations

import pytest
from zcu_tools.device import (
    DeviceScalar,
    FakeDeviceInfo,
    YOKOGS200Info,
    snapshot_numeric_values,
    snapshot_scalar_values,
)


def test_snapshot_scalars_preserve_fake_yoko_units_and_omit_missing_names():
    snapshot = {
        "fake": FakeDeviceInfo(address="fake", value=2.0).model_dump(mode="json"),
        "coil": YOKOGS200Info(address="yoko", mode="current", value=0.002).model_dump(
            mode="json"
        ),
        "legacy": {"value": -3.0},
        "irrelevant": {"freq_Hz": 1e9},
    }
    assert snapshot_scalar_values(snapshot, ["fake", "coil", "legacy", "missing"]) == {
        "fake": DeviceScalar(2.0, "native"),
        "coil": DeviceScalar(0.002, "A"),
        "legacy": DeviceScalar(-3.0, "native"),
    }


@pytest.mark.parametrize(
    "info",
    [
        {},
        {"value": True},
        {"value": "1"},
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": 1, "value_unit": ""},
        {"value": 1, "value_unit": None},
    ],
)
def test_present_invalid_scalar_fails_naming_the_device(info):
    with pytest.raises(ValueError, match="bad_coil"):
        snapshot_scalar_values({"bad_coil": info}, ["bad_coil"])


def test_snapshot_numeric_values_skip_unusable_entries_and_keep_order():
    values = snapshot_numeric_values(
        {
            "legacy": {"value": 2},
            "missing": {},
            "bool": {"value": False, "value_unit": None},
            "text": {"value": "1"},
            "nan": {"value": float("nan")},
            "infinite": {"value": float("inf")},
            "bias": {"value": -0.3, "value_unit": "A"},
        }
    )
    assert list(values.items()) == [
        ("legacy", DeviceScalar(2.0, "native")),
        ("bias", DeviceScalar(-0.3, "A")),
    ]


@pytest.mark.parametrize("unit", ["", " ", None, 3])
def test_numeric_snapshot_value_with_invalid_unit_names_device(unit):
    with pytest.raises(ValueError, match="coil.*value_unit"):
        snapshot_numeric_values({"coil": {"value": 3, "value_unit": unit}})
