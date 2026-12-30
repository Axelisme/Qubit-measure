"""Analysis results as JSON: the shape, the null values and their paths, the limits."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, IntEnum, StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel, field_serializer
from zcu_tools.gui.app.measure.summary import summarize_analysis


class _Fit(BaseModel):
    frequency: float

    @field_serializer("frequency")
    def serialize_frequency(self, value: float) -> str:
        raise AssertionError("Custom serializers must not run")


@dataclass
class _Result:
    fit: _Fit
    values: object


class _Status(StrEnum):
    READY = "ready"


class _Rank(IntEnum):
    SECOND = 2


class _Sequence(Enum):
    OVERSIZED = tuple(range(65))


def test_fields_arrays_and_complex_become_json_with_nonfinite_paths() -> None:
    projected = summarize_analysis(
        _Result(
            _Fit(frequency=1250.0),
            {
                "grid": np.array([[1.0, np.nan], [np.inf, -np.inf]]),
                "pair": (np.float32(2.5), complex(4.0, np.nan)),
                "plain": [0.0, False, None, "text"],
            },
        )
    )
    assert projected.summary == {
        "fit": {"frequency": 1250.0},
        "values": {
            "grid": [[1.0, None], [None, None]],
            "pair": [2.5, {"real": 4.0, "imag": None}],
            "plain": [0.0, False, None, "text"],
        },
    }
    assert [(issue.path, issue.reason) for issue in projected.invalid] == [
        (f"summary.values.{path}", "non_finite")
        for path in ("grid[0][1]", "grid[1][0]", "grid[1][1]", "pair[1].imag")
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_Status.READY, "ready"),
        (_Rank.SECOND, 2),
        (np.int64(3), 3),
        (np.bool_(True), True),
        (np.array(7), 7),
        (np.longdouble(2.5), 2.5),
        (np.clongdouble(2 + 3j), {"real": 2.0, "imag": 3.0}),
    ],
)
def test_enums_and_numpy_scalars_become_plain_values(
    value: object, expected: object
) -> None:
    projected = summarize_analysis(MappingProxyType({"nested": [{"value": value}]}))
    nested: Any = projected.summary["nested"]
    [item] = nested
    assert item == {"value": expected}
    # json.dumps would accept an IntEnum or StrEnum and hide the difference.
    assert type(item["value"]) is type(expected)
    assert projected.invalid == ()


@pytest.mark.parametrize(
    "oversized",
    [
        np.arange(65).reshape(5, 13),
        [list(range(13)) for _ in range(5)],
        (list(range(32)), np.arange(33)),
        _Sequence.OVERSIZED,
    ],
    ids=["array", "nested", "mixed", "enum"],
)
def test_a_sequence_may_hold_at_most_64_elements(oversized: object) -> None:
    accepted = {"a": np.arange(64).reshape(8, 8), "b": [[0] * 32] * 2, "c": []}
    assert summarize_analysis(accepted).summary["b"] == accepted["b"]
    with pytest.raises(ValueError, match=r"summary\.gg\.trace: 65 .* limit 64"):
        summarize_analysis({"gg": {"trace": oversized}})


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"fit": {1: "key"}}, "summary.fit: mapping key 1 is not a string"),
        ({"fit": [object()]}, "summary.fit[0]: unsupported value type object"),
        (None, "summary: unsupported value type NoneType"),
        ([1], "summary: unsupported value type list"),
        (_Result, "summary: unsupported value type type"),
    ],
)
def test_unsupported_values_are_named_with_their_path(
    value: object, message: str
) -> None:
    with pytest.raises(TypeError, match=re.escape(message)):
        summarize_analysis(value)
