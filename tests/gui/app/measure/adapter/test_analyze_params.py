"""Option declarations: what they describe, what they accept, what they refuse."""

from __future__ import annotations

from dataclasses import make_dataclass
from typing import Annotated, Any, Literal

import pytest
from pydantic import Field
from pydantic.dataclasses import dataclass as validated_dataclass
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.gui.app.measure.adapter.analyze_params import (
    describe_analyze_params,
    reconstruct_params,
)


@validated_dataclass(frozen=True)
class _Options:
    note: str
    signal: Annotated[
        Literal["iq", "magnitude"],
        FieldMeta(label="Align on", choice_labels=("Complex IQ", "Magnitude")),
    ] = "iq"
    cutoff: Annotated[
        float | None,
        FieldMeta(label="Cutoff", unit="a.u.", decimals=3, description="Blank keeps."),
    ] = None
    skip: Annotated[int, FieldMeta(label="Skip points"), Field(ge=0)] = 2
    enabled: bool = True


VALUES = {
    "note": "",
    "signal": "magnitude",
    "cutoff": 2,
    "skip": 0,
    "enabled": False,
}


def test_a_declaration_is_described_as_written_and_rebuilds_its_values() -> None:
    assert describe_analyze_params(_Options) == [
        {"name": "note", "type": "str", "label": "note"},
        {
            "name": "signal",
            "type": "str",
            "label": "Align on",
            "choices": ["iq", "magnitude"],
            "default": "iq",
        },
        {
            "name": "cutoff",
            "type": "float",
            "label": "Cutoff",
            "optional": True,
            "unit": "a.u.",
            "decimals": 3,
            "description": "Blank keeps.",
            "default": None,
        },
        {"name": "skip", "type": "int", "label": "Skip points", "default": 2},
        {"name": "enabled", "type": "bool", "label": "enabled", "default": True},
    ]
    rebuilt = reconstruct_params(_Options, VALUES)
    assert rebuilt == _Options("", "magnitude", 2.0, 0, False)
    assert reconstruct_params(_Options, {**VALUES, "cutoff": None}).cutoff is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"extra": 1}, "Unknown analyze params: extra"),
        ({"skip": True}, "expects int"),
        ({"cutoff": True}, "expects float"),
        ({"cutoff": "0.5"}, "expects float"),
        ({"note": 1}, "expects str"),
        ({"enabled": "yes"}, "expects bool"),
        ({"signal": "Magnitude"}, "must be one of"),
        ({"skip": None}, "expects int"),
        ({"skip": -1}, "greater than or equal to 0"),
    ],
)
def test_values_outside_the_declaration_are_refused(
    change: dict[str, object], reason: str
) -> None:
    with pytest.raises((RuntimeError, ValueError), match=reason):
        reconstruct_params(_Options, {**VALUES, **change})


def test_a_plain_dataclass_gets_the_same_checks() -> None:
    plain: Any = make_dataclass("Plain", [("gain", float)])
    assert type(reconstruct_params(plain, {"gain": 2}).gain) is float
    with pytest.raises(RuntimeError, match="Missing analyze params: gain"):
        reconstruct_params(plain, {})


_Choice = Literal["iq", "magnitude"]


@pytest.mark.parametrize(
    ("annotation", "reason"),
    [
        (list[int], "Unsupported analyze parameter annotation"),
        (Literal["a", 1], "one type"),
        (int | str, "only Optional"),
        (Annotated[_Choice, FieldMeta(choice_labels=("IQ",))], "every choice"),
        (Annotated[_Choice, FieldMeta(choice_labels=("IQ", "IQ"))], "every choice"),
    ],
)
def test_an_unusable_declaration_fails_when_described(
    annotation: Any, reason: str
) -> None:
    with pytest.raises(TypeError, match=reason):
        describe_analyze_params(make_dataclass("P", [("field", annotation)]))
