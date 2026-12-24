"""Persistent CZ gates from library documents to materialized pulses."""

from pathlib import Path

import pytest
from ruamel.yaml import YAML
from zcu_tools.cfg_model import CfgInputValue, module_spec_from_raw
from zcu_tools.resources.context.library import (
    ModuleLibrary,
)

_GATE = "coupler.cz"
_CHILD = "coupler.drive"
_PULSE: dict[str, CfgInputValue] = {
    "type": "pulse",
    "ch": 0,
    "nqz": 1,
    "freq": 100.0,
    "gain": 0.1,
    "phase": 23.0,
    "pre_delay": 0.2,
    "post_delay": 0.4,
    "waveform": {"style": "cosine", "length": 0.5},
}
_GATE_RAW: dict[str, CfgInputValue] = {
    "type": "gate/cz",
    "qubit1": "Q1",
    "qubit2": "Q2",
    "pulse_qubit1": _PULSE,
    "pulse_qubit2": {**_PULSE, "ch": 1, "post_delay": 0.8},
    "correction_qubit1_deg": -12.3,
    "correction_qubit2_deg": None,
}


@pytest.fixture
def library_path(tmp_path: Path) -> Path:
    path = tmp_path / "library.yaml"
    YAML().dump(
        {
            "format": "zcu.module-library",
            "format_version": "3.0",
            "components": {"coupler": {"drive": _PULSE}},
        },
        path,
    )
    return path


def test_cz_gate_round_trips_through_the_library_file(library_path: Path) -> None:
    path = library_path
    library = ModuleLibrary(path)
    with library.edit() as edit:
        edit.set_module(_GATE, module_spec_from_raw(_GATE_RAW))
    reopened = ModuleLibrary(path).snapshot()
    assert reopened.module_keys() == (_GATE, _CHILD)
    gate = reopened.entry_value(_GATE, kind="module")
    first, second = gate["pulse_qubit1"], gate["pulse_qubit2"]
    assert isinstance(first, dict) and first["ch"] == 0
    assert isinstance(second, dict) and second["ch"] == 1
    assert (gate["qubit1"], gate["qubit2"]) == ("Q1", "Q2")
    assert gate["correction_qubit1_deg"] == -12.3
    assert gate["correction_qubit2_deg"] is None


def test_disjoint_edits_of_one_component_merge(
    library_path: Path,
) -> None:
    first = ModuleLibrary(library_path)
    second = ModuleLibrary(library_path)
    with first.edit() as one:
        one.set_module(_GATE, module_spec_from_raw(_GATE_RAW))
        with second.edit() as two:
            two.set_module("coupler.another", module_spec_from_raw(_PULSE))
    assert first.snapshot().module_keys() == ("coupler.another", _GATE, _CHILD)


def test_library_edit_rejects_a_gate_with_a_pulse_key(
    library_path: Path,
) -> None:
    library = ModuleLibrary(library_path)
    before = library_path.read_bytes()
    gate = module_spec_from_raw(_GATE_RAW).model_copy(update={"pulse_qubit1": _CHILD})

    with pytest.raises(ValueError, match="pulse_qubit1"), library.edit() as edit:
        edit.set_module(_GATE, gate)

    assert library.snapshot().module_keys() == (_CHILD,)
    assert library_path.read_bytes() == before


def test_invalid_gate_entries_do_not_hide_valid_specs(tmp_path: Path) -> None:
    path = tmp_path / "library.yaml"
    no_qubit2 = _GATE_RAW.copy()
    del no_qubit2["qubit2"]
    YAML().dump(
        {
            "format": "zcu.module-library",
            "format_version": "3.0",
            "components": {
                "coupler": {
                    "drive": _PULSE,
                    "cz": _GATE_RAW,
                    "missing_name": no_qubit2,
                    "child_key": {**_GATE_RAW, "pulse_qubit2": _CHILD},
                    "bad_correction": {
                        **_GATE_RAW,
                        "correction_qubit1_deg": float("inf"),
                    },
                }
            },
        },
        path,
    )
    snapshot = ModuleLibrary(path).snapshot()
    assert snapshot.module_keys() == (_GATE, _CHILD)
    invalid = snapshot.invalid_entries()
    assert "qubit2" in invalid["coupler.missing_name"]
    assert "pulse_qubit2" in invalid["coupler.child_key"]
    assert "correction_qubit1_deg" in invalid["coupler.bad_correction"]
