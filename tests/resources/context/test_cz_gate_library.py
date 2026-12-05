"""Persistent CZ gates from library documents to materialized pulses."""

from pathlib import Path

import pytest
from ruamel.yaml import YAML
from zcu_tools.cfg_model import CfgInputMap, CfgInputValue, module_spec_from_raw
from zcu_tools.resources.context.library import (
    LibraryContent,
    LibrarySnapshot,
    ModuleLibrary,
)

_GATE = "coupler.gates.cz"
_CHILD = "coupler.pulses.cz_qubit1"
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
def library_2_0_path(tmp_path: Path) -> Path:
    path = tmp_path / "library.yaml"
    YAML().dump(
        {
            "format": "zcu.module-library",
            "format_version": "2.0",
            "components": {"coupler": {"pulses": {"cz_qubit1": _PULSE}}},
        },
        path,
    )
    return path


def test_adding_cz_to_a_2_0_library_round_trips_as_2_1(library_2_0_path: Path) -> None:
    path = library_2_0_path
    before = path.read_bytes()
    library = ModuleLibrary(path)
    assert library.snapshot().module_keys() == (_CHILD,)
    assert library.snapshot().document().format_version == "2.1"
    with library.edit():
        pass
    assert path.read_bytes() == before

    with library.edit() as edit:
        edit.set_module(_GATE, module_spec_from_raw(_GATE_RAW))
    assert YAML().load(path)["format_version"] == "2.1"
    reopened = ModuleLibrary(path).snapshot()
    assert reopened.module_keys() == (_GATE, _CHILD)
    gate = reopened.entry_value(_GATE, kind="module")
    first, second = gate["pulse_qubit1"], gate["pulse_qubit2"]
    assert isinstance(first, dict) and first["ch"] == 0
    assert isinstance(second, dict) and second["ch"] == 1
    assert (gate["qubit1"], gate["qubit2"]) == ("Q1", "Q2")
    assert gate["correction_qubit1_deg"] == -12.3
    assert gate["correction_qubit2_deg"] is None


@pytest.mark.parametrize("strict_reload", [False, True])
def test_2_0_library_upgrades_when_an_edit_writes_explicit_pulse_defaults(
    library_2_0_path: Path,
    strict_reload: bool,
) -> None:
    path = library_2_0_path
    library = ModuleLibrary(path)
    if strict_reload:
        library.refresh(strict=True)
    spec = library.snapshot().module_spec(_CHILD)
    with library.edit() as edit:
        edit.set_module(_CHILD, spec)
    written = YAML().load(path)
    assert written["components"]["coupler"]["pulses"]["cz_qubit1"]["mixer_freq"] is None
    assert written["format_version"] == "2.1"


def test_disjoint_edits_merge_while_the_2_0_library_upgrades(
    library_2_0_path: Path,
) -> None:
    first = ModuleLibrary(library_2_0_path)
    second = ModuleLibrary(library_2_0_path)
    with first.edit() as one:
        one.set_module(_GATE, module_spec_from_raw(_GATE_RAW))
        with second.edit() as two:
            two.set_module("coupler.pulses.another", module_spec_from_raw(_PULSE))
    assert YAML().load(library_2_0_path)["format_version"] == "2.1"
    assert first.snapshot().module_keys() == (_GATE, "coupler.pulses.another", _CHILD)


@pytest.mark.parametrize(
    ("root", "partition", "raw"),
    [
        ("coupler.pulses.cz", "pulses", _GATE_RAW),
        ("coupler.gates.cz", "gates", _PULSE),
    ],
)
def test_wrong_gate_partition_is_rejected_on_edit(
    tmp_path: Path, root: str, partition: str, raw: CfgInputMap
) -> None:
    library = ModuleLibrary(tmp_path / "library.yaml", allow_absent=True)
    spec = module_spec_from_raw(raw)
    with library.edit() as edit, pytest.raises(ValueError, match=root) as bad:
        edit.set_module(root, spec)
    assert partition in str(bad.value)


def test_library_edit_rejects_a_gate_with_a_pulse_key(
    library_2_0_path: Path,
) -> None:
    library = ModuleLibrary(library_2_0_path)
    before = library_2_0_path.read_bytes()
    gate = module_spec_from_raw(_GATE_RAW).model_copy(update={"pulse_qubit1": _CHILD})

    with pytest.raises(ValueError, match="pulse_qubit1"), library.edit() as edit:
        edit.set_module(_GATE, gate)

    assert library.snapshot().module_keys() == (_CHILD,)
    assert library_2_0_path.read_bytes() == before


def test_captured_specs_reject_a_gate_from_the_wrong_partition() -> None:
    snapshot = LibrarySnapshot.from_content(
        LibraryContent.model_validate(
            {
                "components": {
                    "coupler": {
                        "pulses": {"wrong": _GATE_RAW},
                        "gates": {"wrong": _PULSE},
                    }
                },
            }
        )
    )
    for root in ("coupler.pulses.wrong", "coupler.gates.wrong"):
        with pytest.raises(ValueError, match=root):
            snapshot.module_spec(root)


def test_invalid_gate_entries_do_not_hide_valid_specs(tmp_path: Path) -> None:
    path = tmp_path / "library.yaml"
    no_qubit2 = _GATE_RAW.copy()
    del no_qubit2["qubit2"]
    YAML().dump(
        {
            "format": "zcu.module-library",
            "format_version": "2.1",
            "components": {
                "coupler": {
                    "pulses": {"cz_qubit1": _PULSE, "misplaced": _GATE_RAW},
                    "gates": {
                        "cz": _GATE_RAW,
                        "wrong_family": _PULSE,
                        "missing_name": no_qubit2,
                        "child_key": {**_GATE_RAW, "pulse_qubit2": _CHILD},
                        "bad_correction": {
                            **_GATE_RAW,
                            "correction_qubit1_deg": float("inf"),
                        },
                    },
                }
            },
        },
        path,
    )
    snapshot = ModuleLibrary(path).snapshot()
    assert snapshot.module_keys() == (_GATE, _CHILD)
    invalid = snapshot.invalid_entries()
    assert "pulses" in invalid["coupler.pulses.misplaced"]
    assert "gates" in invalid["coupler.gates.wrong_family"]
    assert "qubit2" in invalid["coupler.gates.missing_name"]
    assert "pulse_qubit2" in invalid["coupler.gates.child_key"]
    assert "correction_qubit1_deg" in invalid["coupler.gates.bad_correction"]
