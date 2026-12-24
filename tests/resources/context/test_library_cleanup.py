"""Read-only disk admission through the public point-local library handle."""

import json
from pathlib import Path

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg
from zcu_tools.resources.context.library import ModuleLibrary

HEADER = "format: zcu.module-library\nformat_version: '3.0'\n"
GOOD = {"style": "const", "length": 0.1}


@pytest.mark.parametrize(
    "bad",
    [None, 12, {}, {"type": "unknown"}, {"style": "const", "length": 0.1, "mask": 3}],
)
def test_bad_specs_are_skipped_without_changing_disk(
    tmp_path: Path, bad: object
) -> None:
    path = tmp_path / "library.yaml"
    path.write_text(
        HEADER
        + "# original µ comment\ncomponents: "
        + json.dumps({"Q1": {"pi_half": GOOD, "bad": bad}})
        + "\n"
    )
    original = path.read_bytes()
    library = ModuleLibrary(path)
    assert library.snapshot().waveform_keys() == ("Q1.pi_half",)
    assert library.snapshot().module_keys() == ()
    assert path.read_bytes() == original
    assert list(path.parent.glob("*.bak*")) == []
    assert library.snapshot().invalid_entries()["Q1.bad"]
    assert not library.refresh()
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "content",
    [
        "components: []",
        "components: {Q1: null}",
        "components: {Q1: 3}",
        "components: {'Q.1': {}}",
        "components: {Q1: {'a.b': {}}}",
    ],
)
def test_container_errors_do_not_change_disk(tmp_path: Path, content: str) -> None:
    path = tmp_path / "library.yaml"
    path.write_text(HEADER + content + "\n")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="components|[Ii]nvalid|library"):
        ModuleLibrary(path)
    assert path.read_bytes() == original


def test_shared_yaml_component_reports_each_invalid_entry(tmp_path: Path) -> None:
    path = tmp_path / "library.yaml"
    path.write_text(
        HEADER + "components:\n"
        "  Q1: &shared {bad: null, good: {style: const, length: 0.1}}\n"
        "  Q2: *shared\n"
    )
    original = path.read_bytes()
    snapshot = ModuleLibrary(path).snapshot()
    assert snapshot.waveform_keys() == ("Q1.good", "Q2.good")
    assert set(snapshot.invalid_entries()) == {"Q1.bad", "Q2.bad"}
    assert path.read_bytes() == original


def test_nonempty_edit_preserves_future_container_fields(tmp_path: Path) -> None:
    path = tmp_path / "library.yaml"
    path.write_text(
        "format: zcu.module-library\nformat_version: '3.9'\nfuture: {x: 1}\n"
        "components: {Q1: {pi: {style: const, length: 0.1}}}\n"
    )
    library = ModuleLibrary(path)
    with library.edit() as draft:
        draft.set_waveform("Q1.pi", ConstWaveformCfg(length=0.2))
    from ruamel.yaml import YAML

    stored = YAML(typ="safe").load(path.read_text())
    assert stored["format_version"] == "3.9"
    assert stored["future"] == {"x": 1}
    assert stored["components"]["Q1"]["pi"]["length"] == 0.2
