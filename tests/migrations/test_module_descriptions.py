"""CLI contracts for the offline module description move."""

from pathlib import Path

import pytest
from ruamel.yaml import YAML
from zcu_tools.resources.context.library import ModuleLibrary

from migrations.migrate_module_desc import main

_HEADER = "format: zcu.module-library\nformat_version: '2.0'\n"
_PULSE = "type: pulse, waveform: {style: const, length: 0.05}, ch: 0, nqz: 1, freq: 100, gain: 0.25"


@pytest.fixture
def old_library(tmp_path: Path) -> Path:
    """An otherwise-valid library with descriptions on a root and inline module."""
    path = tmp_path / "live" / "library.yaml"
    path.parent.mkdir()
    path.write_text(
        _HEADER
        + f"""components:
  Q1:
    pulses:
      pi: {{{_PULSE}, desc: drive pulse, metadata: {{fidelity: 0.99}}}}
    reset:
      prepare:
        type: reset/pulse
        pulse_cfg: {{{_PULSE}, desc: reset pulse}}
""",
        encoding="utf-8",
    )
    return path


def test_default_preview_lists_each_file_and_entry_without_writes(
    old_library: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    current = tmp_path / "current.yaml"
    current.write_text(_HEADER, encoding="utf-8")
    original = old_library.read_bytes()

    assert main([str(old_library), str(current)]) == 0

    report = capsys.readouterr().out
    assert str(old_library) in report
    assert "Q1.pulses.pi: desc: 'drive pulse' -> metadata.desc: 'drive pulse'" in report
    assert "Q1.reset.prepare.pulse_cfg: desc: 'reset pulse'" in report
    assert f"{current}: skipped" in report
    assert old_library.read_bytes() == original
    assert current.read_text(encoding="utf-8") == _HEADER
    assert list(old_library.parent.iterdir()) == [old_library]


def test_apply_backs_up_original_and_publishes_readable_library(
    old_library: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = old_library.read_bytes()
    backup_root = tmp_path / "backup"
    args = ["--apply", "--backup-root", str(backup_root), str(old_library)]

    assert main(args) == 0

    (backup,) = backup_root.glob("library.yaml.*.bak")
    assert backup.read_bytes() == original
    assert str(backup) in capsys.readouterr().out
    snapshot = ModuleLibrary(old_library).snapshot()
    assert not snapshot.invalid_entries()
    assert snapshot.module_spec("Q1.pulses.pi").metadata == {
        "desc": "drive pulse",
        "fidelity": 0.99,
    }
    assert snapshot.get_module("Q1.reset.prepare").type == "reset/pulse"
    assert snapshot.value("Q1.reset.prepare.pulse_cfg.metadata") == {
        "desc": "reset pulse"
    }
    assert snapshot.value("Q1.pulses.pi.freq") == 100.0

    converted = old_library.read_bytes()
    assert main(args) == 0
    assert f"{old_library}: skipped" in capsys.readouterr().out
    assert old_library.read_bytes() == converted
    assert list(backup_root.iterdir()) == [backup]


def test_apply_moves_cz_gate_and_inline_pulse_descriptions(tmp_path: Path) -> None:
    path = tmp_path / "live" / "library.yaml"
    path.parent.mkdir()
    path.write_text(
        f"""format: zcu.module-library
format_version: '2.1'
components:
  C12:
    gates:
      cz:
        type: gate/cz
        qubit1: Q1
        qubit2: Q2
        desc: calibrated CZ
        pulse_qubit1: {{{_PULSE}, desc: first drive}}
        pulse_qubit2: {{{_PULSE}}}
""",
        encoding="utf-8",
    )

    assert main(["--apply", "--backup-root", str(tmp_path / "backup"), str(path)]) == 0

    snapshot = ModuleLibrary(path).snapshot()
    assert snapshot.value("C12.gates.cz.metadata") == {"desc": "calibrated CZ"}
    assert snapshot.value("C12.gates.cz.pulse_qubit1.metadata") == {
        "desc": "first drive"
    }


def test_conflicting_entry_stays_unchanged_while_a_sibling_is_applied(
    old_library: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (
        old_library.read_text(encoding="utf-8")
        .replace(
            "        pulse_cfg:",
            "        desc: parent note\n        pulse_cfg:",
        )
        .replace("desc: reset pulse}", "desc: reset pulse, metadata: {desc: null}}")
    )
    old_library.write_text(text, encoding="utf-8")
    yaml = YAML(typ="safe")
    original = yaml.load(text)
    args = ["--backup-root", str(tmp_path / "backup"), str(old_library)]

    assert main(args) == 1
    assert "Q1.reset.prepare.pulse_cfg: conflict: metadata.desc already exists" in (
        capsys.readouterr().out
    )
    assert old_library.read_text(encoding="utf-8") == text

    assert main(["--apply", *args]) == 1

    converted = yaml.load(old_library)
    expected = original
    pi = expected["components"]["Q1"]["pulses"]["pi"]
    pi["metadata"]["desc"] = pi.pop("desc")
    assert converted == expected
    snapshot = ModuleLibrary(old_library).snapshot()
    assert snapshot.module_keys() == ("Q1.pulses.pi",)
    assert snapshot.invalid_entries().keys() == {"Q1.reset.prepare"}
