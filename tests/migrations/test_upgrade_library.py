"""CLI contracts for upgrading one entry's library files to component.name keys."""

from pathlib import Path

import pytest
from zcu_tools.cfg_model import (
    BathResetSpec,
    CZGateSpec,
    MuxHeraldResetSpec,
    PulseResetSpec,
    PulseSpec,
)
from zcu_tools.resources.context.library import LibrarySnapshot, ModuleLibrary
from zcu_tools.utils.atomic import atomic_replace

from migrations.upgrade_library import main

_PULSE = "type: pulse, ch: 0, nqz: 1, freq: 100.0, gain: 0.25"
_LIBRARY = f"""format: zcu.module-library
format_version: '2.1'
components:
  Q1:
    pulses:
      pi:  # calibrated
        {{{_PULSE}, waveform: Q1.waveforms.flat, metadata: {{note: Q1.pulses.pi}}}}
      ramp: {{{_PULSE}, waveform: Q1.waveforms.top}}
    reset:
      prepare: {{type: reset/pulse, pulse_cfg: Q1.pulses.pi}}
      bath:
        type: reset/bath
        cavity_tone_cfg: Q1.pulses.pi
        qubit_tone_cfg: {{{_PULSE}, waveform: Q1.waveforms.flat}}
        pi2_cfg: Q1.pulses.ramp
    waveforms:
      flat: {{style: const, length: 0.1}}
      gauss: {{style: gauss, length: 0.1, sigma: 0.02}}
      top: {{style: flat_top, length: 0.5, raise_waveform: Q1.waveforms.gauss}}
      shaped: {{style: arb, data: Q1.pulses.pi}}
  MG:
    readout:
      full:
        type: readout/mux
        gen_ch: 1
        nqz: 1
        mixer_freq: 7000.0
        length: 1.0
        ro_length: 0.9
        trig_offset: 0.5
        tones: [{{freq: 7010.0, gain: 0.1, ro_ch: 0, label: Q1.pulses.pi}}]
    reset:
      herald:
        type: reset/mux_herald
        readout: MG.readout.full
        keep: {{'0': g}}
        prepare: Q1.reset.prepare
  C:
    gates:
      cz:
        type: gate/cz
        qubit1: Q1
        qubit2: Q2
        pulse_qubit1: {{{_PULSE}, waveform: Q1.waveforms.flat}}
        pulse_qubit2: {{{_PULSE}, waveform: Q1.waveforms.flat}}
"""
_PARAMETERS = """format: zcu.parameter-container
format_version: '2.0'
components:
  Q1:
    freq: 100.0
    module: {x180: Q1.pulses.pi, x90: $qubit.pulses.ramp, data: Q1.pulses.pi, unset: null}
    ext: {note: Q1.pulses.pi}
"""


@pytest.fixture
def entry(tmp_path: Path) -> Path:
    """A grouped entry with the same documents at global scope and at one point."""
    path = tmp_path / "project" / "result" / "device"
    for directory in (path, path / "points" / "base"):
        directory.mkdir(parents=True)
        (directory / "library.yaml").write_text(_LIBRARY, encoding="utf-8")
        (directory / "parameters.yaml").write_text(_PARAMETERS, encoding="utf-8")
    return path


def contents(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def snapshot(directory: Path) -> LibrarySnapshot:
    library = ModuleLibrary(directory / "library.yaml").snapshot()
    assert library.invalid_entries() == {}
    return library


def test_preview_lists_names_and_references_without_writing(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = contents(tmp_path)

    assert main([str(entry)]) == 0

    report = capsys.readouterr().out
    for directory in (entry, entry / "points" / "base"):
        assert str(directory / "library.yaml") in report
        assert str(directory / "parameters.yaml") in report
    assert "Q1.pulses.pi -> Q1.pi" in report
    assert "Q1.reset.prepare.pulse_cfg: Q1.pulses.pi -> Q1.pi" in report
    assert "Q1.module.x180: Q1.pulses.pi -> Q1.pi" in report
    assert contents(tmp_path) == before


def test_apply_backs_up_and_upgrades_names_references_and_slots(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = contents(entry)

    assert main([str(entry), "--apply"]) == 0

    backups = contents(tmp_path / "project-backup")
    assert sorted(backups.values()) == sorted(before.values())
    report = capsys.readouterr().out
    assert all(str(path) in report for path in backups)
    for directory in (entry, entry / "points" / "base"):
        library = snapshot(directory)
        assert library.waveform_keys() == ("Q1.flat", "Q1.gauss", "Q1.shaped", "Q1.top")
        pulse = library.module_spec("Q1.pi")
        assert isinstance(pulse, PulseSpec)
        # Notes and asset names only look like keys.
        assert pulse.waveform == "Q1.flat"
        assert pulse.metadata == {"note": "Q1.pulses.pi"}
        assert library.waveform_spec("Q1.shaped").model_dump()["data"] == "Q1.pulses.pi"
        assert library.waveform_spec("Q1.top").model_dump()["raise_waveform"] == (
            "Q1.gauss"
        )
        prepare = library.module_spec("Q1.prepare")
        assert isinstance(prepare, PulseResetSpec) and prepare.pulse_cfg == "Q1.pi"
        bath = library.module_spec("Q1.bath")
        assert isinstance(bath, BathResetSpec)
        assert (bath.cavity_tone_cfg, bath.pi2_cfg) == ("Q1.pi", "Q1.ramp")
        assert isinstance(bath.qubit_tone_cfg, PulseSpec)
        assert bath.qubit_tone_cfg.waveform == "Q1.flat"
        herald = library.module_spec("MG.herald")
        assert isinstance(herald, MuxHeraldResetSpec)
        assert (herald.readout, herald.prepare) == ("MG.full", "Q1.prepare")
        gate = library.module_spec("C.cz")
        assert isinstance(gate, CZGateSpec)
        assert gate.pulse_qubit2.waveform == "Q1.flat"
        assert "# calibrated" in (directory / "library.yaml").read_text("utf-8")
        parameters = (directory / "parameters.yaml").read_text("utf-8")
        assert "x180: Q1.pi," in parameters
        assert "data: Q1.pi," in parameters
        assert "x90: $qubit.ramp" in parameters
        assert "note: Q1.pulses.pi" in parameters

    upgraded = contents(tmp_path)
    capsys.readouterr()
    assert main([str(entry), "--apply"]) == 0
    assert f"{entry}: already 3.0" in capsys.readouterr().out
    assert contents(tmp_path) == upgraded


def test_a_shared_name_blocks_the_whole_entry_until_renamed(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    point = entry / "points" / "base"
    text = _LIBRARY.replace("Q1.waveforms.flat", "Q1.waveforms.pi").replace(
        "flat: {style: const", "pi: {style: const"
    )
    (point / "library.yaml").write_text(text, encoding="utf-8")
    before = contents(tmp_path)

    assert main([str(entry), "--apply"]) == 1

    report = capsys.readouterr().out
    assert f"{point}: Q1.pi: used by Q1.pulses.pi and Q1.waveforms.pi" in report
    assert contents(tmp_path) == before

    rename = ["--rename", "Q1.waveforms.pi=Q1.pi_flat"]
    assert main([str(entry), "--apply", *rename]) == 0
    library = snapshot(point)
    pulse = library.module_spec("Q1.pi")
    assert isinstance(pulse, PulseSpec) and pulse.waveform == "Q1.pi_flat"
    assert library.waveform_spec("Q1.pi_flat").model_dump()["length"] == 0.1
    assert "Q1.flat" in snapshot(entry).waveform_keys()


@pytest.mark.parametrize("failed_at", [1, 2, 3])
def test_the_same_command_finishes_an_interrupted_upgrade(
    entry: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_at: int
) -> None:
    arguments = [
        str(entry),
        "--apply",
        *("--rename", "Q1.waveforms.flat=Q1.flat_wave"),
        *("--rename", "Q1.pulses.pi=Q1.pi_amp"),
        *("--backup-root", str(tmp_path / "device-backup")),
    ]
    written = 0

    def interrupted(source: Path, target: Path) -> None:
        nonlocal written
        written += 1
        if written == failed_at + 1:
            raise OSError("disk full")
        atomic_replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr("migrations._yaml_replacement.atomic_replace", interrupted)
        assert main(arguments) == 2

    assert main(arguments) == 0

    for directory in (entry, entry / "points" / "base"):
        pulse = snapshot(directory).module_spec("Q1.pi_amp")
        assert isinstance(pulse, PulseSpec) and pulse.waveform == "Q1.flat_wave"
        parameters = (directory / "parameters.yaml").read_text("utf-8")
        assert "x180: Q1.pi_amp," in parameters


def test_an_empty_backup_directory_of_any_name_holds_the_whole_upgrade(
    entry: Path, tmp_path: Path
) -> None:
    before = contents(entry)
    archive = tmp_path / "archive"
    archive.mkdir()

    assert main([str(entry), "--apply", "--backup-root", str(archive)]) == 0

    assert sorted(contents(archive).values()) == sorted(before.values())
    assert "Q1.pi" in snapshot(entry / "points" / "base").module_keys()


def test_a_stale_reference_cannot_start_naming_another_entry(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = entry / "library.yaml"
    library.write_text(
        _LIBRARY.replace("waveform: Q1.waveforms.top", "waveform: Q1.waveforms.pi"),
        encoding="utf-8",
    )
    before = contents(tmp_path)

    assert main([str(entry), "--apply"]) == 1

    assert "used by Q1.pulses.pi and Q1.waveforms.pi" in capsys.readouterr().out
    assert contents(tmp_path) == before


def test_an_alias_slot_cannot_start_naming_another_entry(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parameters = entry / "parameters.yaml"
    parameters.write_text(
        _PARAMETERS.replace("$qubit.pulses.ramp", "$qubit.readout.ramp"),
        encoding="utf-8",
    )
    before = contents(tmp_path)

    assert main([str(entry), "--apply"]) == 1

    report = capsys.readouterr().out
    assert "$qubit.readout.ramp: could start naming Q1.pulses.ramp" in report
    assert contents(tmp_path) == before


def test_old_descriptions_must_move_first(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = entry / "library.yaml"
    library.write_text(
        _LIBRARY.replace("{type: reset/pulse,", "{type: reset/pulse, desc: old,"),
        encoding="utf-8",
    )
    before = contents(tmp_path)

    assert main([str(entry), "--apply"]) == 1

    assert "Q1.reset.prepare: move desc first" in capsys.readouterr().out
    assert contents(tmp_path) == before


def test_version_2_0_provenance_is_dropped(entry: Path) -> None:
    library = entry / "library.yaml"
    library.write_text(
        _LIBRARY.replace("'2.1'", "'2.0'") + "provenance: {Q1.pulses.pi: {}}\n",
        encoding="utf-8",
    )

    assert main([str(entry), "--apply"]) == 0

    assert "Q1.pi" in snapshot(entry).module_keys()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--rename", "Q1.waveforms.absent=Q1.x"], "names no entry"),
        (["--rename", "Q1.waveforms.flat=Q2.flat"], "keep the component"),
        (["--rename", "Q1.pulses.ramp=Q1.slope"], "instead of the alias"),
    ],
)
def test_rejected_renames_write_nothing(
    entry: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    message: str,
) -> None:
    before = contents(tmp_path)
    assert main([str(entry), "--apply", *arguments]) == 2
    assert message in capsys.readouterr().err
    assert contents(tmp_path) == before


def test_a_directory_without_parameters_is_not_an_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(tmp_path)]) == 2
    assert "not an entry directory" in capsys.readouterr().err
