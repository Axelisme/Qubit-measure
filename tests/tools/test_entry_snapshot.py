"""Entry snapshots describe offline Forms through the capture and CLI interfaces."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from typing import Never

import pytest
from zcu_tools.cfg_model import (
    ConfigBase,
    ConstWaveformCfg,
    Hidden,
    PulseSpec,
    Slot,
    Template,
    TemplateDef,
)
from zcu_tools.experiment import AxesSpec, ZSpec
from zcu_tools.gui.app.measure import Registry
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.program.v2.modules import PulseCfg
from zcu_tools.resources.entry import ResultEntry

from tools._entry_fixture import WALL_TIME_DATA_DIR
from tools.entry_snapshot import capture_snapshot, main, select_snapshot_adapters
from tools.git_provenance import SnapshotRevision

_ADAPTER = "synthetic/tone"
_FREQ = "pulse.module.freq"
_REVISION = SnapshotRevision(commit="fixture-commit", dirty=False)


@dataclass(frozen=True)
class _ToneResult:
    data: int


class _ToneCfg(ConfigBase):
    pulse: PulseCfg
    reps: int = 4


def _registry(
    make_form: Callable[[FormContext], Form[_ToneCfg]],
    *names: str,
) -> Registry:
    registry = Registry(
        templates={
            "tone": TemplateDef(
                PulseSpec,
                "Synthetic tone",
                {
                    "ch": 0,
                    "nqz": 1,
                    "gain": 0.25,
                    "freq": 123.0,
                    "waveform.style": "const",
                    "waveform.length": 1.0,
                },
            )
        }
    )

    def must_not_run(*_args: object, **_kwargs: object) -> Never:
        pytest.fail("capturing a Form must not execute Run")

    adapter = Adapter(
        spec=AxesSpec(
            axes=(),
            z=ZSpec("data", "data", ""),
            result_type=_ToneResult,
            cfg_type=_ToneCfg,
            tag=_ADAPTER,
        ),
        make_form=make_form,
        run=must_not_run,
        guide=None,
    )
    for name in names or (_ADAPTER,):
        registry.register(name, adapter)
    return registry


def _tone(
    *, hidden: bool = True, freq: float | str = 123.0, hide_reps: bool = False
) -> Form[_ToneCfg]:
    return Form(
        _ToneCfg,
        {
            "pulse": Template("tone", set={"freq": Hidden(freq) if hidden else freq}),
            "reps": Hidden(4) if hide_reps else 4,
        },
    )


@pytest.fixture
def snapshot_data(tmp_path: Path) -> Path:
    directory = tmp_path / "inputs"
    project = directory / "fixture"
    entry = ResultEntry.create(
        "example", result_root=project / "result", database_root=project / "Database"
    )
    entry.new_point("working")
    with entry.library("working").edit() as library:
        library.set_waveform("Q.waveforms.tone", ConstWaveformCfg(length=1.0))
        library.set_module(
            "Q.pulses.tone",
            PulseSpec(
                ch=0,
                nqz=1,
                gain=0.25,
                freq=234.0,
                waveform="Q.waveforms.tone",
            ),
        )
    for name in ("ftf-settings.yaml", "board-profile.yaml"):
        copyfile(WALL_TIME_DATA_DIR / name, directory / name)
    (directory / "case-inputs.json").write_text(
        json.dumps({"entry": "example", "point": "working"}), encoding="utf-8"
    )
    return directory


def _capture(
    output: Path,
    data: Path,
    factory: Callable[[], Registry],
    *,
    selectors: Sequence[str] = (),
    revision: SnapshotRevision = _REVISION,
) -> None:
    selection = select_snapshot_adapters(factory(), selectors)
    capture_snapshot(output, selection, revision=revision, data_dir=data)


@pytest.mark.usefixtures("qapp")
def test_capture_records_hidden_nested_field_preview_and_cfg(
    tmp_path: Path, snapshot_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "snapshot"
    selection = select_snapshot_adapters(_registry(lambda _: _tone()), [])
    monkeypatch.setenv("PATH", str(tmp_path))
    capture_snapshot(
        output,
        selection,
        revision=SnapshotRevision(commit="snapshot-source", dirty=True),
        data_dir=snapshot_data,
    )

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["commit"] == "snapshot-source"
    assert summary["dirty"] is True
    record = json.loads(
        (output / summary["adapters"][_ADAPTER]).read_text(encoding="utf-8")
    )
    assert record["fields"][_FREQ]["hidden"] is True
    assert record["preview"]["values"][_FREQ] == 123.0
    assert record["result"]["cfg"]["pulse"]["freq"] == 123.0


@pytest.mark.usefixtures("qapp")
def test_capture_isolates_an_adapter_that_fails_to_open(
    tmp_path: Path, snapshot_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(_: FormContext) -> Never:
        raise LookupError("synthetic component unavailable")

    def factory() -> Registry:
        registry = _registry(broken, "synthetic/broken")
        valid = _registry(lambda _: _tone())
        registry.register(_ADAPTER, valid.create(_ADAPTER))
        return registry

    output = tmp_path / "snapshot"
    _capture(output, snapshot_data, factory)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["adapters"]) == {"synthetic/broken", _ADAPTER}
    failed = json.loads(
        (output / summary["adapters"]["synthetic/broken"]).read_text(encoding="utf-8")
    )
    assert failed["open_error"] == {
        "type": "LookupError",
        "message": "synthetic component unavailable",
    }
    assert (output / summary["adapters"][_ADAPTER]).is_file()

    fixed = tmp_path / "fixed"
    _capture(
        fixed,
        snapshot_data,
        lambda: _registry(lambda _: _tone(), _ADAPTER, "synthetic/broken"),
    )
    assert main(["compare", str(output), str(fixed)]) == 1
    assert (
        'synthetic/broken <root> open error: LookupError: "synthetic component unavailable" -> opened'
        in capsys.readouterr().out
    )


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("stage", ["describe", "preview", "result", "inline"])
def test_capture_isolates_an_adapter_that_raises_after_open(
    tmp_path: Path,
    snapshot_data: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stage: str,
) -> None:
    operation = "describe" if stage == "inline" else stage
    observe = getattr(TabFormResource, operation)
    message = "synthetic Form observation failed"

    def fail_selected(form: TabFormResource, *args: object) -> object:
        if form.input.data["reps"] == 17 and (
            stage != "inline" or args == (("pulse",),)
        ):
            raise LookupError(message)
        return observe(form, *args)

    def factory() -> Registry:
        registry = _registry(
            lambda _: Form(_ToneCfg, {"pulse": Slot("Q.pulses.tone"), "reps": 17}),
            "synthetic/broken",
        )
        registry.register(_ADAPTER, _registry(lambda _: _tone()).create(_ADAPTER))
        return registry

    output = tmp_path / "snapshot"
    with monkeypatch.context() as patch:
        patch.setattr(TabFormResource, operation, fail_selected)
        _capture(output, snapshot_data, factory)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["adapters"]) == {"synthetic/broken", _ADAPTER}
    failed = json.loads(
        (output / summary["adapters"]["synthetic/broken"]).read_text(encoding="utf-8")
    )
    error = {"type": "LookupError", "message": message}
    if stage == "inline":
        assert failed["inline"]["pulse"]["inline_error"] == error
        assert failed["result"]["cfg"]["pulse"]["freq"] == 234.0
        expected = f'synthetic/broken [inline] pulse inline error: LookupError: "{message}" -> expanded'
    else:
        assert failed["form_error"] == {"stage": stage, **error}
        expected = f'synthetic/broken <root> form error: {stage}: LookupError: "{message}" -> opened'
    assert (output / summary["adapters"][_ADAPTER]).is_file()

    fixed = tmp_path / "fixed"
    _capture(fixed, snapshot_data, factory)
    assert main(["compare", str(output), str(fixed)]) == 1
    assert expected in capsys.readouterr().out.splitlines()


@pytest.mark.usefixtures("qapp")
def test_compare_ignores_revision_and_reports_only_the_changed_hidden_attribute(
    tmp_path: Path,
    snapshot_data: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    before, same, after = (tmp_path / name for name in ("before", "same", "after"))
    _capture(before, snapshot_data, lambda: _registry(lambda _: _tone()))
    _capture(
        same,
        snapshot_data,
        lambda: _registry(lambda _: _tone()),
        revision=SnapshotRevision(commit="another-commit", dirty=True),
    )
    _capture(after, snapshot_data, lambda: _registry(lambda _: _tone(hidden=False)))

    assert main(["compare", str(before), str(same)]) == 0
    assert capsys.readouterr().out == ""
    assert main(["compare", str(before), str(after)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"{_ADAPTER} {_FREQ} hidden: true -> false",
    ]


@pytest.mark.usefixtures("qapp")
def test_compare_reports_hidden_change_inside_a_library_reference(
    tmp_path: Path, snapshot_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _capture(
        before,
        snapshot_data,
        lambda: _registry(
            lambda _: Form(
                _ToneCfg, {"pulse": Slot("Q.pulses.tone", set={"freq": Hidden(123.0)})}
            )
        ),
    )
    _capture(
        after,
        snapshot_data,
        lambda: _registry(lambda _: Form(_ToneCfg, {"pulse": Slot("Q.pulses.tone")})),
    )
    for directory in (before, after):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        record = json.loads(
            (directory / summary["adapters"][_ADAPTER]).read_text(encoding="utf-8")
        )
        assert record["fields"]["pulse"]["branch"] == {
            "kind": "ref",
            "name": "Q.pulses.tone",
        }
        assert record["result"]["cfg"]["pulse"]["freq"] == 234.0

    assert main(["compare", str(before), str(after)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"{_ADAPTER} [inline] {_FREQ} hidden: true -> false",
    ]


@pytest.mark.usefixtures("qapp")
def test_compare_reports_changed_waveform_inside_a_referenced_module(
    tmp_path: Path, snapshot_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def registry(hidden: bool) -> Registry:
        seeds = {"waveform.length": Hidden(1.0)} if hidden else {}
        return _registry(
            lambda _: Form(_ToneCfg, {"pulse": Slot("Q.pulses.tone", set=seeds)})
        )

    before, after = tmp_path / "before", tmp_path / "after"
    _capture(before, snapshot_data, lambda: registry(True))
    _capture(after, snapshot_data, lambda: registry(False))

    assert main(["compare", str(before), str(after)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"{_ADAPTER} [inline] pulse.module.waveform.module.length hidden: true -> false",
    ]


@pytest.mark.usefixtures("qapp")
def test_compare_reports_adapter_preview_and_cfg_changes_by_path(
    tmp_path: Path, snapshot_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _capture(
        before,
        snapshot_data,
        lambda: _registry(lambda _: _tone(), _ADAPTER, "extra/old"),
    )
    _capture(
        after,
        snapshot_data,
        lambda: _registry(
            lambda _: _tone(freq=234.0), _ADAPTER, "extra/old", "new/tone"
        ),
        selectors=["synthetic", "new/tone"],
    )

    assert main(["compare", str(before), str(after)]) == 1
    report = capsys.readouterr().out
    assert "extra/old: adapter removed" in report
    assert "new/tone: adapter added" in report
    assert f"{_ADAPTER} {_FREQ} preview: 123.0 -> 234.0" in report
    assert f"{_ADAPTER} pulse.freq cfg: 123.0 -> 234.0" in report


@pytest.mark.usefixtures("qapp")
def test_compare_reports_field_removal_and_form_errors(
    tmp_path: Path, snapshot_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _capture(before, snapshot_data, lambda: _registry(lambda _: _tone()))
    _capture(
        after,
        snapshot_data,
        lambda: _registry(lambda _: _tone(freq="bad input", hide_reps=True)),
    )

    assert main(["compare", str(before), str(after)]) == 1
    report = capsys.readouterr().out
    assert f"{_ADAPTER} reps: field removed" in report
    assert f"{_ADAPTER} {_FREQ} preview error: <missing> -> " in report
    assert f"{_ADAPTER} {_FREQ} result error: <missing> -> " in report


@pytest.mark.parametrize(
    ("selectors", "message"),
    [
        (["missing"], "unknown adapter key or family: 'missing'"),
        (["synthetic", "synthetic"], "duplicate selector: 'synthetic'"),
    ],
)
def test_cli_reports_invalid_selectors_before_git_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    selectors: list[str],
    message: str,
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert (
        main(
            ["capture", "--output", str(tmp_path / "snapshot"), "--select", *selectors],
            registry_factory=lambda: _registry(lambda _: _tone()),
        )
        == 2
    )
    assert message in capsys.readouterr().err


def test_cli_capture_git_failure_does_not_create_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    output = tmp_path / "snapshot"
    assert (
        main(
            ["capture", "--output", str(output)],
            registry_factory=lambda: _registry(lambda _: _tone()),
        )
        == 1
    )
    assert not output.exists()


@pytest.mark.requires_subprocess
@pytest.mark.usefixtures("qapp")
def test_cli_capture_records_git_revision_without_overwriting_output(
    tmp_path: Path,
    snapshot_data: Path,
    snapshot_checkout: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, commit = snapshot_checkout
    (checkout / "untracked").touch()
    monkeypatch.chdir(tmp_path)
    # Route Git to the fixture without changing the CLI's checkout selection.
    monkeypatch.setenv("GIT_DIR", str(checkout / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(checkout))
    output = tmp_path / "snapshot"
    argv = ["capture", "--output", str(output)]

    def registry_factory() -> Registry:
        return _registry(lambda _: _tone())

    assert main(argv, registry_factory=registry_factory, data_dir=snapshot_data) == 0
    summary_path = output / "summary.json"
    written = summary_path.read_bytes()
    summary = json.loads(written)
    assert summary["commit"] == commit
    assert summary["dirty"] is True
    adapter_path = output / summary["adapters"][_ADAPTER]
    adapter_bytes = adapter_path.read_bytes()

    (checkout / "untracked").unlink()
    assert main(argv, registry_factory=registry_factory, data_dir=snapshot_data) == 1
    assert summary_path.read_bytes() == written
    assert adapter_path.read_bytes() == adapter_bytes


@pytest.mark.usefixtures("qapp")
def test_capture_prefers_an_exact_adapter_key_to_its_family(
    tmp_path: Path, snapshot_data: Path
) -> None:
    output = tmp_path / "snapshot"
    _capture(
        output,
        snapshot_data,
        lambda: _registry(lambda _: _tone(), "synthetic", _ADAPTER),
        selectors=["synthetic"],
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["adapters"]) == {"synthetic"}


@pytest.mark.usefixtures("qapp")
def test_compare_reports_field_position_with_all_fields_still_present(
    tmp_path: Path, snapshot_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def registry(*order: str) -> Registry:
        return _registry(
            lambda _: Form(
                _ToneCfg, {"pulse": Slot("Q.pulses.tone")}, field_order=order
            )
        )

    before, after = tmp_path / "before", tmp_path / "after"
    _capture(before, snapshot_data, registry)
    _capture(after, snapshot_data, lambda: registry("reps"))

    assert main(["compare", str(before), str(after)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"{_ADAPTER} pulse field position: 0 -> 1",
        f"{_ADAPTER} reps field position: 1 -> 0",
    ]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("filename", "invalid record filename"),
        ("field_order", "field_order must contain every field path once"),
    ],
)
def test_compare_rejects_records_with_invalid_names_or_field_order(
    tmp_path: Path,
    snapshot_data: Path,
    capsys: pytest.CaptureFixture[str],
    problem: str,
    message: str,
) -> None:
    output = tmp_path / "snapshot"
    _capture(output, snapshot_data, lambda: _registry(lambda _: _tone()))
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    record_path = output / summary["adapters"][_ADAPTER]
    if problem == "filename":
        record_path.rename(output / "tone.json")
        summary["adapters"][_ADAPTER] = "tone.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    else:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["field_order"].remove(_FREQ)
        record_path.write_text(json.dumps(record), encoding="utf-8")

    assert main(["compare", str(output), str(output)]) == 2
    assert message in capsys.readouterr().err


def test_compare_rejects_bad_usage_or_unreadable_and_malformed_snapshots(
    tmp_path: Path,
) -> None:
    assert main(["compare"]) == 2
    assert main(["compare", str(tmp_path), str(tmp_path)]) == 2
    (tmp_path / "summary.json").write_text(
        '{"commit":"unknown","dirty":"no","adapters":{}}', encoding="utf-8"
    )
    assert main(["compare", str(tmp_path), str(tmp_path)]) == 2
