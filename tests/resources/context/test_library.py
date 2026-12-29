"""Specs, materialization and single-file publication contracts."""

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from pydantic import TypeAdapter
from ruamel.yaml import YAMLError
from zcu_tools.cfg_model import (
    ConstWaveformCfg,
    PulseCfg,
    PulseReadoutCfg,
    PulseResetSpec,
    PulseSpec,
    waveform_spec_from_raw,
)
from zcu_tools.core.waveform_format import WaveformSamples
from zcu_tools.format_version import VersionError
from zcu_tools.program.v2.modules import ModuleCfgFactory, PulseResetCfg
from zcu_tools.resources.context.library import (
    LibraryContent,
    LibrarySnapshot,
    ModuleLibrary,
    ModuleLibraryDocument,
    split_library_key,
)
from zcu_tools.resources.document_store import (
    ConflictError,
    DocumentChange,
    DocumentValue,
)
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.program.v2.support.waveform_assets import InMemoryWaveformAsset


def pulse(*, gain: float = 0.25, waveform: str = "Q1.base") -> PulseSpec:
    return PulseSpec(ch=0, nqz=1, freq=100.0, gain=gain, waveform=waveform)


def document() -> ModuleLibraryDocument:
    return ModuleLibraryDocument(
        format="zcu.module-library",
        format_version="3.0",
        components={
            "Q1": {
                "pi": pulse(),
                "pi2": pulse(gain=0.125),
                "base": ConstWaveformCfg(length=0.05),
            }
        },
    )


def test_snapshot_public_context_retains_capture_bound_asset_path(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    repository = ArbWaveformDatabase(first)
    repository.save("shape", idata=np.array([0.0, 0.5]), time=np.array([0.0, 1.0]))
    captured = LibrarySnapshot(document(), assets=repository.bound_info())
    other = ArbWaveformDatabase(tmp_path / "second")
    other.save("shape", idata=[0.9, 0.9], time=[0.0, 9.0])
    context = captured.validation_context()
    assert context.assets is not None
    assert context.assets.path_for("shape") == (first / "shape.npz").resolve()


def assets() -> InMemoryWaveformAsset:
    return InMemoryWaveformAsset(
        "present",
        WaveformSamples(
            time=np.array([0.0, 0.05]),
            idata=np.array([0.0, 1.0]),
            qdata=None,
        ),
    )


@pytest.fixture
def library_path(tmp_path: Path) -> Path:
    path = tmp_path / "library.yaml"
    path.write_text(
        "format: zcu.module-library\nformat_version: '3.0'\n", encoding="utf-8"
    )
    return path


def open_library(library_path: Path) -> ModuleLibrary:
    path = library_path
    return ModuleLibrary(path, assets=assets())


def write_document(library_path: Path, value: ModuleLibraryDocument) -> None:
    library_path.write_text(value.model_dump_json(), encoding="utf-8")


def test_modules_and_waveforms_share_names_within_a_component(
    library_path: Path,
) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    snapshot = library.snapshot()
    assert snapshot.entry_kind("Q1.pi") == "module"
    assert snapshot.entry_kind("Q1.base") == "waveform"
    assert "Q1.base" not in library.modules
    with pytest.raises(KeyError, match="Q1.absent"):
        snapshot.entry_kind("Q1.absent")
    with library.edit() as draft:
        with pytest.raises(ValueError, match="Q1.pi.*pulse"):
            draft.set_waveform("Q1.pi", ConstWaveformCfg(length=0.1))
        with pytest.raises(ValueError, match="Q1.base.*waveform"):
            draft.set_module("Q1.base", pulse())
        with pytest.raises(ValueError, match="Q1.pi.*pulse"):
            draft.set_module("Q1.pi", PulseResetSpec(pulse_cfg="Q1.pi2"))
        draft.set_waveform("Q2.pi", ConstWaveformCfg(length=0.1))
    reopened = open_library(library_path).snapshot()
    assert reopened.module_spec("Q1.pi") == pulse()
    assert reopened.waveform_keys() == ("Q1.base", "Q2.pi")


@pytest.mark.parametrize("path", ["", "Q1", "Q1.", ".pi", "Q1.pulses.pi", "Q1.pi.gain"])
def test_library_key_requires_component_and_name(path: str) -> None:
    with pytest.raises(ValueError, match="Invalid library key"):
        split_library_key(path)


def test_refresh_rejects_a_repeated_name_and_keeps_the_published_entry(
    library_path: Path,
) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    library_path.write_text(
        "format: zcu.module-library\nformat_version: '3.0'\ncomponents:\n  Q1:\n"
        "    pi: {style: const, length: 0.1}\n"
        "    pi: {style: const, length: 0.2}\n",
        encoding="utf-8",
    )
    with pytest.raises(YAMLError, match='duplicate key "pi"'):
        library.refresh()
    assert library.snapshot().module_spec("Q1.pi") == pulse()


@pytest.mark.parametrize("version", ["2.0", "2.1"])
def test_opening_a_grouped_library_reports_version_error(
    library_path: Path, version: str
) -> None:
    library_path.write_text(
        f"format: zcu.module-library\nformat_version: '{version}'\n"
        "components: {Q1: {waveforms: {base: {style: const, length: 0.1}}}}\n",
        encoding="utf-8",
    )
    original = library_path.read_bytes()
    with pytest.raises(VersionError) as error:
        ModuleLibrary(library_path)
    assert str(library_path) in str(error.value)
    assert error.value.__notes__
    assert library_path.read_bytes() == original


def test_captured_grouped_library_is_kept_but_not_readable() -> None:
    content = LibraryContent(
        {
            "format": "zcu.module-library",
            "format_version": "2.1",
            "components": {"Q1": {"waveforms": {"base": {"style": "const"}}}},
        }
    )
    snapshot = LibrarySnapshot.from_content(content)
    assert snapshot.content() == content
    for read in (
        snapshot.module_keys,
        snapshot.document,
        lambda: snapshot.waveform_spec("Q1.base"),
        lambda: snapshot.projection(("components", "Q1")),
        lambda: snapshot.summary(lambda value: value),
    ):
        with pytest.raises(ValueError, match="format '2.1'"):
            read()


def test_library_without_assets_supports_specs_but_rejects_arb_materialization(
    library_path: Path,
) -> None:
    path = library_path
    library = ModuleLibrary(path)
    with library.edit() as draft:
        draft.set_waveform(
            "Q1.arb",
            waveform_spec_from_raw({"style": "arb", "data": "present"}),
        )
    snapshot = library.snapshot()
    assert snapshot.entry_value("Q1.arb", kind="waveform")["data"] == "present"
    with pytest.raises(ValueError, match="assets"):
        snapshot.get_waveform("Q1.arb")


def test_module_metadata_round_trips_from_library_to_native_cfg(
    library_path: Path,
) -> None:
    library_path.write_text(
        """format: zcu.module-library
format_version: '3.0'
components:
  Q1:
      plain: {type: pulse, waveform: Q1.base, ch: 0, freq: 100, gain: 0.25, nqz: 1}
      empty: {type: pulse, waveform: Q1.base, ch: 0, freq: 100, gain: 0.25, nqz: 1, metadata: {}}
      pi:
        type: pulse
        waveform: Q1.base
        ch: 0
        freq: 100
        gain: 0.25
        nqz: 1
        metadata:
          fidelity: 0.9992
          trials: [1000, 1001]
          context: {note: '2026-12-05', repeated: true, error: null}
      base: {style: const, length: 0.05}
      active:
        type: reset/pulse
        pulse_cfg: Q1.pi
        metadata: {label: fast}
""",
        encoding="utf-8",
    )
    expected = {
        "fidelity": 0.9992,
        "trials": [1000, 1001],
        "context": {"note": "2026-12-05", "repeated": True, "error": None},
    }
    library = open_library(library_path)
    snapshot = library.snapshot()
    assert snapshot.entry_value("Q1.pi", kind="module")["metadata"] == expected
    with library.edit() as draft:
        draft.set_module("Q1.new", pulse())
    # Only the annotated pulse and reset retain metadata keys on disk.
    assert library_path.read_text(encoding="utf-8").count("metadata:") == 2
    snapshot = open_library(library_path).snapshot()
    assert snapshot.entry_value("Q1.pi", kind="module")["metadata"] == expected
    cfg = snapshot.get_module("Q1.active")
    assert cfg.to_dict()["metadata"] == {"label": "fast"}
    cfg.set_param("gain", 0.5)
    native = ModuleCfgFactory.from_core(cfg, context=None)
    assert isinstance(native, PulseResetCfg)
    assert native.pulse_cfg.gain == 0.5
    saved_cfg = json.loads(native.model_dump_json())
    assert saved_cfg["metadata"] == {"label": "fast"}
    assert saved_cfg["pulse_cfg"]["metadata"] == expected


@pytest.mark.parametrize(
    ("field", "path"),
    [
        ("metadata: {1: bad}", "metadata[1]"),
        ('metadata: {section: {"": empty}}', "metadata['section']['']"),
        ("metadata: {values: [0, .nan]}", "metadata['values'][1]"),
        ("metadata: {limits: {high: .inf}}", "metadata['limits']['high']"),
        ("metadata: {measured: 2026-12-05}", "metadata['measured']"),
        pytest.param("desc: legacy note", "desc", id="legacy-desc"),
    ],
)
def test_invalid_module_field_yields_a_path_without_hiding_valid_entries(
    library_path: Path, field: str, path: str
) -> None:
    original = f"""format: zcu.module-library
format_version: '3.0'
components:
  Q1:
      good: {{type: pulse, waveform: Q1.base, ch: 0, freq: 100, gain: 0.25, nqz: 1}}
      bad:
        type: pulse
        waveform: Q1.base
        ch: 0
        freq: 100
        gain: 0.25
        nqz: 1
        {field}
      base: {{style: const, length: 0.05}}
      bad_wave: {{style: const, length: 0.05, metadata: {{no: waveform}}}}
"""
    library_path.write_text(original, encoding="utf-8")
    library = open_library(library_path)
    snapshot = library.snapshot()
    assert snapshot.module_keys() == ("Q1.good",)
    assert snapshot.waveform_keys() == ("Q1.base",)
    assert path in snapshot.invalid_entries()["Q1.bad"]
    assert "metadata" in snapshot.invalid_entries()["Q1.bad_wave"]
    assert not library.refresh()
    assert library_path.read_text(encoding="utf-8") == original
    with library.edit() as draft:
        draft.set_module("Q1.good", pulse(gain=0.5))
    reopened = open_library(library_path).snapshot()
    assert not reopened.invalid_entries()
    assert reopened.entry_value("Q1.good", kind="module")["gain"] == 0.5


def test_header_only_open_and_empty_edit_do_not_rewrite(
    library_path: Path,
) -> None:
    original = library_path.read_bytes()
    library = open_library(library_path)
    assert library.source_path == library_path.resolve()
    assert library.snapshot().module_keys() == ()
    assert library.snapshot().waveform_keys() == ()
    changes: list[DocumentChange] = []
    library.subscribe(changes.append)
    with library.edit() as draft:
        assert draft.snapshot().document().components == {}
    assert library_path.read_bytes() == original
    assert changes == []


def test_explicit_empty_library_creation_is_readable_and_never_overwrites(
    library_path: Path,
) -> None:
    from zcu_tools.resources.context import library_store

    library_path.unlink()
    library_store.create_empty_library(library_path)
    library = ModuleLibrary(library_path)
    assert library.snapshot().module_keys() == ()
    assert library.snapshot().waveform_keys() == ()
    before = library_path.read_bytes()
    with pytest.raises(FileExistsError):
        library_store.create_empty_library(library_path)
    assert library_path.read_bytes() == before


def test_missing_document_is_not_created(library_path: Path) -> None:
    library_path.unlink()
    with pytest.raises(FileNotFoundError):
        open_library(library_path)
    assert not library_path.exists()


@pytest.mark.parametrize(
    "content",
    [
        "waveforms: {}\nmodules: {}\n",
        "format: wrong\nformat_version: '2.0'\n",
        "format: zcu.module-library\nformat_version: '1.0'\n",
        "format: zcu.module-library\nformat_version: '3.0'\nunknown: true\n",
    ],
)
def test_open_rejects_invalid_document_without_rewriting(
    library_path: Path, content: str
) -> None:
    library_path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="format|header|version|Extra"):
        open_library(library_path)
    assert library_path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("Q1.pi.gain", DocumentValue(True, 0.25)),
        ("Q1.pi.mixer_freq", DocumentValue(True, None)),
        ("Q1.missing.gain", DocumentValue(False, None)),
        ("Q1.pi.absent", DocumentValue(False, None)),
        ("Q1.pi.waveform.length", DocumentValue(True, 0.05)),
    ],
)
def test_snapshot_lookup_preserves_requested_missing_and_null(
    path: str, expected: DocumentValue
) -> None:
    assert LibrarySnapshot(document()).lookup(path) == expected


def test_snapshot_lookup_propagates_missing_child_instead_of_absent() -> None:
    value = document()
    del value.components["Q1"]["base"]
    with pytest.raises(ValueError, match="chain Q1.pi -> Q1.base"):
        LibrarySnapshot(value).lookup("Q1.pi.waveform.length")


def test_snapshot_preserves_specs_and_materializes_independent_cfgs() -> None:
    original = document()
    snapshot = LibrarySnapshot(original, assets=assets())
    original.components["Q1"]["pi"] = pulse(gain=0.9)
    assert snapshot.module_keys() == ("Q1.pi", "Q1.pi2")
    assert snapshot.waveform_keys() == ("Q1.base",)
    spec = snapshot.module_spec("Q1.pi")
    assert isinstance(spec, PulseSpec)
    assert spec.waveform == "Q1.base"
    spec.gain = 0.8
    cfg = snapshot.get_module("Q1.pi")
    assert isinstance(cfg, PulseCfg)
    assert isinstance(cfg.waveform, ConstWaveformCfg)
    assert cfg.gain == 0.25
    cfg.waveform.length = 0.8
    assert snapshot.value("Q1.pi.waveform.length") == 0.05
    copied = snapshot.document()
    copied.components["Q1"].clear()
    assert snapshot.module_keys() == ("Q1.pi", "Q1.pi2")
    assert snapshot.entry_value("Q1.pi", kind="module")["waveform"] == "Q1.base"


def test_validation_context_is_fresh_and_uses_fixed_snapshot() -> None:
    provider = assets()
    snapshot = LibrarySnapshot(document(), assets=provider)
    first = snapshot.validation_context()
    second = snapshot.validation_context()
    assert first is not second
    assert first.modules is snapshot
    assert first.assets is provider
    assert second.modules is snapshot


def test_snapshot_is_memory_only_and_does_not_implicitly_refresh(
    library_path: Path,
) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    first = library.snapshot()
    changed = document()
    changed.components["Q1"]["pi"] = pulse(gain=0.5)
    write_document(library_path, changed)
    library_path.unlink()
    assert first.value("Q1.pi.gain") == 0.25
    assert library.snapshot().value("Q1.pi.gain") == 0.25


@pytest.mark.parametrize("path", ["Q1", "Q1..pi", "Q1.pi.gain", "Q1.pulses.pi", ".pi"])
def test_entry_projection_requires_exact_concrete_root(path: str) -> None:
    snapshot = LibrarySnapshot(document())
    with pytest.raises(ValueError, match="library key"):
        snapshot.entry_value(path, kind="module")


def test_projection_kind_and_missing_root_are_distinct() -> None:
    snapshot = LibrarySnapshot(document())
    with pytest.raises(ValueError, match="Q1.base.*waveform"):
        snapshot.entry_value("Q1.base", kind="module")
    with pytest.raises(KeyError):
        snapshot.entry_value("Q1.absent", kind="module")
    with pytest.raises(AttributeError):
        snapshot.value("Q1.pi.absent")
    with pytest.raises(AttributeError):
        snapshot.value("Q1.absent.gain")


def test_entry_projection_does_not_expand_missing_asset_or_child() -> None:
    value = document()
    value.components["Q1"]["pi"] = pulse(waveform="Q1.absent")
    value.components["Q1"]["arb"] = waveform_spec_from_raw(
        {"style": "arb", "data": "absent"}
    )
    snapshot = LibrarySnapshot(value)
    assert snapshot.entry_value("Q1.pi", kind="module")["waveform"] == "Q1.absent"
    assert snapshot.entry_value("Q1.arb", kind="waveform")["data"] == "absent"
    with pytest.raises(ValueError, match="absent"):
        snapshot.get_module("Q1.pi")
    with pytest.raises(ValueError, match="assets"):
        snapshot.get_waveform("Q1.arb")


def test_draft_snapshot_supplies_previous_writes_to_later_materialization(
    library_path: Path,
) -> None:
    library = open_library(library_path)
    with library.edit() as draft:
        draft.set_waveform("Q1.base", ConstWaveformCfg(length=0.05))
        draft.set_module("Q1.pi", pulse())
        assert library.snapshot().module_keys() == ()
        assert draft.snapshot().value("Q1.pi.waveform.length") == 0.05
    assert open_library(library_path).snapshot().value("Q1.pi.gain") == 0.25


def test_manual_mappings_stay_local_until_save(library_path: Path) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    original = library_path.read_bytes()
    library.modules["Q1.pi"] = pulse(gain=0.5)
    del library.modules["Q1.pi2"]
    library.waveforms["Q1.extra"] = ConstWaveformCfg(length=0.1)

    assert library.modules["Q1.pi"] == pulse(gain=0.5)
    assert list(library.modules) == ["Q1.pi"]
    assert library_path.read_bytes() == original
    assert library.snapshot().module_spec("Q1.pi") == pulse()
    with pytest.raises(RuntimeError, match="save"), library.edit():
        pass

    library.save()
    reopened = open_library(library_path)
    assert dict(reopened.modules) == dict(library.modules)
    assert reopened.waveforms["Q1.extra"] == ConstWaveformCfg(length=0.1)


def test_managed_mappings_publish_only_on_success(library_path: Path) -> None:
    library = open_library(library_path)

    def fail() -> None:
        with library.edit() as draft:
            draft.modules["Q1.pi"] = pulse()
            raise ValueError("abort")

    with pytest.raises(ValueError, match="abort"):
        fail()
    assert not library.modules

    with library.edit() as draft:
        draft.modules["Q1.pi"] = pulse()
        assert draft.modules["Q1.pi"] == pulse()
        assert not library.modules
        with pytest.raises(RuntimeError, match="edit"):
            library.modules["Q1.pi2"] = pulse()
    assert open_library(library_path).modules["Q1.pi"] == pulse()


def test_manual_save_keeps_pending_values_after_conflict(library_path: Path) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    library.modules["Q1.pi"] = pulse(gain=0.5)
    other = open_library(library_path)
    with other.edit() as draft:
        draft.modules["Q1.pi"] = pulse(gain=0.6)

    with pytest.raises(ConflictError):
        library.save()
    assert library.modules["Q1.pi"] == pulse(gain=0.5)
    assert open_library(library_path).modules["Q1.pi"] == pulse(gain=0.6)


def test_body_failure_does_not_publish_or_write(library_path: Path) -> None:
    original = library_path.read_bytes()
    library = open_library(library_path)
    changes: list[DocumentChange] = []
    library.subscribe(changes.append)

    def rejected_edit() -> None:
        with library.edit() as draft:
            draft.set_module("Q1.pi", pulse())
            raise RuntimeError("reject body")

    with pytest.raises(RuntimeError, match="reject body"):
        rejected_edit()
    assert library.snapshot().module_keys() == ()
    assert library_path.read_bytes() == original
    assert changes == []


def test_edit_expires_and_nested_edit_is_rejected(library_path: Path) -> None:
    library = open_library(library_path)
    with library.edit() as draft, pytest.raises(RuntimeError), library.edit():
        pass
    with pytest.raises(RuntimeError):
        draft.snapshot()
    with pytest.raises(RuntimeError):
        draft.set_module("Q1.pi", pulse())


@pytest.mark.parametrize("target", ["Q1.pi", "Q1.pi2", "Q1.base", "Q1.copy.gain"])
def test_invalid_rename_does_not_mutate_original(target: str) -> None:
    snapshot = LibrarySnapshot(document())
    before = snapshot.document()
    with pytest.raises(ValueError, match="destination|library key"):
        snapshot.renamed("Q1.pi", target, kind="module")
    assert snapshot.document() == before


def test_active_rename_preserves_old_snapshot(
    library_path: Path,
) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    before = library.snapshot().entry_value("Q1.pi", kind="module")
    with library.edit() as draft:
        draft.rename("Q1.pi", "Q1.copy", kind="module")
        assert draft.snapshot().entry_value("Q1.copy", kind="module") == before
        assert library.snapshot().entry_value("Q1.pi", kind="module") == before
    reopened = open_library(library_path).snapshot()
    assert reopened.entry_value("Q1.copy", kind="module") == before
    assert "Q1.pi" not in reopened.module_keys()


def test_delete_candidate_and_live_delete_do_not_cascade(
    library_path: Path,
) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    before = library.snapshot()
    deleted = before.deleted("Q1.base", kind="waveform")
    assert deleted.waveform_keys() == ()
    assert before.waveform_keys() == ("Q1.base",)
    assert deleted.entry_value("Q1.pi", kind="module")["waveform"] == "Q1.base"
    with library.edit() as draft:
        draft.delete("Q1.base", kind="waveform")
    assert open_library(library_path).snapshot().waveform_keys() == ()
    with pytest.raises(ValueError, match="Q1.base"):
        library.snapshot().get_module("Q1.pi")


def test_conflict_rejects_complete_losing_proposal(
    library_path: Path,
) -> None:
    write_document(library_path, document())
    losing, winning = open_library(library_path), open_library(library_path)

    def competing_edits() -> None:
        with losing.edit() as draft:
            draft.set_module("Q1.pi", pulse(gain=0.5))
            draft.set_module("Q1.extra", pulse(gain=0.7))
            with winning.edit() as winner:
                winner.set_module("Q1.pi", pulse(gain=0.6))

    with pytest.raises(ConflictError):
        competing_edits()
    current = open_library(library_path).snapshot()
    assert current.value("Q1.pi.gain") == 0.6
    assert "Q1.extra" not in current.module_keys()
    assert losing.snapshot().value("Q1.pi.gain") == 0.25


def test_refresh_publishes_after_install_and_unsubscribe_is_idempotent(
    library_path: Path,
) -> None:
    write_document(library_path, document())
    library, other = open_library(library_path), open_library(library_path)
    observed: list[tuple[str, float]] = []

    def observe(change: DocumentChange) -> None:
        gain = library.snapshot().value("Q1.pi.gain")
        assert isinstance(gain, float)
        observed.append((change.reason, gain))

    unsubscribe: Callable[[], None] = library.subscribe(observe)
    with other.edit() as draft:
        draft.set_module("Q1.pi", pulse(gain=0.5))
    assert library.snapshot().value("Q1.pi.gain") == 0.25
    assert library.refresh()
    assert observed == [("refresh", 0.5)]
    assert not library.refresh()
    unsubscribe()
    unsubscribe()
    with library.edit() as draft:
        draft.set_module("Q1.pi", pulse(gain=0.6))
    assert observed == [("refresh", 0.5)]


def test_invalid_refresh_retains_published_snapshot(library_path: Path) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    library_path.write_text("format: wrong\nformat_version: '2.0'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        library.refresh()
    assert library.snapshot().value("Q1.pi.gain") == 0.25


def test_inline_waveform_and_asset_capability_are_kept_out_of_entry_projection() -> (
    None
):
    value = document()
    value.components["Q1"]["pi"] = PulseSpec(
        ch=0, nqz=1, freq=100.0, gain=0.25, waveform=ConstWaveformCfg(length=0.12)
    )
    value.components["Q1"]["arb"] = waveform_spec_from_raw(
        {"style": "arb", "data": "present"}
    )
    snapshot = LibrarySnapshot(value, assets=assets())
    assert snapshot.value("Q1.pi.waveform.length") == 0.12
    assert snapshot.entry_value("Q1.arb", kind="waveform") == {
        "style": "arb",
        "data": "present",
    }
    waveform = snapshot.get_waveform("Q1.arb")
    assert waveform.length == 0.05
    assert snapshot.waveform_spec("Q1.arb").model_dump() == {
        "style": "arb",
        "data": "present",
    }


def test_pure_waveform_rename_does_not_evaluate_reference_cycle_or_asset() -> None:
    value = document()
    value.components["Q1"]["cycle"] = waveform_spec_from_raw(
        {"style": "flat_top", "length": 0.1, "raise_waveform": "Q1.cycle"}
    )
    value.components["Q1"]["arb"] = waveform_spec_from_raw(
        {"style": "arb", "data": "absent"}
    )
    snapshot = LibrarySnapshot(value)
    renamed = snapshot.renamed("Q1.cycle", "Q1.copy", kind="waveform")
    assert (
        renamed.entry_value("Q1.copy", kind="waveform")["raise_waveform"] == "Q1.cycle"
    )
    moved = renamed.renamed("Q1.arb", "R1.copy", kind="waveform")
    assert moved.entry_value("R1.copy", kind="waveform")["data"] == "absent"


def test_atomic_replace_failure_does_not_publish_candidate(
    library_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_document(library_path, document())
    library = open_library(library_path)
    original = library_path.read_bytes()
    changes: list[DocumentChange] = []
    library.subscribe(changes.append)

    def reject_replace(_source: str | Path, _destination: str | Path) -> None:
        raise OSError("replace rejected")

    monkeypatch.setattr(os, "replace", reject_replace)
    with pytest.raises(OSError, match="replace rejected"), library.edit() as draft:
        draft.set_module("Q1.pi", pulse(gain=0.5))
    assert library.snapshot().value("Q1.pi.gain") == 0.25
    assert library_path.read_bytes() == original
    assert changes == []


def test_obsolete_nested_readout_is_reported_while_flat_readout_loads(
    library_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw = {
        "format": "zcu.module-library",
        "format_version": "3.0",
        "components": {
            "Q1": {
                "probe": {
                    "type": "readout/pulse",
                    "gen_ch": 1,
                    "nqz": 1,
                    "freq": 100.0,
                    "gain": 0.5,
                    "waveform": "Q1.base",
                    "ro_ch": 0,
                    "ro_length": 1.0,
                },
                "broken_probe": {
                    "type": "readout/pulse",
                    "pulse_cfg": {
                        "type": "pulse",
                        "ch": 0,
                        "nqz": 1,
                        "freq": 100.0,
                        "gain": 0.5,
                        "waveform": {"style": "const", "length": 0.5},
                    },
                    "ro_cfg": {
                        "type": "readout/direct",
                        "ro_ch": 0,
                        "ro_freq": 100.0,
                        "ro_length": 1.0,
                    },
                },
                "base": {"style": "const", "length": 0.5},
            }
        },
    }
    path = library_path
    path.write_text(json.dumps(raw), encoding="utf-8")
    original = path.read_bytes()

    with caplog.at_level(logging.WARNING):
        library = open_library(library_path)

    snapshot = library.snapshot()
    assert snapshot.module_keys() == ("Q1.probe",)
    cfg = snapshot.get_module("Q1.probe")
    assert isinstance(cfg, PulseReadoutCfg)
    assert (cfg.gen_ch, cfg.ro_ch, cfg.freq) == (1, 0, 100.0)
    assert cfg.waveform.length == 0.5
    with pytest.raises(KeyError, match="broken_probe"):
        snapshot.module_spec("Q1.broken_probe")
    assert path.read_bytes() == original
    assert library.snapshot().invalid_entries()["Q1.broken_probe"]
    assert not library.refresh()


def test_mux_herald_roundtrips_library_keys_and_quoted_tone_positions(
    library_path: Path,
) -> None:
    from zcu_tools import cfg_model

    library = open_library(library_path)
    readout = cfg_model.module_spec_from_raw(
        {
            "type": "readout/mux",
            "gen_ch": 0,
            "nqz": 1,
            "mixer_freq": 1000.0,
            "length": 0.5,
            "ro_length": 0.4,
            "tones": [{"freq": 1000.0, "gain": 0.1, "ro_ch": 4}],
        }
    )
    herald = cfg_model.module_spec_from_raw(
        {
            "type": "reset/mux_herald",
            "readout": "Q1.mux",
            "keep": {"0": "g"},
            "prepare": "Q1.cooldown",
        }
    )
    with library.edit() as draft:
        draft.set_waveform("Q1.base", cfg_model.ConstWaveformCfg(length=0.2))
        draft.set_module("Q1.mux", readout)
        draft.set_module("Q1.cooldown", cfg_model.PulseResetSpec(pulse_cfg=pulse()))
        draft.set_module("Q1.herald", herald)

    snapshot = open_library(library_path).snapshot()
    assert snapshot.module_spec("Q1.herald") == herald
    resolved = snapshot.get_module("Q1.herald")
    assert isinstance(resolved, cfg_model.MuxHeraldResetCfg)
    assert resolved.keep == {0: "g"}
    assert resolved.readout == snapshot.get_module("Q1.mux")
    assert resolved.prepare == snapshot.get_module("Q1.cooldown")


def test_mux_and_pulse_readouts_roundtrip_and_materialize_fixed_snapshot(
    library_path: Path,
) -> None:
    from zcu_tools import cfg_model

    raw: cfg_model.CfgInputMap = {
        "type": "readout/mux",
        "gen_ch": 9,
        "nqz": 2,
        "mixer_freq": 6000.0,
        "length": 2.0,
        "ro_length": 1.5,
        "tones": [
            {
                "freq": 6020.0,
                "gain": 0.05,
                "phase": 90.0,
                "ro_ch": 4,
                "label": "upper",
            },
            {"freq": 5980.0, "gain": -0.04, "phase": 0.0, "ro_ch": 1, "label": ""},
        ],
    }
    library = open_library(library_path)
    with library.edit() as draft:
        draft.set_module("Q1.mux", cfg_model.module_spec_from_raw(raw))
        draft.set_module(
            "Q1.pulse",
            cfg_model.module_spec_from_raw(
                {
                    "type": "readout/pulse",
                    "gen_ch": 0,
                    "nqz": 1,
                    "freq": 100.0,
                    "gain": 0.1,
                    "ro_ch": 0,
                    "ro_length": 1.0,
                    "waveform": {"style": "const", "length": 0.5},
                }
            ),
        )
    fixed = open_library(library_path).snapshot()
    spec = fixed.module_spec("Q1.mux")
    assert isinstance(spec, cfg_model.MuxReadoutSpec)
    expected_tones = TypeAdapter(list[dict[str, object]]).validate_python(raw["tones"])
    assert fixed.entry_value("Q1.mux", kind="module")["tones"] == [
        {**tone, "classifier": None} for tone in expected_tones
    ]
    cfg = cfg_model.ModuleCfgFactory.from_raw(
        "Q1.mux", context=fixed.validation_context()
    )
    assert isinstance(cfg, cfg_model.MuxReadoutCfg)
    assert [(tone.freq, tone.ro_ch) for tone in cfg.tones] == [(6020.0, 4), (5980.0, 1)]
    assert isinstance(fixed.get_module("Q1.pulse"), PulseReadoutCfg)
    with library.edit() as draft:
        draft.set_module("Q1.mux", spec.with_updates(length=3.0))
    library_path.unlink()
    cfg.tones.reverse()
    assert fixed.get_module("Q1.mux").to_dict()["tones"] == raw["tones"]
    assert fixed.get_module("Q1.mux").to_dict()["length"] == 2.0
