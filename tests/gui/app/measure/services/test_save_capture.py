"""Fixed context/storage through Context, Tab, synchronous Save and RunInputs."""

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.context_control import ContextControlPort
from zcu_tools.gui.session.context_types import (
    ContextSourceFault,
    ContextSourceUnavailableError,
)
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry


@dataclass
class SaveSession:
    entry: ResultEntry
    context: ContextService
    control: ContextControlPort
    state: State
    bus: BaseEventBus


@pytest.fixture
def session(tmp_path: Path) -> Generator[SaveSession]:
    before = registry_state()
    try:
        register_fakes()
        installed = registry_state()
        entry = ResultEntry.create(
            "entry-a",
            result_root=tmp_path / "Result",
            database_root=tmp_path / "Database",
        )
        entry.parameters().add_component("Q1", kind="fake/drive/a")
        entry.parameters().add_component("Q2", kind="fake/drive/a")
        entry.new_point("p")
        state = State(SessionEnv(parameters=None, soc=None, soccfg=None))
        bus = BaseEventBus()
        context = ContextService(state, bus, bind_assets=ArbWaveformDatabase.info_at)
        context.install_entry(entry)
        control = context
        control.use_point("p")
        yield SaveSession(entry, context, control, state, bus)
        assert registry_state() == installed
    finally:
        restore_registry(before)


def _bound(session: SaveSession) -> DocumentSetCapture:
    return capture_focus(session.control).bind_aliases({"driver": "Q1"})


def test_storage_and_alias_names_stay_fixed_after_switch(
    session: SaveSession, tmp_path: Path
) -> None:
    target = require_target(capture_focus(session.control))
    session.control.set_parameter(target, "general.description", "original")
    capture = _bound(session)
    session.control.set_parameter(target, "general.description", "edited")
    session.control.apply_aliases(
        {"driver": "Q2"}, point=session.control.current_point_label()
    )
    session.entry.new_point("q")
    session.control.use_point("q")
    other = ResultEntry.create(
        "entry-b", result_root=tmp_path / "Result", database_root=tmp_path / "Database"
    )
    session.context.install_entry(other)

    storage = capture.capture_storage()
    assert storage.entry_name == session.entry.result_path.name
    assert storage.entry_name == "entry-a"
    assert storage.point == "p"
    assert storage.description == "original"
    assert capture.alias_names() == {"driver": "Q1"}
    assert storage.result_path == session.entry.result_path
    assert storage.database_path == session.entry.database_path
    assert storage.ledger is capture.capture_storage().ledger


def test_current_storage_description_updates_without_rewriting_old_capture(
    session: SaveSession,
) -> None:
    old = capture_focus(session.control)
    session.control.set_parameter(require_target(old), "general.description", "new")
    fresh = capture_focus(session.control)
    assert fresh.capture_storage().description == "new"
    assert old.capture_storage().description != "new"
    current = session.control.read_target(require_target(old))
    assert current.capture_storage().description == "new"


@pytest.mark.parametrize("kind", ["module", "waveform"])
def test_library_publication_preserves_storage_origin(
    session: SaveSession, kind: str
) -> None:
    original = capture_focus(session.control)
    if kind == "module":
        session.control.set_module(
            require_target(original),
            "Q1.pi",
            PulseSpec(ch=0, nqz=1, freq=100.0, gain=0.2, waveform="Q1.base"),
        )
    else:
        session.control.set_waveform(
            require_target(original), "Q1.base", ConstWaveformCfg(length=1.0)
        )
    storage = capture_focus(session.control).capture_storage()
    assert storage == original.capture_storage()


def test_storage_requires_saved_origin_and_readable_sources(
    session: SaveSession,
) -> None:
    saved = capture_focus(session.control)
    fault = ContextSourceFault(
        "point", Path("/unavailable/parameters.yaml"), "ValueError", "broken"
    )
    unavailable = DocumentSetCapture(
        point=saved.document(),
        library=saved.library,
        target=saved.target,
        storage=saved.storage,
        source_faults=(fault,),
    )
    with pytest.raises(ContextSourceUnavailableError):
        unavailable.capture_storage()
    unbound = DocumentSetCapture(
        point=saved.document(), library=saved.library, target=saved.target
    )
    with pytest.raises(FailedPreconditionError, match="saved-point storage"):
        unbound.capture_storage()
    session.context.install_entry(session.entry)
    global_storage = capture_focus(session.control).capture_storage()
    assert global_storage.point is None
    assert global_storage.result_path == session.entry.result_path


def test_storage_rejects_mismatched_target(session: SaveSession) -> None:
    saved = capture_focus(session.control)
    session.entry.new_point("q")
    session.control.use_point("q")
    other = capture_focus(session.control)
    with pytest.raises(ValueError, match="origin"):
        DocumentSetCapture(
            point=saved.document(),
            library=saved.library,
            target=other.target,
            storage=saved.storage,
        )
