"""Fixed-capture session fixtures for the writeback tests."""

from collections.abc import Generator
from pathlib import Path

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg
from zcu_tools.gui.app.measure.writeback import WritebackService
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry


@pytest.fixture
def session(
    tmp_path: Path,
) -> Generator[tuple[ResultEntry, ContextService, WritebackService]]:
    before = registry_state()
    try:
        register_fakes()
        installed = registry_state()
        entry = ResultEntry.create(
            "entry",
            result_root=tmp_path / "Result",
            database_root=tmp_path / "Database",
        )
        point = entry.new_point("a")
        with point.edit() as draft:
            draft.add_component("Q1", kind="fake/drive/a")
            draft.set("general.ext.flux_value", 2.0)
        with entry.library("a").edit() as draft:
            draft.set_waveform("Q1.waveforms.flat", ConstWaveformCfg(length=0.1))
        bus = BaseEventBus()
        context = ContextService(
            SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
            bus,
            bind_assets=ArbWaveformDatabase.info_at,
        )
        context.install_entry(entry)
        control = context
        control.use_point("a")
        service = WritebackService(control, arb_names=lambda: ())
        yield entry, control, service
        assert registry_state() == installed
    finally:
        restore_registry(before)
