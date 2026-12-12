"""Unselected context reads, alias edits and explicit command failures."""

from pathlib import Path

import pytest
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.context_types import DocumentSetRef
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.session.value_lookup import MissingValue
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.entry.alias_table import AliasRow
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus


@pytest.fixture
def control() -> ContextService:
    return ContextService(
        SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
        BaseEventBus(),
        bind_assets=ArbWaveformDatabase.info_at,
    )


def test_empty_owner_reads_and_value_sources(control: ContextService) -> None:
    assert control.get_entry_info() is None
    assert control.list_points() == ()
    assert control.get_source_binding() is None
    assert control.list_value_sources() == ()
    with pytest.raises(MissingValue):
        control.read_value_source("device.flux.value", "float")


def test_alias_edit_without_entry_rejects_without_retaining_the_request(
    control: ContextService,
) -> None:
    rows = (AliasRow("qubit", "Q2"), AliasRow("resonator", "$qubit.resonator"))
    with pytest.raises(FailedPreconditionError) as failure:
        control.apply_alias_rows(rows, point=control.current_point_label())
    assert failure.value.reason_code == "no_context"
    assert control.get_alias_rows(point=control.current_point_label()) == ()
    assert control.get_entry_info() is None
    assert control.get_source_binding() is None


@pytest.mark.parametrize(
    "rows",
    [
        (AliasRow("qubit", "$qubit.resonator"),),
        (AliasRow("resonator", "$qubit.resonator"), AliasRow("qubit", "Q2")),
        (AliasRow("qubit", "Q1"), AliasRow("qubit", "Q2")),
    ],
)
def test_rejected_alias_submission_preserves_the_authored_table(
    control: ContextService, rows: tuple[AliasRow, ...], tmp_path: Path
) -> None:
    control.install_entry(
        ResultEntry.create(
            "entry",
            result_root=tmp_path / "result",
            database_root=tmp_path / "Database",
        )
    )
    original = (AliasRow("qubit", "Q1"), AliasRow("resonator", "$qubit.resonator"))
    control.apply_alias_rows(original, point=control.current_point_label())
    with pytest.raises(InvalidInputError) as caught:
        control.apply_alias_rows(rows, point=control.current_point_label())
    assert caught.value.reason_code == "alias_invalid"
    assert control.get_alias_rows(point=control.current_point_label()) == original


def test_empty_owner_capture_and_write_fail_explicitly(
    control: ContextService,
) -> None:
    with pytest.raises(FailedPreconditionError) as capture:
        capture_focus(control)
    assert capture.value.reason_code == "no_context"
    with pytest.raises(FailedPreconditionError) as write:
        control.set_parameter(
            DocumentSetRef(entry_name="entry", point="a"), "Q1.rate", 4300.0
        )
    assert write.value.reason_code == "no_entry"
