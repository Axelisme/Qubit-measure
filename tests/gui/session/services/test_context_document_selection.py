"""Global-default and focused-only document selection through the context port."""

import pytest
from ruamel.yaml.error import YAMLError
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    DocumentSetRef,
    PointCreateRequest,
)
from zcu_tools.gui.session.events import ContextSwitchedPayload
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase


def test_default_capture_reads_global_while_focus_remains_point(
    selected: tuple[ContextService, BaseEventBus, ResultEntry],
) -> None:
    context, _, rich_entry = selected
    point = rich_entry.new_point("local")
    point.Q1.rate = 5200.0
    context.install_entry(rich_entry)
    context.use_point("local")
    before = context.get_source_binding()
    revisions = context.get_installed_file_revisions()

    capture = context.read_context()

    assert capture.value("Q1.rate") == 4300.0
    assert capture.target == DocumentSetRef(entry_name=rich_entry.result_path.name)
    assert context.current_point_label() == "local"
    assert context.get_source_binding() == before
    assert context.get_installed_file_revisions() == revisions


def test_default_document_edits_target_global_not_focused_point(
    selected: tuple[ContextService, BaseEventBus, ResultEntry],
) -> None:
    context, _, rich_entry = selected
    rich_entry.aliases().save(EntryAliases(aliases={"driver": "Q1"}))
    point = rich_entry.new_point("local")
    point.Q1.rate = 5200.0
    rich_entry.aliases("local").save(EntryAliases(aliases={"driver": "Q2"}))
    context.install_entry(rich_entry)
    context.use_point("local")
    old_point = context.read_context(point="local")
    revisions = context.get_file_revisions()

    assert context.get_aliases() == {"driver": "Q1"}
    assert context.inspect_document().components["Q1"].model_dump()["rate"] == 4300.0
    context.apply_aliases({"driver": "Q3"})
    context.add_component("Q3", "fake/drive/a", {"rate": 6100.0, "sense": "R3"})

    assert context.read_context().value("$driver.rate") == 6100.0
    assert rich_entry.aliases().read().require_valid().aliases == {"driver": "Q3"}
    assert context.read_context(point="local").value("Q1.rate") == 5200.0
    assert old_point.value("Q1.rate") == 5200.0
    assert context.get_file_revisions() == revisions
    assert rich_entry.aliases("local").read().require_valid().aliases == {
        "driver": "Q2"
    }


@pytest.mark.parametrize(
    "command", ["capture", "inspect", "alias-read", "alias-write", "add"]
)
def test_document_commands_reject_nonfocused_point_without_effects(
    selected: tuple[ContextService, BaseEventBus, ResultEntry], command: str
) -> None:
    _, _, rich_entry = selected
    rich_entry.new_point("local")
    rich_entry.new_point("other")
    state = SessionState(SessionEnv(parameters=None, soc=None, soccfg=None))
    bus = BaseEventBus()
    context = ContextService(state, bus, bind_assets=ArbWaveformDatabase.info_at)
    context.install_entry(rich_entry)
    context.use_point("local")
    capture = context.read_context(point="local")
    binding = context.get_source_binding()
    revisions = context.get_installed_file_revisions()
    version = state.version.get("context")
    files = {path: path.read_bytes() for path in rich_entry.result_path.rglob("*.yaml")}
    facts: list[ContextSwitchedPayload] = []
    subscription = bus.subscribe(ContextSwitchedPayload, facts.append)
    commands = {
        "capture": lambda: context.read_context(point="other"),
        "inspect": lambda: context.inspect_document(point="other"),
        "alias-read": lambda: context.get_aliases(point="other"),
        "alias-write": lambda: context.apply_aliases({"driver": "Q1"}, point="other"),
        "add": lambda: context.add_component("Q3", "fake/drive/a", {}, point="other"),
    }
    try:
        with pytest.raises(InvalidInputError, match="not the focused point"):
            commands[command]()
        assert context.current_point_label() == "local"
        assert context.get_source_binding() == binding
        assert context.get_installed_file_revisions() == revisions
        assert state.version.get("context") == version
        assert facts == []
        assert {
            path: path.read_bytes() for path in rich_entry.result_path.rglob("*.yaml")
        } == files
        assert context.read_context(point="local").value("Q1.rate") == 4300.0
        assert capture.value("Q1.rate") == 4300.0
    finally:
        subscription.unsubscribe()


def clone_request(label: str, source: str) -> PointCreateRequest:
    return PointCreateRequest(
        label, "", CommandOrigin("gui"), mode="clone", clone_from=source
    )


@pytest.mark.parametrize(
    "problem",
    [
        "missing source",
        "bad parameters",
        "bad library",
        "unreadable aliases",
        "occupied",
    ],
)
def test_failed_clone_keeps_the_selection_and_every_file(
    selected: tuple[ContextService, BaseEventBus, ResultEntry], problem: str
) -> None:
    context, _, entry = selected
    entry.new_point("source")
    points = entry.result_path / "points"
    if problem == "bad parameters":
        (points / "source/parameters.yaml").write_text("{broken")
    elif problem == "bad library":
        (points / "source/library.yaml").write_text("modules: [")
    elif problem == "unreadable aliases":
        (points / "source/aliases.yaml").mkdir()
    elif problem == "occupied":
        (points / "copy").mkdir()
        (points / "copy/notes.txt").write_text("keep me")
    binding = context.get_source_binding()
    files = {path: path.read_bytes() for path in points.rglob("*") if path.is_file()}

    source = "missing" if problem == "missing source" else "source"
    with pytest.raises((OSError, YAMLError, InvalidInputError)):
        context.new_point(clone_request("copy", source))

    assert context.current_point_label() == "first"
    assert context.get_source_binding() == binding
    assert {
        path: path.read_bytes() for path in points.rglob("*") if path.is_file()
    } == files


def test_point_without_a_library_file_can_be_cloned_and_used(
    selected: tuple[ContextService, BaseEventBus, ResultEntry],
) -> None:
    context, _, entry = selected
    entry.new_point("source")
    points = entry.result_path / "points"
    (points / "source/library.yaml").unlink()

    context.new_point(clone_request("copy", "source"))
    for label in ("copy", "source"):
        context.use_point(label)
        capture = context.read_context(point=label)
        assert capture.value("Q1.rate") == 4300.0
        assert capture.library.module_keys() == ()
        assert not (points / label / "library.yaml").exists()


def test_new_and_use_act_on_the_entry_opened_last(
    selected: tuple[ContextService, BaseEventBus, ResultEntry],
) -> None:
    context, _, first = selected
    second = ResultEntry.create(
        "second",
        result_root=first.result_path.parent,
        database_root=first.database_path.parent,
    )
    second.new_point("shared")
    first.new_point("shared")
    context.install_entry(second)

    assert context.current_point_label() is None
    assert context.use_point("shared").entry_name == "second"
    context.new_point(clone_request("next", "shared"))

    assert second.list_points() == ["next", "shared"]
    assert first.list_points() == ["first", "shared"]
