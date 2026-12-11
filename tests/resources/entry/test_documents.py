"""Notebook authoring through an entry's scoped document group."""

import pytest
from ruamel.yaml import YAML
from zcu_tools.resources.document_store import ConflictError
from zcu_tools.resources.entry import ResultEntry, parameter_content, source_path
from zcu_tools.resources.parameter_fields import FieldView


def test_parameter_assignments_wait_for_save(entry: ResultEntry) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    entry.new_point("one")
    point = entry.documents("one")
    qubit = point.parameters.Q1
    qubit.rate = 5100.0
    assert point.parameters.Q1.rate == 5100.0
    assert qubit.rate == 5100.0
    assert entry.parameters("one").Q1.rate == 5000.0
    assert parameter_content(point.parameters) == parameter_content(
        entry.parameters("one")
    )

    point.parameters.save()
    assert entry.parameters("one").Q1.rate == 5100.0
    assert entry.parameters().Q1.rate == 5000.0


def test_parameter_edit_commits_only_on_normal_exit(entry: ResultEntry) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    parameters = entry.documents().parameters

    def cancel_edit() -> None:
        with parameters.edit() as draft:
            draft.Q1.rate = 5100.0
            raise RuntimeError("cancel")

    with pytest.raises(RuntimeError, match="cancel"):
        cancel_edit()
    assert entry.parameters().Q1.rate == 5000.0

    with parameters.edit() as draft:
        draft.Q1.rate = 5200.0
        assert entry.parameters().Q1.rate == 5000.0
    assert entry.parameters().Q1.rate == 5200.0


def test_parameter_save_detects_conflicting_edits(entry: ResultEntry) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    entry.new_point("one")
    first = entry.documents("one").parameters
    second = entry.documents("one").parameters
    first.Q1.rate = 5100.0
    second.Q1.rate = 5200.0
    second.save()

    with pytest.raises(ConflictError):
        first.save()
    assert first.Q1.rate == 5100.0
    assert entry.parameters("one").Q1.rate == 5200.0


def test_component_named_save_remains_accessible_from_the_document_group(
    entry: ResultEntry,
) -> None:
    entry.new_point("one")
    parameters = entry.documents("one").parameters
    entry.parameters("one").add_component("save", kind="fake/drive/a", rate=5000.0)

    parameters.refresh()
    parameters["save"].rate = 5100.0
    parameters.save()

    assert entry.documents("one").parameters["save"].rate == 5100.0
    with parameters.edit() as draft:
        draft["save"].rate = 5200.0
    assert entry.documents("one").parameters["save"].rate == 5200.0


def test_pending_edit_preserves_unset_nested_parameter_fields(
    entry: ResultEntry,
) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", wiring={"ch": 1})
    parameters = entry.documents().parameters
    wiring = parameters.Q1.wiring
    assert isinstance(wiring, FieldView)
    assert wiring.ro_ch is None

    parameters.description = "not saved"
    assert wiring.ro_ch is None


def test_pending_add_is_visible_when_components_section_was_omitted(
    entry: ResultEntry,
) -> None:
    source = source_path(entry.new_point("empty"))
    yaml = YAML(typ="rt")
    content = yaml.load(source.read_text())
    content.pop("components", None)
    with source.open("w") as stream:
        yaml.dump(content, stream)
    parameters = entry.documents("empty").parameters

    parameters.add_component("Q1", kind="fake/drive/a", rate=5000.0)
    assert parameters.Q1.rate == 5000.0
    with pytest.raises(AttributeError, match="Q1"):
        _ = entry.parameters("empty").Q1
    parameters.save()
    assert entry.parameters("empty").Q1.rate == 5000.0
