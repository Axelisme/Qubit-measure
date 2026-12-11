"""Complete seeded points through ResultEntry and its public document views."""

import shutil
from collections.abc import Generator
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from ruamel.yaml import YAML
from zcu_tools.format_version import YamlMap
from zcu_tools.resources.document_store import ConflictError
from zcu_tools.resources.entry import (
    ComponentSchema,
    ParameterView,
    ResultEntry,
    UnknownKindError,
    component_registry,
    document_revision,
    snapshot,
    source_path,
)
from zcu_tools.resources.entry.views import FieldView


def field_view(value: object) -> FieldView:
    """Require an editable container returned by a public view."""
    assert isinstance(value, FieldView)
    return value


class RequiredRangeSchema(ComponentSchema):
    low: float
    high: float


class DefaultTiming(BaseModel):
    width: float
    note: str


class NotebookSchema(ComponentSchema):
    model_config = ConfigDict(extra="forbid")
    gain: Annotated[float, Field(gt=0)]
    title: str
    token: str = Field(default_factory=lambda: str(uuid4()))
    timing: DefaultTiming = Field(
        default_factory=lambda: DefaultTiming(width=2.0, note="factory")
    )

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        return value.strip().lower()


@pytest.fixture
def range_kind(registry_state_guard: None) -> Generator[str]:
    kind = "test/point-range"
    component_registry.register(kind, RequiredRangeSchema)
    try:
        yield kind
    finally:
        component_registry.unregister(kind)


@pytest.fixture
def notebook_kind(registry_state_guard: None) -> Generator[str]:
    kind = "test/point-notebook"
    component_registry.register(kind, NotebookSchema)
    try:
        yield kind
    finally:
        component_registry.unregister(kind)


@pytest.fixture
def working_point(entry: ResultEntry) -> ParameterView:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    point = entry.new_point("a")
    point.Q1.duration = 12.0
    return point


def write_yaml(source: Path, document: object) -> None:
    with source.open("w", encoding="utf-8") as stream:
        YAML(typ="rt").dump(document, stream)


def test_empty_point_uses_owner_defaults_without_inheriting_global_values(
    entry: ResultEntry,
) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    with entry.parameters().edit() as draft:
        draft.description = "global description"
        draft.set("general.ext", {"operator": "global"})
        draft.set_meta("Q1.rate", {"note": "global"})
    global_bytes = (entry.result_path / "parameters.yaml").read_bytes()
    point = entry.new_point("blank", mode="empty", description="new description")

    content = snapshot(point)
    assert content.components == {}
    assert content.metadata == {}
    assert content.general.description == "new description"
    assert content.general.ext == {}
    assert content.general.created_at
    directory = entry.result_path / "points/blank"
    assert sorted(path.name for path in directory.iterdir()) == ["parameters.yaml"]
    assert document_revision(entry.library("blank")).revision is None
    assert entry.aliases("blank").read().revision.revision is None
    assert (entry.result_path / "parameters.yaml").read_bytes() == global_bytes


@pytest.mark.parametrize(
    "mode,source",
    [("inherit", "source"), ("empty", "source"), ("clone", None)],
)
def test_new_point_rejects_mode_source_mismatch_before_creating_destination(
    entry: ResultEntry,
    mode: Literal["inherit", "empty", "clone"],
    source: str | None,
) -> None:
    entry.new_point("source")
    with pytest.raises(ValueError, match="clone"):
        entry.new_point("invalid", mode=mode, clone_from=source)
    assert entry.list_points() == ["source"]


def test_point_reads_only_requested_leaf_and_rejects_invalid_document_edits(
    entry: ResultEntry, range_kind: str
) -> None:
    entry.parameters().add_component("sensor", kind=range_kind, low=1.0, high=2.0)
    entry.new_point("partial")
    path = entry.result_path / "points" / "partial" / "parameters.yaml"
    raw = YAML(typ="safe").load(path)
    raw["components"]["sensor"]["high"] = ["not a number"]
    write_yaml(path, raw)
    before = path.read_bytes()

    point = entry.parameters("partial")

    assert point.sensor.low == 1.0
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="sensor.high"):
        _ = point.sensor.high
    with pytest.raises(ValueError, match="sensor.high"), point.edit() as draft:
        draft.sensor.low = 3.0
    assert path.read_bytes() == before


def test_leaf_reads_keep_field_normalization_and_stable_defaults_without_model_checks(
    entry: ResultEntry, notebook_kind: str
) -> None:
    entry.parameters().add_component(
        "sensor", kind=notebook_kind, gain=1.0, title="seed"
    )
    entry.new_point("defaults")
    path = entry.result_path / "points" / "defaults" / "parameters.yaml"
    raw = YAML(typ="safe").load(path)
    raw["components"]["sensor"]["gain"] = ["bad sibling"]
    raw["components"]["sensor"]["title"] = "  Mixed CASE  "
    del raw["components"]["sensor"]["token"]
    write_yaml(path, raw)

    point = entry.parameters("defaults")

    assert point.sensor.title == "mixed case"
    first = point.sensor.token
    assert isinstance(first, str) and len(first) == 36
    assert point.sensor.token == first
    assert point.sensor.title == "mixed case"


def test_use_point_classifies_required_document_absence(
    entry: ResultEntry,
) -> None:
    missing = "parameters.yaml"
    entry.new_point("incomplete")
    (entry.result_path / "points" / "incomplete" / missing).unlink()
    with pytest.raises(FileNotFoundError) as caught:
        entry.parameters("incomplete")
    assert type(caught.value).__name__ == "MissingPointError"
    assert missing in str(caught.value)


def test_new_point_copies_complete_components_and_keeps_independent_values(
    entry: ResultEntry, entry_roots: tuple[Path, Path]
) -> None:
    entry.parameters().add_component("R1", kind="fake/sensor", rate=6000.0)
    entry.parameters().add_component(
        "Q1",
        kind="fake/drive/a",
        rate=5000.0,
        sense="R1",
        wiring={"bias_ch": 3},
        ext={"nested": {"note": "seed"}},
    )
    point = entry.new_point("stable (cold)")
    assert point.Q1.rate == 5000.0
    assert point.Q1.sense == "R1"
    assert point.description is None
    assert entry.list_points() == ["stable (cold)"]
    root = entry_roots[0] / "entry"
    source = root / "points/stable (cold)/parameters.yaml"
    document = YAML(typ="safe").load(source.read_text())
    assert document["components"]["Q1"]["kind"] == "fake/drive/a"
    assert document["components"]["Q1"]["rate"] == 5000.0
    assert document["components"]["R1"]["kind"] == "fake/sensor"
    assert document["general"]["created_at"].endswith("Z")

    entry.parameters().Q1.rate = 5100.0
    field_view(entry.parameters().Q1.wiring).bias_ch = 4
    field_view(entry.parameters().Q1.ext).nested = {"note": "new template"}
    assert point.Q1.rate == 5000.0
    assert field_view(point.Q1.wiring).bias_ch == 3
    assert field_view(field_view(point.Q1.ext).nested).note == "seed"
    point.Q1.rate = 5200.0
    field_view(point.Q1.ext).nested = {"note": "point"}
    assert entry.parameters().Q1.rate == 5100.0
    assert (
        field_view(field_view(entry.parameters().Q1.ext).nested).note == "new template"
    )
    assert entry.new_point("later").Q1.rate == 5100.0
    assert entry.parameters("stable (cold)").Q1.rate == 5200.0
    source.unlink()
    assert point.Q1.rate == 5200.0


def test_new_point_inherits_global_general_with_fresh_creation_time(
    entry: ResultEntry,
) -> None:
    with entry.parameters().edit() as draft:
        draft.set("general.created_at", "2000-01-01T00:00:00Z")
        draft.set("general.ext", {"flux_value": 0.5, "flux_unit": "mA"})
    source = entry.result_path / "parameters.yaml"
    before = source.read_bytes()

    point = entry.new_point("inherited")

    assert snapshot(point).general.ext == {"flux_value": 0.5, "flux_unit": "mA"}
    stored = YAML(typ="safe").load(
        (entry.result_path / "points/inherited/parameters.yaml").read_text()
    )

    assert stored["general"]["created_at"] > "2000-01-01T00:00:00Z"
    assert source.read_bytes() == before
    point.general.ext["flux_unit"] = "A"
    assert entry.parameters().general.ext.flux_unit == "mA"


@pytest.mark.parametrize("creation", ["inherit", "clone", "parameters_only"])
def test_new_point_copies_forward_minor_source_yaml(
    entry: ResultEntry, creation: str
) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    with entry.parameters().edit() as draft:
        draft.set_meta("Q1.rate", {"comment": "source value", "stderr": 1.0})
    if creation == "clone":
        entry.new_point("source")
    source = entry.result_path / (
        "points/source/parameters.yaml" if creation == "clone" else "parameters.yaml"
    )
    document = YAML(typ="rt").load(source.read_text())
    document["format_version"] = "2.1"
    document["general"]["created_at"] = "2000-01-01T00:00:00Z"
    document["general"]["description"] = "published source"
    document["general"]["ext"] = {"flux_unit": "mA"}
    document["general"]["future_general"] = {"calibration": [1, None, "opaque"]}
    document["future_container"] = {"owner": "future caller", "enabled": True}
    write_yaml(source, document)
    before = source.read_bytes()

    if creation == "parameters_only":
        entry.new_point("copy", mode="empty")
        point = entry.initialize_point_parameters("copy")
    else:
        point = entry.new_point(
            "copy",
            mode="clone" if creation == "clone" else "inherit",
            clone_from="source" if creation == "clone" else None,
        )

    stored = YAML(typ="safe").load(
        (entry.result_path / "points/copy/parameters.yaml").read_text()
    )
    assert stored["general"]["created_at"] > "2000-01-01T00:00:00Z"
    stored["general"]["created_at"] = document["general"]["created_at"]
    assert stored == document
    assert point.Q1.rate == 5000.0
    assert point.meta("Q1.rate") == {"comment": "source value", "stderr": 1.0}
    assert source.read_bytes() == before


def test_seed_accepts_omitted_components_without_rewriting_global(
    entry: ResultEntry, entry_roots: tuple[Path, Path]
) -> None:
    results, database = entry_roots
    source = results / "entry/parameters.yaml"
    template = YAML(typ="rt").load(source.read_text())
    template.pop("components")
    write_yaml(source, template)
    before = source.read_bytes()

    reopened = ResultEntry.open("entry", result_root=results, database_root=database)
    reopened.parameters().refresh()
    point = reopened.new_point("empty")

    assert point.description is None
    assert reopened.parameters("empty").description is None
    assert reopened.list_points() == ["empty"]
    point_root = results / "entry/points/empty"
    stored = YAML(typ="safe").load((point_root / "parameters.yaml").read_text())
    assert stored["components"] == {}
    module = YAML(typ="safe").load((point_root / "library.yaml").read_text())
    assert module["format"] == "zcu.module-library"
    assert module["format_version"] == "2.1"
    assert source.read_bytes() == before


def test_list_points_sorts_parameter_documents_without_requiring_library(
    entry: ResultEntry, entry_roots: tuple[Path, Path]
) -> None:
    entry.new_point("z (cold)")
    entry.new_point("a (warm)")
    partial = entry_roots[0] / "entry/points/partial"
    partial.mkdir()
    (partial / "parameters.yaml").touch()
    assert entry.list_points() == ["a (warm)", "partial", "z (cold)"]
    with pytest.raises(ValueError, match="parameters.yaml"):
        entry.parameters("partial")
    assert entry.list_points() == ["a (warm)", "partial", "z (cold)"]


@pytest.mark.parametrize("label", ["", ".", "..", "../outside", "nested/point", "x\\y"])
@pytest.mark.parametrize("operation", ["new_point", "use_point"])
def test_point_labels_reject_unsafe_path_segments(
    entry: ResultEntry, label: str, operation: Literal["new_point", "use_point"]
) -> None:
    create_or_open = entry.new_point if operation == "new_point" else entry.parameters
    with pytest.raises(ValueError, match="single path component"):
        create_or_open(label)
    assert entry.list_points() == []


@pytest.mark.parametrize("target", ["global", "point"])
def test_add_component_requires_complete_values_and_runs_original_model(
    entry: ResultEntry, entry_roots: tuple[Path, Path], notebook_kind: str, target: str
) -> None:
    view = entry.parameters() if target == "global" else entry.new_point("a")
    source = (
        entry_roots[0]
        / "entry"
        / ("parameters.yaml" if target == "global" else "points/a/parameters.yaml")
    )
    before = source.read_bytes()
    with pytest.raises(ValidationError, match="gain"):
        view.add_component("C1", kind=notebook_kind, title=" Title ")
    with pytest.raises(ValidationError, match="greater than"):
        view.add_component("C1", kind=notebook_kind, gain=-1.0, title=" Title ")
    assert source.read_bytes() == before
    view.add_component("C1", kind=notebook_kind, gain=1.0, title=" Title ")
    assert view.C1.gain == 1.0
    assert view.C1.title == "title"
    timing = field_view(view.C1.timing)
    assert timing.width == 2.0
    assert timing.note == "factory"
    with pytest.raises(ValueError, match="already exists"):
        view.add_component("C1", kind=notebook_kind, gain=2.0, title="other")
    with view.edit() as draft:
        draft.set("C1.timing.width", 3.0)
    assert timing.width == 3.0
    assert timing.note == "factory"
    stored = YAML(typ="safe").load(source.read_text())
    assert stored["components"]["C1"]["timing"]["width"] == 3.0


def test_staged_edits_keep_previously_read_parameter_defaults(
    entry: ResultEntry, notebook_kind: str
) -> None:
    point = entry.new_point("a")
    point.add_component("C1", kind=notebook_kind, gain=1.0, title="title")
    source = source_path(point)
    yaml = YAML(typ="rt")
    document = yaml.load(source.read_text())
    del document["components"]["C1"]["token"]
    with source.open("w") as stream:
        yaml.dump(document, stream)
    parameters = entry.documents("a").parameters
    token = parameters.C1.token

    parameters.description = "pending description"
    assert parameters.C1.token == token
    assert parameters.C1.token == token
    parameters.C1.gain = 2.0
    assert parameters.C1.token == token


@pytest.mark.parametrize("stored_defaults", [True, False])
@pytest.mark.parametrize("parameters_only", [False, True])
def test_seed_keeps_generated_default_values_across_independent_edits_and_reload(
    entry: ResultEntry,
    notebook_kind: str,
    entry_roots: tuple[Path, Path],
    stored_defaults: bool,
    parameters_only: bool,
) -> None:
    entry.parameters().add_component(
        "C1", kind=notebook_kind, gain=1.0, title="template"
    )
    if not stored_defaults:
        source = entry_roots[0] / "entry/parameters.yaml"
        template = YAML(typ="rt").load(source.read_text())
        template["components"]["C1"].pop("token")
        template["components"]["C1"].pop("timing")
        write_yaml(source, template)
    if parameters_only:
        entry.new_point("a", mode="empty")
        point = entry.initialize_point_parameters("a")
    else:
        point = entry.new_point("a")
    token = point.C1.token
    assert token == entry.parameters().C1.token
    entry.parameters().C1.title = "new template"
    point.C1.gain = 2.0
    point.refresh()
    assert point.C1.token == token
    assert point.C1.title == "template"
    assert entry.parameters().C1.gain == 1.0
    assert entry.parameters("a").C1.token == token
    cloned = entry.new_point("b", mode="clone", clone_from=point)
    assert cloned.C1.token == token
    assert field_view(cloned.C1.timing).width == field_view(point.C1.timing).width
    assert field_view(cloned.C1.timing).note == field_view(point.C1.timing).note
    cloned.C1.gain = 3.0
    cloned.refresh()
    assert cloned.C1.token == token
    assert point.C1.gain == 2.0


def test_point_add_component_only_changes_its_own_document(
    entry: ResultEntry, entry_roots: tuple[Path, Path]
) -> None:
    point = entry.new_point("a")
    entry.parameters().add_component("R1", kind="fake/sensor")
    source = entry_roots[0] / "entry/points/a/parameters.yaml"
    global_source = entry_roots[0] / "entry/parameters.yaml"
    before = global_source.read_bytes()
    point.add_component("Q1", kind="fake/drive/a", sense="R1", rate=5000.0)
    assert YAML(typ="safe").load(source)["components"]["Q1"]["sense"] == "R1"
    assert global_source.read_bytes() == before
    assert point.Q1.sense == "R1"
    assert entry.parameters("a").Q1.rate == 5000.0
    with pytest.raises(AttributeError):
        _ = entry.parameters().Q1


def test_point_edit_only_changes_its_document(
    entry: ResultEntry, entry_roots: tuple[Path, Path]
) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    point = entry.new_point("a")
    global_source = entry_roots[0] / "entry/parameters.yaml"
    before = global_source.read_bytes()
    with point.edit() as draft:
        draft.Q1.rate = 5100.0
        draft.Q1.duration = 12.0
        draft.description = "point note"
    assert point.Q1.rate == 5100.0
    assert point.Q1.duration == 12.0
    assert entry.parameters().Q1.rate == 5000.0
    assert point.description == "point note"
    assert entry.parameters().description is None
    assert global_source.read_bytes() == before
    results, database = entry_roots
    reloaded = ResultEntry.open("entry", result_root=results, database_root=database)
    assert reloaded.parameters("a").Q1.duration == 12.0
    stored = YAML(typ="safe").load(
        (results / "entry/points/a/parameters.yaml").read_text()
    )
    assert stored["components"]["Q1"]["rate"] == 5100.0
    assert stored["components"]["Q1"]["duration"] == 12.0


@pytest.mark.parametrize("operation", ["refresh", "use_point"])
def test_point_reload_uses_only_its_file_and_keeps_snapshot_on_failure(
    entry: ResultEntry, entry_roots: tuple[Path, Path], operation: str
) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    point = entry.new_point("a")
    results, database = entry_roots
    other = ResultEntry.open("entry", result_root=results, database_root=database)
    other.parameters("a").Q1.rate = 5100.0
    assert point.Q1.rate == 5000.0
    root = results / "entry"
    (root / "parameters.yaml").write_text("invalid: [", encoding="utf-8")
    if operation == "refresh":
        assert point.refresh() is True
    else:
        point = entry.parameters("a")
    assert point.Q1.rate == 5100.0
    assert entry.parameters().Q1.rate == 5000.0
    point.Q1.duration = 12.0
    assert point.Q1.duration == 12.0
    source = root / "points/a/parameters.yaml"
    stored = YAML(typ="rt").load(source.read_text())
    stored["components"]["Q1"]["rate"] = "invalid"
    write_yaml(source, stored)
    before = source.read_bytes()
    if operation == "refresh":
        assert point.refresh() is True
    else:
        point = entry.parameters("a")
    assert point.Q1.duration == 12.0
    with pytest.raises(ValueError, match="rate"):
        _ = point.Q1.rate
    with pytest.raises(ValueError, match="rate"):
        point.Q1.duration = 13.0
    assert source.read_bytes() == before


def test_point_edit_rejects_invalid_reload_before_exposing_draft(
    entry: ResultEntry, entry_roots: tuple[Path, Path], range_kind: str
) -> None:
    entry.parameters().add_component("R1", kind=range_kind, low=1.0, high=2.0)
    point = entry.new_point("a")
    point_source = entry_roots[0] / "entry/points/a/parameters.yaml"
    stored = YAML(typ="rt").load(point_source.read_text())
    stored["components"]["R1"].pop("low")
    write_yaml(point_source, stored)
    before = point_source.read_bytes()
    entered: list[bool] = []
    with pytest.raises(ValidationError, match="R1.low"), point.edit():
        entered.append(True)
    assert entered == []
    assert point.R1.low == 1.0
    assert point.R1.high == 2.0
    assert point_source.read_bytes() == before


@pytest.mark.parametrize("operation", ["use", "refresh", "edit"])
def test_point_unknown_kind_reports_own_source_without_publishing(
    entry: ResultEntry,
    working_point: ParameterView,
    entry_roots: tuple[Path, Path],
    operation: str,
) -> None:
    source = entry_roots[0] / "entry/points/a/parameters.yaml"
    global_source = entry_roots[0] / "entry/parameters.yaml"
    stored = YAML(typ="rt").load(source.read_text())
    stored["components"]["Q1"]["kind"] = "missing/point-kind"
    write_yaml(source, stored)
    before = source.read_bytes()
    global_before = global_source.read_bytes()
    entered: list[bool] = []

    if operation == "edit":
        with pytest.raises(UnknownKindError) as error, working_point.edit():
            entered.append(True)
    else:
        reload_point = (
            working_point.refresh
            if operation == "refresh"
            else lambda: entry.parameters("a")
        )
        loaded = entry.parameters("a") if operation == "use" else working_point
        if operation == "refresh":
            reload_point()
        with pytest.raises(UnknownKindError) as error:
            _ = loaded.Q1.rate

    assert error.value.source == source
    assert error.value.component == "Q1"
    assert error.value.kind == "missing/point-kind"
    assert str(source) in str(error.value)
    assert str(global_source) not in str(error.value)
    assert entered == []
    if operation != "refresh":
        assert working_point.Q1.rate == 5000.0
        assert working_point.Q1.duration == 12.0
    with pytest.raises(UnknownKindError), working_point.edit():
        entered.append(True)
    assert entered == []
    assert source.read_bytes() == before
    assert global_source.read_bytes() == global_before


@pytest.mark.parametrize("operation", ["use", "refresh", "edit"])
def test_point_invalid_component_name_reports_own_source_without_publishing(
    entry: ResultEntry,
    working_point: ParameterView,
    entry_roots: tuple[Path, Path],
    operation: str,
) -> None:
    source = entry_roots[0] / "entry/points/a/parameters.yaml"
    global_source = entry_roots[0] / "entry/parameters.yaml"
    stored = YAML(typ="rt").load(source.read_text())
    stored["components"]["edit"] = stored["components"].pop("Q1")
    write_yaml(source, stored)
    before = source.read_bytes()
    global_before = global_source.read_bytes()
    entered: list[bool] = []

    if operation == "edit":
        with pytest.raises(ValueError, match="edit") as error, working_point.edit():
            entered.append(True)
    else:
        reload_point = (
            working_point.refresh
            if operation == "refresh"
            else lambda: entry.parameters("a")
        )
        with pytest.raises(ValueError, match="edit") as error:
            reload_point()

    assert str(source) in str(error.value)
    assert str(global_source) not in str(error.value)
    assert entered == []
    assert working_point.Q1.rate == 5000.0
    assert working_point.Q1.duration == 12.0
    assert source.read_bytes() == before
    assert global_source.read_bytes() == global_before


def test_global_commit_does_not_validate_or_modify_existing_points(
    working_point: ParameterView, entry: ResultEntry, entry_roots: tuple[Path, Path]
) -> None:
    point_source = entry_roots[0] / "entry/points/a/parameters.yaml"
    point_source.write_text("invalid: [", encoding="utf-8")
    before = point_source.read_bytes()
    with entry.parameters().edit() as draft:
        draft.Q1.rate = 5300.0
    assert point_source.read_bytes() == before
    assert working_point.Q1.rate == 5000.0
    assert entry.new_point("b").Q1.rate == 5300.0


@pytest.mark.parametrize("source_mode", ["label", "view"])
def test_clone_copies_only_complete_point_and_module_without_reading_global(
    entry: ResultEntry, entry_roots: tuple[Path, Path], source_mode: str
) -> None:
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=5000.0)
    point = entry.new_point("source")
    with point.edit() as draft:
        draft.Q1.duration = 12.0
        draft.description = "source environment"
    root = entry_roots[0] / "entry"
    source = root / "points/source"
    (source / "library.yaml").write_text(
        "format: zcu.module-library\nformat_version: '2.0'\ncomponents: {Q1: {}}\n"
    )
    (source / "data.h5").write_bytes(b"not cloned")
    (source / "image.png").write_bytes(b"not cloned")
    (root / "parameters.yaml").write_text("invalid: [", encoding="utf-8")
    source_arg = "source" if source_mode == "label" else point
    cloned = entry.new_point("target", mode="clone", clone_from=source_arg)
    assert cloned.Q1.rate == 5000.0
    assert cloned.Q1.duration == 12.0
    assert cloned.description == "source environment"
    destination = root / "points/target"
    assert {path.name for path in destination.iterdir() if path.suffix != ".lock"} == {
        "parameters.yaml",
        "library.yaml",
    }
    assert (destination / "library.yaml").read_bytes() == (
        source / "library.yaml"
    ).read_bytes()
    stored = YAML(typ="safe").load((destination / "parameters.yaml").read_text())
    assert stored["components"]["Q1"]["kind"] == "fake/drive/a"
    assert stored["components"]["Q1"]["duration"] == 12.0
    before = (destination / "parameters.yaml").read_bytes()
    with pytest.raises(FileExistsError):
        entry.new_point("target", mode="clone", clone_from=source_arg)
    assert (destination / "parameters.yaml").read_bytes() == before
    assert entry.list_points() == ["source", "target"]


def test_yaml_extensions_survive_seed_clone_reload_and_keep_metadata_units(
    entry: ResultEntry, entry_roots: tuple[Path, Path]
) -> None:
    payload: YamlMap = {
        "empty-value": None,
        "slash/key": [True, "opaque", {"rate": "not a physical field"}, 1.25],
    }
    entry.parameters().add_component(
        "R1", kind="fake/sensor", ext={"blob": payload, "noise": 11.0}
    )
    point = entry.new_point("a")
    point.general.ext["_misc-key"] = payload
    payload["new"] = "caller mutation"
    blob = field_view(field_view(point.R1.ext).blob)
    assert blob["empty-value"] is None
    expected = [True, "opaque", {"rate": "not a physical field"}, 1.25]
    assert blob["slash/key"] == expected
    general_blob = field_view(point.general.ext["_misc-key"])
    assert general_blob["empty-value"] is None
    assert general_blob["slash/key"] == expected
    with pytest.raises(KeyError):
        _ = blob["new"]
    with point.edit() as draft:
        draft.set("R1.ext.noise", 12.0)
        draft.set_meta("R1.ext.noise", {"stderr": 2.0})
    clone = entry.new_point("b", mode="clone", clone_from="a")
    field_view(clone.R1.ext).blob = {"independent": False}
    clone.general.ext["_misc-key"] = None
    reopened = ResultEntry.open(
        "entry", result_root=entry_roots[0], database_root=entry_roots[1]
    )
    original = reopened.parameters("a")
    copied = reopened.parameters("b")
    assert field_view(field_view(original.R1.ext).blob)["slash/key"] == expected
    assert field_view(original.general.ext["_misc-key"])["slash/key"] == expected
    assert field_view(field_view(copied.R1.ext).blob).independent is False
    assert copied.general.ext["_misc-key"] is None
    assert copied.meta("R1.ext.noise") == {"stderr": 2.0}
    field_view(copied.R1.ext).noise = 13.0
    assert copied.meta("R1.ext.noise") == {"stderr": 2.0}
    assert field_view(entry.parameters().R1.ext).noise == 11.0


def test_clone_copy_failure_cleans_new_directory_and_keeps_source(
    working_point: ParameterView,
    entry: ResultEntry,
    entry_roots: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = entry_roots[0] / "entry"
    source = root / "points/a"
    before = {
        name: (source / name).read_bytes()
        for name in ("parameters.yaml", "library.yaml")
    }
    copyfile = shutil.copyfile

    def block_library_destination(
        source: str | Path, target: str | Path, *, follow_symlinks: bool = True
    ) -> str | Path:
        copied = copyfile(source, target, follow_symlinks=follow_symlinks)
        if Path(target) == root / "points/b/parameters.yaml":
            # The point now exists; make the subsequent library write fail on disk.
            (root / "points/b/library.yaml").mkdir()
        return copied

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", block_library_destination)
        with pytest.raises(OSError, match="library") as failure:
            entry.new_point("b", mode="clone", clone_from=working_point)
        assert failure.value.filename == str(root / "points/b/library.yaml")
    assert not (root / "points/b").exists()
    assert entry.list_points() == ["a"]
    assert {name: (source / name).read_bytes() for name in before} == before
    assert working_point.Q1.duration == 12.0
    assert entry.new_point("b", mode="clone", clone_from="a").Q1.duration == 12.0


def test_independent_handles_merge_different_leaves_in_one_point(
    working_point: ParameterView, entry_roots: tuple[Path, Path]
) -> None:
    results, database = entry_roots
    other = ResultEntry.open("entry", result_root=results, database_root=database)
    with working_point.edit() as draft:
        draft.Q1.rate = 5100.0
        other.parameters("a").Q1.duration = 14.0
    assert working_point.Q1.rate == 5100.0
    assert working_point.Q1.duration == 14.0
    reopened = ResultEntry.open(
        "entry", result_root=results, database_root=database
    ).parameters("a")
    assert reopened.Q1.rate == 5100.0
    assert reopened.Q1.duration == 14.0


@pytest.mark.parametrize("conflict", ["rate", "duration"])
def test_same_leaf_conflict_rejects_whole_point_transaction(
    working_point: ParameterView, entry_roots: tuple[Path, Path], conflict: str
) -> None:
    results, database = entry_roots
    other = ResultEntry.open(
        "entry", result_root=results, database_root=database
    ).parameters("a")
    source = results / "entry/points/a/parameters.yaml"
    with ExitStack() as transaction:
        draft = transaction.enter_context(working_point.edit())
        draft.Q1.rate = 5100.0
        draft.Q1.duration = 13.0
        if conflict == "rate":
            other.Q1.rate = 5200.0
        else:
            other.Q1.duration = 14.0
        before = source.read_bytes()
        with pytest.raises(ConflictError) as error:
            transaction.close()
    assert error.value.source == source
    assert source.read_bytes() == before
    assert working_point.Q1.rate == 5000.0
    assert working_point.Q1.duration == 12.0
    working_point.refresh()
    assert working_point.Q1.rate == (5200.0 if conflict == "rate" else 5000.0)
    assert working_point.Q1.duration == (12.0 if conflict == "rate" else 14.0)


@pytest.mark.parametrize("clone_from", [None, "source"])
@pytest.mark.parametrize("description", [None, "", "explicit description"])
def test_point_description_is_set_within_create_and_preserves_source(
    entry: ResultEntry,
    clone_from: str | None,
    description: str | None,
) -> None:
    entry.parameters().description = "global description"
    source = entry.new_point("source")
    source.description = "source description"
    created = entry.new_point(
        "destination",
        mode="inherit" if clone_from is None else "clone",
        clone_from=clone_from,
        description=description,
    )
    expected = (
        description
        if description is not None
        else ("source description" if clone_from is not None else "global description")
    )
    assert snapshot(created).general.description == expected
    assert snapshot(entry.parameters("destination")).general.description == expected
    assert entry.parameters("source").description == "source description"
