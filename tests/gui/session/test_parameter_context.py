"""Fixed parameter projection, role capture and read capability contracts."""

from collections.abc import Generator
from pathlib import Path
from typing import Literal, Self

import pytest
from pydantic import Field, field_validator, model_validator
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.format_version import YamlValue
from zcu_tools.gui.expected_error import ExpectedErrorCategory, InvalidInputError
from zcu_tools.gui.session.context_types import (
    ContextSourceFault,
    ContextSourceUnavailableError,
    DocumentSetRef,
)
from zcu_tools.gui.session.parameter_capture import (
    capture_parameters,
    restore_parameters,
)
from zcu_tools.gui.session.types import DocumentSetCapture
from zcu_tools.resources.context.library import (
    LibraryContent,
    LibrarySnapshot,
    ModuleLibraryDocument,
)
from zcu_tools.resources.document_store import DocumentValue
from zcu_tools.resources.entry import (
    ComponentSchema,
    RoleResolutionError,
    component_registry,
)
from zcu_tools.resources.entry.alias_table import AliasTable
from zcu_tools.resources.entry.schema import (
    ParameterContent,
    ParameterDocument,
    ParameterGeneral,
)


class CaptureDrive(ComponentSchema):
    rate: float
    sense: str
    module: dict[str, str | None]


class CaptureSensor(ComponentSchema):
    rate: float


@pytest.mark.parametrize("entrypoint", ["resolve_path", "lookup", "lookup_point"])
@pytest.mark.parametrize("path", ["$_bad", "$a."])
def test_capture_translates_malformed_alias_paths(
    source: tuple[ParameterDocument, LibrarySnapshot], entrypoint: str, path: str
) -> None:
    document, library = source
    capture = DocumentSetCapture(point=document, library=library, target=None)
    read = {
        "resolve_path": capture.resolve_path,
        "lookup": capture.lookup,
        "lookup_point": capture.lookup_point,
    }[entrypoint]

    with pytest.raises(InvalidInputError) as error:
        read(path)

    assert error.value.reason_code == "alias_invalid"


def test_component_projection_enforces_cross_field_checks_without_blocking_leaf_reads(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    class Bounded(ComponentSchema):
        low: float
        high: float

        @model_validator(mode="after")
        def bounds(self) -> Self:
            if self.low > self.high:
                raise ValueError("low exceeds high")
            return self

    component_registry.register("capture/bounded", Bounded)
    try:
        parameters = DocumentSetCapture(
            point=ParameterContent(
                {
                    "components": {
                        "pair": {"kind": "capture/bounded", "low": 3.0, "high": 2.0},
                        "unused": ["bad component"],
                    }
                }
            ),
            library=source[1],
            target=None,
        )
        assert parameters.value("pair.low") == 3.0
        with pytest.raises(ValueError, match="(?s)pair.*low exceeds high"):
            parameters.component("pair")
    finally:
        component_registry.unregister("capture/bounded")


@pytest.fixture
def source() -> Generator[tuple[ParameterDocument, LibrarySnapshot]]:
    before = component_registry.kinds()
    component_registry.register("capture/drive", CaptureDrive)
    component_registry.register("capture/sensor", CaptureSensor)
    try:
        # No backing point file exists; every read must use the capture.
        document = ParameterDocument(
            format="zcu.parameter-container",
            format_version="2.0",
            schema_version=1,
            general=ParameterGeneral(
                created_at="2026-10-09T00:00:00Z",
                ext={"nullable": None, "nested": {"number": 2.0}},
            ),
        )
        for name, rate, sense in (("Q1", 4300.0, "R1"), ("Q2", 5100.0, "R2")):
            document.components[name] = CaptureDrive(
                kind="capture/drive",
                rate=rate,
                sense=sense,
                module={
                    "x180": "$capture_driver.pi",
                    "empty": None,
                    "dangling": "Q1.missing",
                },
            )
        for name in ("R1", "R2"):
            document.components[name] = CaptureSensor(
                kind="capture/sensor", rate=6500.0
            )
        library = LibrarySnapshot(
            ModuleLibraryDocument(
                format="zcu.module-library",
                format_version="3.0",
                components={
                    "Q1": {
                        "pi": PulseSpec(
                            ch=0,
                            nqz=1,
                            freq=100.0,
                            gain=0.25,
                            waveform="Q1.base",
                        ),
                        "base": ConstWaveformCfg(length=0.05),
                    }
                },
            )
        )
        yield document, library
    finally:
        component_registry.unregister("capture/sensor")
        component_registry.unregister("capture/drive")
        assert component_registry.kinds() == before


def capture(
    source: tuple[ParameterDocument, LibrarySnapshot],
    *,
    faults: tuple[ContextSourceFault, ...] = (),
) -> DocumentSetCapture:
    point, library = source
    return DocumentSetCapture(
        point=point,
        library=library,
        target=DocumentSetRef(entry_name="entry", point="working"),
        source_faults=faults,
    )


def test_empty_analysis_environment_has_no_persistent_identity_or_metadata() -> None:
    context = DocumentSetCapture.empty()
    assert context.target is None
    assert context.storage is None
    assert context.document().general is None
    assert context.document().metadata == {}
    assert context.document().components == {}
    assert context.lookup("general.created_at") == DocumentValue(False, None)
    assert context.library.module_keys() == ()
    assert context.aliases == {}


def test_parameter_snapshot_round_trip_keeps_content_library_and_authored_aliases(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    from pydantic import TypeAdapter

    original = capture(source).bind_aliases({"drive": "Q1", "sensor": "$drive.sense"})
    snapshot = capture_parameters(original)
    codec = TypeAdapter(type(snapshot))
    encoded = codec.dump_json(snapshot)
    source[0].components.clear()
    restored = restore_parameters(codec.validate_json(encoded))
    assert restored.target is None
    assert restored.storage is None
    assert restored.value("$drive.rate") == 4300.0
    assert restored.value("$sensor.rate") == 6500.0
    assert restored.library.value("Q1.pi.gain") == 0.25
    assert restored.aliases == original.aliases
    assert restored.alias_names() == original.alias_names()
    assert restored.document().metadata == original.document().metadata


def test_snapshot_preserves_consumed_factory_defaults_without_validating_unused_fields(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    from itertools import count

    from zcu_tools.experiment.metadata import ParameterSnapshot

    sequence = count(1)

    class Notebook(ComponentSchema):
        title: str
        token: str = Field(default_factory=lambda: f"capture-{next(sequence)}")
        bad: float

        @field_validator("title", mode="before")
        @classmethod
        def strip_title(cls, value: object) -> object:
            return value.strip().lower() if isinstance(value, str) else value

    component_registry.register("capture/notebook", Notebook)
    try:
        original = DocumentSetCapture(
            point=ParameterContent(
                {
                    "components": {
                        "note": {
                            "kind": "capture/notebook",
                            "title": "  SAVED  ",
                            "bad": [],
                        }
                    }
                }
            ),
            library=source[1],
            target=None,
        )
        assert original.value("note.token") == "capture-1"
        assert original.value("note.title") == "saved"
        encoded = capture_parameters(original).model_dump_json()
        restored = restore_parameters(ParameterSnapshot.model_validate_json(encoded))
        assert restored.value("note.token") == "capture-1"
        assert restored.value("note.token") == "capture-1"
        assert restored.value("note.title") == "saved"
        with pytest.raises(ValueError, match="note.bad"):
            restored.value("note.bad")
        with pytest.raises(ValueError, match="note"):
            restored.component("note")
    finally:
        component_registry.unregister("capture/notebook")


def test_snapshot_preserves_nested_factory_defaults_through_capture(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    from itertools import count

    from pydantic import BaseModel
    from zcu_tools.experiment.metadata import ParameterSnapshot

    sequence = count(1)

    class Nested(BaseModel):
        token: str = Field(default_factory=lambda: f"nested-{next(sequence)}")
        optional: float | None = None

    class Notebook(ComponentSchema):
        nested: Nested = Field(default_factory=Nested)

    component_registry.register("capture/nested-notebook", Notebook)
    try:
        original = DocumentSetCapture.from_content(
            point=ParameterContent(
                {"components": {"note": {"kind": "capture/nested-notebook"}}}
            ),
            library=source[1],
            aliases=None,
        )
        assert original.value("note.nested.token") == "nested-1"
        assert original.value("note.nested.token") == "nested-1"
        encoded = capture_parameters(original).model_dump_json()
        restored = restore_parameters(ParameterSnapshot.model_validate_json(encoded))
        assert restored.value("note.nested.token") == "nested-1"
        assert restored.component("note").model_dump()["nested"] == {
            "token": "nested-1",
            "optional": None,
        }
    finally:
        component_registry.unregister("capture/nested-notebook")


@pytest.mark.parametrize("defect", ["missing", "different_format", "extra"])
def test_snapshot_validates_only_values_actually_read(
    source: tuple[ParameterDocument, LibrarySnapshot],
    defect: str,
) -> None:
    import json

    from pydantic import TypeAdapter

    original = capture(source).bind_aliases({"drive": "Q1"})
    snapshot = capture_parameters(original)
    codec = TypeAdapter(type(snapshot))
    data = json.loads(codec.dump_json(snapshot))
    data["point"]["components"]["unused"] = ["not a component"]
    data["point"]["components"]["Q1"]["unrelated"] = ["old format"]
    data["point"]["components"]["Q1"]["sense"] = ["wrong field type"]
    data["point"]["general"] = "unrelated old format"
    data["aliases"]["unused"] = {"not": "an alias binding"}
    if defect == "missing":
        del data["library"]
    elif defect == "different_format":
        data["library"] = ["unrelated old format"]
    else:
        data["extra"] = ["unknown block"]
        data["library"]["extra"] = {"anything": True}
        data["library"]["components"]["Q1"]["pi"]["unused"] = []
    restored = restore_parameters(codec.validate_json(json.dumps(data)))
    assert restored.value("$drive.rate") == 4300.0
    if defect == "extra":
        assert restored.library.entry_value("Q1.pi", kind="module")["gain"] == 0.25
        assert "Q1.pi" in restored.library.module_keys()
    else:
        with pytest.raises((KeyError, ValueError), match="library"):
            restored.library.module_spec("Q1.pi")
        with pytest.raises((KeyError, ValueError), match="library"):
            restored.library.module_keys()
    with pytest.raises((ValueError, InvalidInputError), match="unused|alias"):
        restored.value("$unused")
    with pytest.raises(ValueError, match="valid string"):
        restored.value("Q1.sense")


@pytest.mark.parametrize("components", [None, ["old shape"], {"unrelated": 1}])
def test_snapshot_general_reads_do_not_require_component_or_alias_sections(
    components: object,
) -> None:
    import json

    from zcu_tools.experiment.metadata import ParameterSnapshot

    data = {
        "point": {"general": {"description": "recorded"}, "components": components},
        "aliases": 42,
    }
    snapshot = ParameterSnapshot.model_validate_json(json.dumps(data))
    restored = restore_parameters(snapshot)
    assert restored.value("general.description") == "recorded"
    with pytest.raises(ValueError, match="alias"):
        restored.value("$unused")


def test_point_capture_is_detached_and_preserves_target(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    context = capture(source)
    source[0].general.ext.clear()
    copied = context.document()
    copied.components.clear()
    assert context.value("Q1.rate") == 4300.0
    assert context.value("general.ext.nested.number") == 2.0
    assert context.target == DocumentSetRef(entry_name="entry", point="working")
    assert context.source_faults == ()


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("general.ext.nullable", DocumentValue(True, None)),
        ("general.ext.absent", DocumentValue(False, None)),
        ("Q1.rate", DocumentValue(True, 4300.0)),
        ("Q1.absent", DocumentValue(False, None)),
        ("general.ext.nested.number", DocumentValue(True, 2.0)),
    ],
)
def test_point_lookup_preserves_absent_null_and_values(
    source: tuple[ParameterDocument, LibrarySnapshot],
    path: str,
    expected: DocumentValue,
) -> None:
    context = capture(source)
    assert context.lookup_point(path) == expected
    assert context.lookup(path) == expected
    if expected.present:
        assert context.value(path) == expected.value
    else:
        with pytest.raises(AttributeError):
            context.value(path)


@pytest.mark.parametrize(
    "path",
    [
        "Q1.module",
        "Q1.module.x180.gain",
    ],
)
def test_point_query_rejects_the_module_slot_namespace(
    source: tuple[ParameterDocument, LibrarySnapshot], path: str
) -> None:
    with pytest.raises(InvalidInputError) as error:
        capture(source).lookup_point(path)
    assert error.value.category == ExpectedErrorCategory.INVALID_INPUT
    assert error.value.reason_code == "parameter_path_not_readable"
    assert path in str(error.value)


@pytest.mark.parametrize(
    "path", ["", "Q1..rate", "missing.rate", "capture_driver.rate"]
)
def test_invalid_or_unknown_paths_do_not_become_missing(
    source: tuple[ParameterDocument, LibrarySnapshot], path: str
) -> None:
    with pytest.raises((ValueError, RoleResolutionError)):
        capture(source).lookup_point(path)


def test_library_and_slot_reads_use_same_fixed_alias_table(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    context = capture(source).bind_aliases({"capture_driver": "Q1"})
    assert context.library_key("$capture_driver.pi") == "Q1.pi"
    assert context.library_key("$capture_driver.module.x180") == "Q1.pi"
    assert context.value("$capture_driver.module.x180") == "$capture_driver.pi"
    assert context.value("$capture_driver.module.x180.gain") == 0.25
    assert context.lookup("Q1.module.x180.mixer_freq") == DocumentValue(True, None)
    assert context.value("Q1.module.x180.waveform.length") == 0.05
    # A library key names an entry; expressions read entries only through a slot.
    for path in ("Q1.pi.gain", "$capture_driver.pi.gain", "Q1.pi"):
        assert context.lookup(path) == DocumentValue(False, None)
        assert context.lookup_point(path) == DocumentValue(False, None)
    for path in (
        "Q1.module.empty.gain",
        "Q1.module.missing.gain",
        "Q1.module.dangling.gain",
    ):
        with pytest.raises(AttributeError):
            context.lookup(path)


def test_general_fields_named_like_library_partitions_remain_point_reads(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    source[0].general.ext["pulses"] = {"pi": 3.0}
    assert capture(source).lookup_point("general.ext.pulses.pi") == DocumentValue(
        True, 3.0
    )


def test_direct_library_roots_do_not_require_an_existing_entry(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    assert capture(source).library_key("Q1.future") == "Q1.future"


def test_nested_library_failure_is_not_reported_as_missing(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    point, library = source
    broken = library.replaced_module(
        "Q1.pi",
        PulseSpec(ch=0, nqz=1, freq=100.0, gain=0.25, waveform="Q1.missing"),
    )
    with pytest.raises((KeyError, ValueError)):
        capture((point, broken)).lookup("Q1.module.x180.gain")


def test_point_consumers_ignore_unused_library_source_fault(
    source: tuple[ParameterDocument, LibrarySnapshot], tmp_path: Path
) -> None:
    fault = ContextSourceFault(
        "module_cfg", tmp_path / "library.yaml", "OSError", "unreadable"
    )
    context = capture(source, faults=(fault,))

    assert context.value("Q1.rate") == 4300.0
    assert context.lookup_point("Q1.rate") == DocumentValue(True, 4300.0)
    assert context.component("Q1") == source[0].components["Q1"]
    assert context.document() == source[0]
    assert context.whole_document() == source[0]
    aliased = context.bind_aliases({"driver": "Q1"})
    assert aliased.value("$driver.rate") == 4300.0
    assert aliased.alias_names() == {"driver": "Q1"}
    assert aliased.source_faults == (fault,)
    with pytest.raises(ContextSourceUnavailableError) as error:
        _ = context.library
    assert error.value.faults == (fault,)


@pytest.mark.parametrize("method", ["lookup", "library_key", "has_library_key"])
def test_library_consumers_report_their_own_source_fault(
    source: tuple[ParameterDocument, LibrarySnapshot], tmp_path: Path, method: str
) -> None:
    fault = ContextSourceFault(
        "module_cfg", tmp_path / "library.yaml", "OSError", "unreadable"
    )
    context = capture(source, faults=(fault,)).bind_aliases({"capture_driver": "Q1"})

    path = "Q1.module.x180.freq" if method == "lookup" else "Q1.pi"
    with pytest.raises(ContextSourceUnavailableError) as error:
        getattr(context, method)(path)
    assert error.value.faults == (fault,)
    assert context.value("Q1.rate") == 4300.0


def test_parameter_capture_rejects_global_diagnostics(
    source: tuple[ParameterDocument, LibrarySnapshot],
    tmp_path: Path,
) -> None:
    fault = ContextSourceFault(
        "global", tmp_path / "parameters.yaml", "OSError", "unreadable"
    )
    with pytest.raises(ValueError, match="point/module_cfg"):
        capture(source, faults=(fault,))


def read_projection(context: DocumentSetCapture, method: str) -> None:
    """Exercise one public getter without reaching inside the captured source."""
    if method == "document":
        context.document()
    elif method == "whole_document":
        context.whole_document()
    elif method == "component":
        context.component("Q1")
    else:
        getattr(context, method)("Q1.rate")


@pytest.mark.parametrize("document", ["point", "module_cfg"])
def test_library_capture_checks_only_its_source_fault(
    source: tuple[ParameterDocument, LibrarySnapshot],
    tmp_path: Path,
    document: Literal["point", "module_cfg"],
) -> None:
    fault = ContextSourceFault(
        document, tmp_path / f"{document}.yaml", "OSError", "unreadable"
    )
    broken = capture(source, faults=(fault,))
    assert broken.source_faults == (fault,)
    if document == "module_cfg":
        with pytest.raises(ContextSourceUnavailableError) as error:
            _ = broken.library
        assert error.value.faults == (fault,)
    else:
        assert broken.library.entry_value("Q1.pi", kind="module")["freq"] == 100.0


@pytest.mark.parametrize(
    "method",
    [
        "document",
        "whole_document",
        "component",
        "resolve_path",
        "library_key",
        "lookup",
        "lookup_point",
        "value",
    ],
)
def test_fault_capture_refuses_data_but_keeps_diagnostics(
    source: tuple[ParameterDocument, LibrarySnapshot], tmp_path: Path, method: str
) -> None:
    fault = ContextSourceFault(
        "point", tmp_path / "parameters.yaml", "OSError", "unreadable"
    )
    healthy = capture(source)
    broken = capture(source, faults=(fault,))
    assert broken.target == healthy.target
    assert broken.source_faults == (fault,)
    with pytest.raises(ContextSourceUnavailableError) as error:
        read_projection(broken, method)
    assert error.value.reason_code == "source_unavailable"
    assert error.value.faults == (fault,)
    assert healthy.value("Q1.rate") == 4300.0


def test_authored_alias_reads_keep_the_fixed_point_and_distinct_concrete_namespace(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    point, _library = source
    point.components["capture_driver"] = point.components["Q2"].model_copy(deep=True)
    table = AliasTable(
        {"capture_driver": "Q1", "capture_sensor": "$capture_driver.sense"}
    )
    context = capture(source).bind_aliases(table.aliases)
    assert context.value("$capture_driver.rate") == 4300.0
    assert context.resolve_path("$capture_sensor.rate") == "R1.rate"
    assert context.value("capture_driver.rate") == 5100.0
    assert context.alias_names() == {"capture_driver": "Q1", "capture_sensor": "R1"}
    table.replace({**table.aliases, "capture_driver": "Q2"})
    point.components["Q1"] = point.components["Q2"].model_copy(deep=True)
    assert context.value("$capture_driver.rate") == 4300.0
    assert context.value("$capture_sensor.rate") == 6500.0
    assert context.aliases["capture_driver"] == "Q1"


def test_authored_aliases_can_remain_unbound_until_read(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    point, _library = source
    point.components["capture_driver"] = point.components["Q1"].model_copy(deep=True)
    context = capture(source).bind_aliases(
        {"capture_driver": "", "capture_sensor": "$capture_driver.sense"},
    )
    assert context.alias_names() == {}
    assert context.value("capture_driver.rate") == 4300.0
    assert context.value("general.ext.nested.number") == 2.0
    with pytest.raises(RoleResolutionError) as caught:
        context.value("$capture_sensor.rate")
    assert caught.value.role == "capture_sensor"


def test_authored_aliases_route_library_and_point_provenance_from_one_capture(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    point, _library = source
    point.components["Q1"] = CaptureDrive(
        kind="capture/drive",
        rate=4300.0,
        sense="R1",
        module={"x180": "$capture_driver.pi"},
    )
    context = capture(source).bind_aliases({"capture_driver": "Q1"})
    assert context.library_key("$capture_driver.module.x180") == "Q1.pi"
    assert context.value("$capture_driver.module.x180.gain") == 0.25
    assert context.value("$capture_driver.module.x180.waveform.length") == 0.05
    assert context.lookup_point("$capture_driver.rate") == DocumentValue(True, 4300.0)


def test_alias_projection_preserves_authored_rows_and_uses_fixed_point(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    point, _ = source
    rows = {
        "capture_driver": "R1",
        "drive": "Q1",
        "sensor": "$drive.sense",
        "unbound": "",
        "missing": "Absent",
    }
    context = capture(source).bind_aliases(rows)
    # Mutating the supplied document cannot change this capture's resolution.
    point.components["Q1"] = point.components["Q1"].model_copy(update={"sense": "R2"})
    projection = context.resolved_aliases()
    assert [(row.alias, row.value, row.resolved) for row in projection] == [
        ("capture_driver", "R1", "R1"),
        ("drive", "Q1", "Q1"),
        ("sensor", "$drive.sense", "R1"),
        ("unbound", "", None),
        ("missing", "Absent", "Absent"),
    ]
    assert [row.error for row in projection[:3]] == [None, None, None]
    assert "$unbound" in str(projection[3].error)
    assert "not bound" in str(projection[3].error)
    assert projection[4].error is None
    assert context.aliases == rows


def test_alias_projection_source_fault_fails_the_whole_read(
    source: tuple[ParameterDocument, LibrarySnapshot],
    tmp_path: Path,
) -> None:
    fault = ContextSourceFault(
        "point", tmp_path / "parameters.yaml", "OSError", "source fault"
    )
    context = capture(source, faults=(fault,)).bind_aliases({"drive": "Q1"})
    with pytest.raises(ContextSourceUnavailableError):
        context.resolved_aliases()


@pytest.mark.parametrize("restored", [False, True], ids=["run", "load"])
@pytest.mark.parametrize("role_target", ["coupler", "Q1"])
def test_library_key_keeps_bare_component_distinct_from_same_named_role(
    source: tuple[ParameterDocument, LibrarySnapshot], restored: bool, role_target: str
) -> None:
    point, library = source
    point.components["coupler"] = point.components["Q2"].model_copy(deep=True)
    context = capture((point, library)).bind_aliases({"coupler": role_target})
    if restored:
        context = restore_parameters(capture_parameters(context))
    point.components.clear()
    assert context.library_key("coupler.cz_f2") == "coupler.cz_f2"
    assert context.resolve_path("coupler.rate") == "coupler.rate"
    assert context.value("coupler.rate") == 5100.0
    assert context.library_key("$coupler.cz_f2") == f"{role_target}.cz_f2"
    assert context.value("$coupler.rate") == (
        5100.0 if role_target == "coupler" else 4300.0
    )


def raw_capture(
    source: tuple[ParameterDocument, LibrarySnapshot],
    ext: dict[str, YamlValue],
    **components: YamlValue,
) -> DocumentSetCapture:
    """Capture undecoded point content, so invalid values stay until they are read."""
    point, library = source
    root = point.model_dump(mode="python", serialize_as_any=True)
    root["general"]["ext"] = ext
    root["components"] |= components
    return DocumentSetCapture(
        point=ParameterContent(root),
        library=library,
        target=DocumentSetRef(entry_name="entry", point="working"),
    )


@pytest.mark.parametrize(
    ("path", "named"),
    [
        ((), "nonempty array"),
        (("md", "rate"), "segment 'md'"),
        ((0, "rate"), "segment 0"),
        (("target", "missing"), "segment 'missing'"),
        (("point", "", "components"), "segment ''"),
        (("point", "components", "Q9", False), "segment 'Q9'"),
        (("point", "components", "Q1", "rate", "child"), "segment 'child'"),
        (("point", "general", "ext", "list", -1), "segment -1"),
        (("point", "general", "ext", "list", 9), "segment 9"),
        (("point", "general", "ext", "list", True), "segment True"),
        (("point", "general", "ext", "list", "1"), "segment '1'"),
        (("library", "components", "Q1", "missing", "freq"), "segment 'missing'"),
    ],
)
def test_snapshot_path_error_names_the_first_unreadable_segment(
    source: tuple[ParameterDocument, LibrarySnapshot],
    path: tuple[str | int, ...],
    named: str,
) -> None:
    with pytest.raises(InvalidInputError, match=named):
        raw_capture(source, {"list": [1, 2]}).snapshot_value(path)


def test_bad_snapshot_path_is_reported_before_an_unselected_source_fault(
    source: tuple[ParameterDocument, LibrarySnapshot], tmp_path: Path
) -> None:
    fault = ContextSourceFault("point", tmp_path / "parameters.yaml", "OSError", "gone")
    with pytest.raises(InvalidInputError, match="segment 'missing'"):
        capture(source, faults=(fault,)).snapshot_value(("target", "missing"))


def test_snapshot_path_names_a_section_the_document_lacks(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    captured = DocumentSetCapture(
        point=ParameterContent({"components": {}}), library=source[1], target=None
    )
    with pytest.raises(InvalidInputError, match="segment 'general'"):
        captured.snapshot_value(("point", "general", "description"))


def test_snapshot_path_checks_only_the_value_it_selects(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    library = LibrarySnapshot.from_content(
        LibraryContent(
            {
                "format": "zcu.module-library",
                "format_version": "3.0",
                "components": {
                    "Q1": {"pi": {"type": "pulse", "freq": 100.0, "gain": "bad"}}
                },
            }
        )
    )
    bad: YamlValue = {
        "kind": "capture/drive",
        "rate": 1.0,
        "sense": 42,
        "module": {"x180": 42},
    }
    captured = raw_capture((source[0], library), {}, Q3=bad)
    drive = ("point", "components", "Q3")
    pulse = ("library", "components", "Q1", "pi")

    assert captured.snapshot_value((*drive, "rate")) == 1.0
    assert captured.snapshot_value((*pulse, "freq")) == 100.0
    for path in ((*drive, "sense"), (*drive, "module", "x180"), drive):
        with pytest.raises(ValueError, match="Q3"):
            captured.snapshot_value(path)
    for path in ((*pulse, "gain"), pulse):
        with pytest.raises(ValueError, match="valid number"):
            captured.snapshot_value(path)


def test_summary_checks_the_fields_it_shows_and_not_what_it_describes(
    source: tuple[ParameterDocument, LibrarySnapshot],
) -> None:
    class CaptureTrace(ComponentSchema):
        trace: list[float]
        scale: float

    def summarize(scale: YamlValue) -> object:
        trace: YamlValue = {"kind": "capture/trace", "trace": ["x"], "scale": scale}
        summary = raw_capture(source, {}, T1=trace).summarized_document(
            lambda value: "described" if isinstance(value, list) else value
        )
        assert isinstance(summary, dict)
        return summary["components"]["T1"]

    component_registry.register("capture/trace", CaptureTrace)
    try:
        assert summarize(2.0) == {
            "kind": "capture/trace",
            "trace": "described",
            "scale": 2.0,
        }
        with pytest.raises(ValueError, match="scale"):
            summarize("not a float")
    finally:
        component_registry.unregister("capture/trace")
