"""Concrete parameter paths and the component editor role registry."""

import pytest
from pydantic import TypeAdapter
from zcu_tools.format_version import YamlValue
from zcu_tools.resources.entry import (
    RoleRegistry,
    RoleResolutionError,
    RoleSpec,
    resolve_path,
)
from zcu_tools.resources.entry.schema import (
    ParameterContent,
    ParameterDocument,
    ParameterGeneral,
)

from .fakes import Driver, Sensor


@pytest.fixture
def document() -> ParameterDocument:
    document = ParameterDocument(
        format="zcu.parameter-container",
        format_version="2.0",
        schema_version=1,
        general=ParameterGeneral(
            created_at="2026-10-09T00:00:00Z",
        ),
    )
    document.components = {
        "R1": Sensor(kind="fake/sensor", rate=6500.0),
        "R2": Sensor(kind="fake/sensor", rate=7100.0),
        "Q1": Driver(kind="fake/drive/a", rate=4300.0, sense="R1"),
        "Q2": Driver(kind="fake/drive/a", rate=5100.0, sense="R2"),
    }
    return document


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("Q1.unknown.value", "Q1.unknown.value"),
        ("Q2", "Q2"),
        ("general.ext.temperature", "general.ext.temperature"),
        ("general", "general"),
    ],
)
def test_resolve_path_accepts_concrete_paths_without_reading_leaves(
    document: ParameterDocument, path: str, expected: str
) -> None:
    assert resolve_path(document, path) == expected


@pytest.mark.parametrize("stored", [False, True], ids=["typed", "stored"])
@pytest.mark.parametrize(
    ("path", "reserved", "namespaces"),
    [
        ("ext.value", (), ("component", "general")),
        ("pi.rate", ("pi",), ("component", "reserved")),
        ("ext.value", ("ext",), ("component", "general", "reserved")),
    ],
)
def test_resolve_path_rejects_ambiguous_namespaces(
    document: ParameterDocument,
    path: str,
    reserved: tuple[str, ...],
    namespaces: tuple[str, ...],
    stored: bool,
) -> None:
    document.components["ext"] = document.components["Q1"].model_copy(deep=True)
    document.components["pi"] = document.components["Q1"].model_copy(deep=True)
    parameters = (
        ParameterContent(TypeAdapter(YamlValue).validate_python(document.model_dump()))
        if stored
        else document
    )
    with pytest.raises(RoleResolutionError) as error:
        resolve_path(parameters, path, reserved_names=reserved)
    assert error.value.role == path.split(".")[0]
    for namespace in namespaces:
        assert namespace in error.value.reason


@pytest.mark.parametrize(
    ("path", "reserved", "reason"),
    [
        ("missing.rate", (), "Unknown"),
        ("created_at", (), "general"),
        ("sin", ("sin",), "reserved"),
    ],
)
def test_resolve_path_rejects_unavailable_namespaces(
    document: ParameterDocument,
    path: str,
    reserved: tuple[str, ...],
    reason: str,
) -> None:
    with pytest.raises(RoleResolutionError) as error:
        resolve_path(document, path, reserved_names=reserved)
    assert error.value.role == path.split(".")[0]
    assert reason in error.value.reason


@pytest.mark.parametrize("path", ["", ".driver", "driver.", "driver..rate"])
def test_resolve_path_rejects_empty_paths_or_segments(
    document: ParameterDocument, path: str
) -> None:
    with pytest.raises(ValueError, match="nonempty dotted path"):
        resolve_path(document, path)


def test_registry_lifecycle_allows_explicit_replacement() -> None:
    registry = RoleRegistry()
    original = RoleSpec("fake/drive/*")
    registry.register("drive", original)
    assert registry.get("drive") == original
    with pytest.raises(ValueError, match="already registered"):
        registry.register("drive", RoleSpec("fake/sensor"))
    assert registry.get("drive") == original
    registry.unregister("drive")
    with pytest.raises(ValueError, match="Unknown role.*drive"):
        registry.get("drive")
    replacement = RoleSpec("fake/sensor")
    registry.register("drive", replacement)
    assert registry.get("drive") == replacement


@pytest.mark.parametrize("role", ["components", "_private", "not.a.role"])
def test_registry_rejects_invalid_role_names(role: str) -> None:
    registry = RoleRegistry()
    with pytest.raises(ValueError, match="Invalid role name"):
        registry.register(role, RoleSpec("fake/drive/*"))
    with pytest.raises(ValueError, match="Unknown role"):
        registry.get(role)
