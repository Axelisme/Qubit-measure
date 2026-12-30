"""Fixed parameter captures for application tests."""

from collections.abc import Mapping
from pathlib import Path
from unittest.mock import MagicMock

from zcu_tools.gui.session.context_types import DocumentSetRef
from zcu_tools.gui.session.types import DocumentSetCapture
from zcu_tools.resources.context.library import LibrarySnapshot, ModuleLibraryDocument
from zcu_tools.resources.entry import StorageBinding
from zcu_tools.resources.entry.registry import component_registry
from zcu_tools.resources.entry.schema import ComponentSchema, ParameterDocument


def parameter_capture(
    components: Mapping[str, ComponentSchema] | None = None,
    library: LibrarySnapshot | None = None,
    /,
    **values: float,
) -> DocumentSetCapture:
    """Capture original component models and optional general.ext numeric values.

    components maps native names such as R1/Q1 to existing ComponentSchema
    instances. Missing kinds are registered only while validating the point;
    pre-existing registrations retain their model identity and order on failure
    as well as success. No source files or consumer roles are created; the
    storage names an entry that does not exist, and its ledger is a mock.
    """
    components = {} if components is None else components
    before = component_registry.kinds()
    added: list[str] = []
    try:
        for component in components.values():
            if component.kind not in component_registry.kinds():
                component_registry.register(component.kind, type(component))
                added.append(component.kind)
            if component_registry.get(component.kind) is not type(component):
                raise ValueError(
                    f"Different model already registered for {component.kind!r}"
                )
        point = ParameterDocument.model_validate(
            {
                "format": "zcu.parameter-container",
                "format_version": "2.0",
                "schema_version": 1,
                "general": {"created_at": "2026-10-08T00:00:00Z", "ext": values},
                "components": {
                    name: component.model_dump(mode="python", exclude_unset=True)
                    for name, component in components.items()
                },
            }
        )
    finally:
        for kind in reversed(added):
            component_registry.unregister(kind)
        assert component_registry.kinds() == before, (
            "parameter_capture polluted component registry"
        )
    if library is None:
        library = LibrarySnapshot(
            ModuleLibraryDocument(format="zcu.module-library", format_version="3.0")
        )
    return DocumentSetCapture(
        point=point,
        library=library,
        target=DocumentSetRef(entry_name="entry", point="working"),
        storage=StorageBinding(
            entry_name="entry",
            point="working",
            description=None,
            result_path=Path("pytest-tmp/result/entry").resolve(),
            database_path=Path("pytest-tmp/Database/entry").resolve(),
            ledger=MagicMock(),
        ),
    )
