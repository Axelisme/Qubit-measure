from collections.abc import Iterator
from pathlib import Path

import pytest
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.entry.schema import ComponentSchema

PREDICTOR = "fluxdep.fit.predictor_path"
EXPORT = "fluxdep.fit.export_params"
ENTRY = "analysis.export.entry_path"
QUBIT = "analysis.export.qubit"


class SyntheticExportQubit(ComponentSchema):
    spans: dict[str, float] = {}


@pytest.fixture
def export_entry(tmp_path: Path) -> Iterator[ResultEntry]:
    kind = "qubit/fluxonium"
    component_registry.register(kind, SyntheticExportQubit)
    try:
        entry = ResultEntry.create(
            "entry", result_root=tmp_path / "result", database_root=tmp_path / "unused"
        )
        params = entry.parameters()
        params.add_component("Q1", kind=kind, spans={"unnamed_device": -1.5})
        params.add_component("Q2", kind=kind)
        entry.aliases().save(EntryAliases(aliases={"qubit": "Q2"}))
        yield entry
    finally:
        component_registry.unregister(kind)
