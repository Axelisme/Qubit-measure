"""Bound entry/point capabilities and recorded run output locations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from zcu_tools.resources.document_names import PARAMETERS_FILENAME
from zcu_tools.resources.record_table import JsonlRecordTable

from ._path_segments import validate_path_segment
from .ledger import RecordsLedger
from .parameter_view import ParameterView
from .views import parameter_origin


@dataclass(frozen=True)
class StorageBinding:
    """One entry or point's cached context and owning persistence capabilities.

    entry_name locates the entry in its result root.
    point is the bound label, or None for entry scope.
    description is the selected parameter document's cached text or None.
    result_path and database_path are absolute entry directories, not roots.
    ledger is a RecordsLedger bound to that entry's records directory, created on first append if absent.
    """

    entry_name: str
    point: str | None
    description: str | None
    result_path: Path
    database_path: Path
    ledger: RecordsLedger


def bind_record_table(result_path: Path, component: str) -> JsonlRecordTable:
    """Bind entry record history without reading schemas, ledger or files.

    result_path is the exact entry Result directory, not its parent root.
    component is a safe single path segment, never a role alias, and is bound
    into every appended row's component envelope field. Rows live at
    records/components/<component>.jsonl. Unsafe names or symlinks escaping the entry raise
    ValueError. The returned owner handles append, latest-row read and export.
    """
    validate_path_segment(component, field="component")
    path = result_path / "records" / "components" / f"{component}.jsonl"
    record_root = result_path.resolve() / "records" / "components"
    if not path.resolve().is_relative_to(record_root):
        raise ValueError(f"{path}: records escape their component namespace")
    return JsonlRecordTable(path, component=component)


def capture_storage(view: ParameterView) -> StorageBinding:
    """Capture a bound global/point view's identity, description and storage.

    A global view captures point=None; a point view captures its label.
    Use its constructor origin and cached snapshot, never cwd or GUI focus.
    Do not reopen ResultEntry, refresh YAML, create outputs or append events.
    RecordsLedger permits a missing records directory; other I/O errors and
    invalid source locations propagate. No hardware is read.
    """
    origin = parameter_origin(view)
    relative = origin.source.resolve().relative_to(origin.result_root)
    if len(relative.parts) == 2 and relative.parts[1] == PARAMETERS_FILENAME:
        entry_name = relative.parts[0]
        point = None
    elif (
        len(relative.parts) == 4
        and relative.parts[1] == "points"
        and relative.parts[3] == PARAMETERS_FILENAME
    ):
        entry_name, _, point, _ = relative.parts
        validate_path_segment(point, field="point")
    else:
        raise ValueError(
            f"Parameter origin must be <entry>/{PARAMETERS_FILENAME} "
            f"or <entry>/points/<point>/{PARAMETERS_FILENAME}"
        )
    validate_path_segment(entry_name, field="entry_name")
    result_path = origin.result_root / entry_name
    database_path = origin.database_root / entry_name
    return StorageBinding(
        entry_name=entry_name,
        point=point,
        description=view.description,
        result_path=result_path,
        database_path=database_path,
        ledger=RecordsLedger(result_path / "records"),
    )
