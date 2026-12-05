"""Context remote handlers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from pydantic import TypeAdapter, ValidationError

from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.aliases import AliasRow
from zcu_tools.gui.session.library_entry import LibraryEntryInvalid
from zcu_tools.gui.session.value_lookup import MissingValue, ValueInfo
from zcu_tools.resources.entry import document_value
from zcu_tools.resources.entry.aliases import AliasValue

from ._wire_values import context_wire_value
from .context_reload import check_writer_revision

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def h_context_aliases_set(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Apply complete ordered authored rows through the context owner.

    Each row has exactly alias (string) and value (AliasValue) fields.
    Ordered lists use JSON arrays, never an encoded string. The owner validates the
    whole table, saves the focused global/point aliases.yaml atomically, then
    installs/publishes it. No opened entry raises no_context before I/O.
    Input/storage failures preserve the previous table. Return installed
    authored rows without resolving them; success does not imply resolvability.
    No dialog, selection, other point-container or ledger effects.
    """
    raw = params["rows"]
    if not isinstance(raw, list):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "rows must be a list")
    rows: list[AliasRow] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) != {"alias", "value"}:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"rows[{index}] must contain exactly alias and value",
            )
        alias, value = item["alias"], item["value"]
        if not isinstance(alias, str):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS, f"rows[{index}].alias must be a string"
            )
        try:
            binding = TypeAdapter(AliasValue).validate_python(value, strict=True)
        except ValidationError as error:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"rows[{index}].value must be a string or list of strings",
            ) from error
        rows.append(AliasRow(alias, binding))
    check_writer_revision(adapter, "aliases", params)
    adapter.context_control.apply_alias_rows(
        tuple(rows), point=adapter.context_control.current_point_label()
    )
    return {
        "rows": [
            {"alias": row.alias, "value": row.value}
            for row in adapter.context_control.get_alias_rows(
                point=adapter.context_control.current_point_label()
            )
        ]
    }


def h_context_set_parameter(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Set one concrete path at the focused global/point target, preserving metadata.

    Fix the target and before value with one pre-write capture. Missing/null
    request values are rejected by the method entry; nested YAML null is valid.
    Module slots, including missing slots, use their stored point value rather
    than materializing the referenced module. Before is null for both unset and
    explicit null. Return the submitted value,
    not a post-write readback. No ledger, dialog, selection or retry effects.
    Owner errors propagate. Run uses its fixed capture, so direct writes during
    Run are allowed without changing that capture.
    """
    path = str(params["path"])
    if path.startswith("$"):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, "path must be a concrete parameter path"
        )
    try:
        value = context_wire_value(params["value"])
    except (TypeError, ValueError, RecursionError) as exc:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, f"invalid parameter value: {exc}"
        ) from exc
    check_writer_revision(adapter, "parameters", params)
    capture = adapter.context_control.read_context(
        point=adapter.context_control.current_point_label()
    )
    target = capture.target
    if target is None:
        raise FailedPreconditionError(
            "Select or create a working point first", reason_code="no_context"
        )
    if path.split(".")[1:2] == ["module"]:
        # Slots are stored point values, not materialized library parameters.
        try:
            before = context_wire_value(document_value(capture.document(), path))
        except AttributeError:
            before = None
    else:
        before = context_wire_value(capture.lookup_point(path).value)
    adapter.context_control.set_parameter(target, path, value, metadata=None)
    return {"path": path, "before": before, "value": value}


def h_context_ml_edit(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Write one atomic library-entry edit batch; reply {valid, errors}.

    Edits use canonical Form paths and values or the module's metadata paths.
    Metadata values are literal JSON. Form values carrying retired __kind
    tags are rejected before any write.
    """
    from ..form_observation import form_writes

    raw = params["edits"]
    if not isinstance(raw, list) or not raw:
        raise RemoteError(ErrorCode.INVALID_PARAMS, "edits must be a nonempty list")
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue  # The edit decoder reports malformed rows.
        path = item.get("path")
        if isinstance(path, list) and path[:1] == ["metadata"]:
            continue  # Form tags have no meaning in metadata.
        value = item.get("value")
        if isinstance(value, dict) and "__kind" in value:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"edits[{index}].value uses a retired __kind tag; write an "
                'expression as {"expr": "<text>"} and other values directly',
            )
    batch = form_writes(raw, literal_key_root="metadata")
    kind = params["kind"]
    # The method entry restricts kind to these names; this narrows its type.
    if kind not in ("module", "waveform"):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown library kind {kind!r}")
    save_as = params["save_as"]
    check_writer_revision(adapter, "library", params)
    errors = adapter.ctrl.edit_library_entry(
        kind,
        str(params["name"]),
        batch,
        save_as=str(save_as) if save_as is not None else None,
    )
    if errors is None:
        return {"valid": True, "errors": []}
    return {
        "valid": False,
        "errors": [
            {"path": list(path), "message": message}
            for path, message in errors.messages.items()
        ],
    }


def h_context_labels(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Return cached point labels in the opened entry, empty without an entry."""
    del params
    return {"labels": [point.label for point in adapter.context_control.list_points()]}


def h_context_active(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Return the published saved-point label, or None before point selection.

    Reads only the cached parameter target. Component focus and tab role changes
    cannot change this session-level source identity. No refresh or I/O occurs.
    """
    del params
    parameters = adapter.ctrl.get_session_env().parameters
    target = parameters.target if parameters is not None else None
    return {"label": target.point if target is not None else None}


def h_context_snapshot(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read one fixed native capture with complete resolved alias rows.

    Optional summaries=True describes array/list leaves using md_get rules.
    Optional path is a nonempty array starting with target, point, library or
    aliases. Strings are literal keys; nonnegative integers index sequences.
    Path takes priority over summaries. Invalid paths raise InvalidInputError naming the first bad
    segment. Path replies include target, aliases, path and value.
    No refresh, file I/O or asset materialization occurs. EMPTY/source faults
    retain owner errors when the requested projection uses that source. Full
    reads validate all schemas and wire values; paths validate only the selected
    subtree. Summaries validate emitted fields and described sequence structure,
    not hidden elements. Unsupported/nonfinite emitted values fail the read with
    PRECONDITION_FAILED/unserializable_context, never null or empty substitution.
    This read does not establish a per-connection mutation baseline.
    """
    path = params.get("path")
    if "path" in params and not isinstance(path, list):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "path must be an array")
    parameters = adapter.context_control.read_context(
        point=adapter.context_control.current_point_label()
    )
    try:
        # Let the selected owner report an invalid path before reading reply siblings.
        selected = (
            parameters.snapshot_value(tuple(path)) if isinstance(path, list) else None
        )
        aliases: list[dict[str, object]] = []
        for row in parameters.resolved_aliases():
            projected: dict[str, object] = {
                "alias": row.alias,
                "value": row.value,
                "resolved": row.resolved,
            }
            if row.error is not None:
                projected["error"] = row.error
            aliases.append(projected)
        target = parameters.target
        if isinstance(path, list):
            return json.loads(
                json.dumps(
                    context_wire_value(
                        {
                            "target": None
                            if target is None
                            else target.model_dump(mode="python"),
                            "aliases": aliases,
                            "path": path,
                            "value": selected,
                        }
                    ),
                    allow_nan=False,
                )
            )
        if params.get("summaries", False):
            summary = {
                "target": None if target is None else target.model_dump(mode="python"),
                "aliases": aliases,
                "point": parameters.summarized_document(_snapshot_summary),
                "library": parameters.library.summary(_snapshot_summary),
            }
            return json.loads(json.dumps(context_wire_value(summary), allow_nan=False))
        snapshot: dict[str, object] = {
            "target": None if target is None else target.model_dump(mode="python"),
            # Registered component subclasses own the complete persisted fields.
            "point": parameters.whole_document().model_dump(
                mode="python", serialize_as_any=True
            ),
            "library": parameters.library.document().model_dump(
                mode="python", serialize_as_any=True
            ),
            "aliases": aliases,
        }
        # The unprojected mode explicitly consumes the complete capture.
        wire: dict[str, object] = json.loads(
            json.dumps(context_wire_value(snapshot), allow_nan=False)
        )
        return wire
    except (TypeError, ValueError, RecursionError) as exc:
        selection = (
            f" at path {json.dumps(path, ensure_ascii=False)}"
            if path is not None
            else ""
        )
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            f"cannot fully snapshot the active context{selection}: {exc}",
            reason="unserializable_context",
        ) from exc


def _md_summary(value: object) -> object:
    # Retain the former md_get leaf descriptions; native complex scalars stay values.
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int, float, complex)):
        return value
    if isinstance(value, np.ndarray):
        return f"{' × '.join(str(size) for size in value.shape)} array"
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(row, (list, tuple)) for row in value):
            widths = {len(row) for row in value}
            if len(widths) == 1:
                return f"{len(value)} × {widths.pop()} matrix"
        return f"{len(value)} items"
    if isinstance(value, dict):
        return f"{len(value)} keys"
    return type(value).__name__


def _snapshot_summary(value: object) -> object:
    if isinstance(value, dict):
        if "__complex__" in value:
            return value
        return {key: _snapshot_summary(item) for key, item in value.items()}
    return _md_summary(value)


def _value_info_to_wire(info: ValueInfo) -> dict[str, object]:
    return {
        "key": info.key,
        "type": info.type_name,
        "owner": info.owner,
        "description": info.description,
    }


def h_value_list(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    del params
    return {
        "values": [
            _value_info_to_wire(info)
            for info in adapter.context_control.list_value_sources()
        ]
    }


def h_value_read(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    key = str(params["key"])
    raw_type = params.get("type")
    if raw_type is not None and not isinstance(raw_type, str):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "'type' must be a string")
    type_name = raw_type
    try:
        info, value = adapter.context_control.read_value_source(key, type_name)
    except MissingValue as exc:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS,
            str(exc),
            reason="unregistered_source",
            data={"path": exc.key},
        ) from exc
    except ValueError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    return {**_value_info_to_wire(info), "value": value}


def h_context_ml_list_roles(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Project template metadata through the unchanged context.ml_list_roles RPC."""
    del params
    return {"roles": adapter.ctrl.list_templates()}


def h_context_ml_create_from_role(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Create a ModuleLibrary entry from the template ID in wire role_id.

    Optional edits use context.ml_edit's path/value shape, including module
    metadata paths. Only a valid Spec is written. Invalid entry paths, values
    or Form results return invalid_params with data.errors containing
    path/message pairs; nothing is written.
    """
    from ..form_observation import entry_invalid_to_remote, form_writes

    raw_edits = params.get("edits")
    edits = (
        form_writes(raw_edits, literal_key_root="metadata")
        if raw_edits is not None
        else None
    )
    template_id = str(params["role_id"])
    name = str(params["name"])
    # The item kind is a property of the template, not an independent agent input —
    # derive it from role_id so the agent cannot pass a mismatching pair. An
    # unknown role_id fails fast as invalid_params.
    try:
        item_kind = adapter.ctrl.template_kind(template_id)
    except KeyError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    check_writer_revision(adapter, "library", params)
    try:
        adapter.ctrl.create_from_template(item_kind, template_id, name, edits=edits)
    except LibraryEntryInvalid as exc:
        raise entry_invalid_to_remote(exc) from exc
    except KeyError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    return {"created": name}
