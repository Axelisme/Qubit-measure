"""Context remote handlers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.value_lookup import MissingValue, ValueInfo

from ..form_observation import form_error_rows
from ._wire_values import context_wire_value

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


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
    """Return template discovery metadata for context.ml_render_role; no capture."""
    del params
    return {"roles": adapter.ctrl.list_templates()}


def h_context_ml_render_role(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Render the template named by role_id; unknown IDs return invalid_params.

    Return library kind, partition, suggested name, and entry content with
    errors at saved field paths. Missing required aliases and Slots bound to
    incompatible families return invalid_params.
    This read does not acquire control, write, or change any capture.
    """
    rendered = adapter.ctrl.render_template(str(params["role_id"]))
    return {
        "kind": rendered.kind,
        "partition": rendered.partition,
        "default_name": rendered.default_name,
        "content": rendered.content,
        "errors": form_error_rows(rendered.errors),
    }
