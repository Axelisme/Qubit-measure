"""Measure Form wire projection, using each Form owner's fixed capture."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NotRequired, TypedDict

from pydantic import JsonValue, TypeAdapter

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.form import (
    FormErrors,
    FormPath,
    FormPreview,
    FormValue,
    FormWritePath,
)
from zcu_tools.gui.form_adapter import (
    FieldDiagnostic,
    LogicalFieldObservation,
    authored_view,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.library_entry import (
    LibraryEntryInvalid,
    ModuleEntryForm,
    WaveformEntryForm,
)

from .form_description import DraftDescription, draft_description_wire
from .form_errors import FormError
from .handlers._wire_values import context_wire_value


class FormWrite(TypedDict):
    """One ordinary leaf: path has field names/FixedList indexes; value is JSON."""

    path: list[str | int]
    value: JsonValue


class FormObservation(TypedDict):
    """Detached Form view, not an acceptance or a source refresh.

    input retains missing
    fields and expression tags. values contains evaluated ordinary leaves, not
    proof of validity. errors includes input and lowered cfg validation failures.
    """

    input: dict[str, JsonValue]
    values: list[FormWrite]
    errors: list[FormError]
    diagnostics: NotRequired[list[FieldDiagnosticWire]]


class DraftObservation(TypedDict):
    """Draft slice with absolute logical paths and optional whole-tab diagnostics.

    path identifies the requested subtree; input is its authored JSON, without
    generated wrappers, or None if absent. values lists ordinary preview
    leaves and errors lists validation failures within that subtree.
    """

    path: list[str | int]
    input: JsonValue
    values: list[FormWrite]
    errors: list[FormError]
    diagnostics: NotRequired[list[FieldDiagnosticWire]]


class FieldDiagnosticWire(TypedDict):
    """Field error/seed facts; name/index identify the original element.

    message is None without a current error; seed_source identifies the original
    expression/key or author formula. seed_status is Open/Reset availability,
    not current validity. uncalibrated is author-declared, None when unknown.
    """

    path: list[str | int]
    message: str | None
    name: str | None
    index: int | None
    seed_source: str | None
    seed_status: Literal["missing", "available", "literal"]
    uncalibrated: bool | None


def diagnostic_rows(rows: tuple[FieldDiagnostic, ...]) -> list[FieldDiagnosticWire]:
    """Serialize owner diagnostics without inspecting fields or interpreting errors."""
    return [
        {
            "path": list(row.path),
            "message": row.message,
            "name": row.name,
            "index": row.index,
            "seed_source": row.seed_source,
            "seed_status": row.seed_status,
            "uncalibrated": row.uncalibrated,
        }
        for row in rows
    ]


class EditPathHints(TypedDict):
    """Active canonical leaves and selectors for correcting a rejected cfg edit.

    editable_paths excludes hidden, fixed and readonly subtrees. selection_paths
    identifies active option fields; use draft.edit with select at a logical path
    to choose a module rather than replacing the selector with a key.
    """

    editable_paths: list[list[str | int]]
    selection_paths: list[list[str | int]]


def edit_path_hints(resource: TabFormResource) -> EditPathHints:
    """List active editable paths from owner descriptions without evaluating input.

    resource is the current fixed tab Form. Paths remain canonical, including
    generated wrappers. Ref/disabled descendants are not editable; their selector
    path is listed instead. This never changes selections or captures sources.
    """
    hints: EditPathHints = {"editable_paths": [], "selection_paths": []}
    pending: list[FormWritePath] = [()]
    while pending:
        description = resource.describe(pending.pop())
        for field in description.children:
            if field.hidden or field.readonly or field.fixed:
                continue
            if field.options is not None:
                hints["selection_paths"].append(list(field.path))
            if field.can_expand:
                pending.append(field.path)
            elif field.options is None:
                hints["editable_paths"].append(list(field.path))
    return hints


def observe_form(resource: TabFormResource) -> FormObservation:
    """Project current input/preview/errors without capture or mutation."""
    observed = _observation(
        resource.input.data,
        resource.preview(),
        resource.result(),
    )
    observed["diagnostics"] = diagnostic_rows(resource.diagnostics())
    return observed


def observe_draft(resource: TabFormResource, path: FormWritePath) -> DraftObservation:
    """Project a logical subtree from the current fixed-source tab draft.

    path uses field names and original integer indexes; () reads the root.
    Validation/source failures from the field or resource propagate. Missing
    authored input is null; all row paths stay absolute. No state is changed.
    """
    if path:
        resource.read_recipe_field(path)
    draft = resource.draft_snapshot()
    result = draft_read_wire(path, draft.input, draft.values, draft.errors)
    result["diagnostics"] = diagnostic_rows(draft.diagnostics)
    return result


def draft_read_wire(
    path: FormWritePath,
    input: JsonValue,
    values: Mapping[FormPath, FormValue],
    errors: FormErrors | None,
) -> DraftObservation:
    """Slice logical root input and filter absolute value/error rows by path.

    The caller validates path first. Missing authored input is null; row paths
    stay absolute. Whole-tab diagnostics are added only by the tab projection.
    """
    size = len(path)
    return {
        "path": list(path),
        "input": _authored_at(input, path),
        "values": [
            {"path": list(leaf), "value": context_wire_value(value)}
            for leaf, value in values.items()
            if leaf[:size] == path
        ],
        "errors": [
            {"path": list(leaf), "message": message}
            for leaf, message in (errors.messages.items() if errors else ())
            if leaf[:size] == path
        ],
    }


def describe_draft(resource: TabFormResource, path: FormWritePath) -> DraftDescription:
    """Observe one logical field, using the tab's current input and fixed sources.

    () describes the root. Readonly includes ref ancestry, fixed value,
    fixed selection, and declared readonly. Invalid paths/source/lifetime
    errors propagate; no capture, lowering or installation occurs.
    """
    field = resource.read_recipe_field(path)
    return project_draft_description(field, authored_view(resource.input, resource.env))


def project_draft_description(
    field: LogicalFieldObservation, input: JsonValue
) -> DraftDescription:
    """Encode a logical field and slice its wrapper-free root input.

    Both arguments describe the same owner turn. No evaluation or mutation
    occurs in this projection.
    """
    return draft_description_wire(field, _authored_at(input, field.description.path))


def _authored_at(raw: JsonValue, path: FormWritePath) -> JsonValue:
    for part in path:
        if isinstance(raw, dict) and isinstance(part, str):
            raw = raw.get(part)
        elif isinstance(raw, list) and isinstance(part, int) and 0 <= part < len(raw):
            raw = raw[part]
        else:
            return None
    return raw


def observe_recaptured_form(resource: TabFormResource) -> FormObservation:
    """Project a recaptured draft with logical preview and cfg error paths."""
    return _observation(
        authored_view(resource.input, resource.env),
        resource.recipe_preview(),
        resource.recipe_ready_errors(),
    )


def observe_entry(entry: ModuleEntryForm | WaveformEntryForm) -> FormObservation:
    """Project a library entry Form like observe_form, at the entry's fixed env.

    errors include input errors and Spec validation errors. Nothing is
    evaluated beyond preview/result and the entry is not changed.
    """
    return _observation(
        entry.state.input.data,
        entry.state.preview(entry.env),
        entry.result(),
    )


def entry_invalid_to_remote(
    exc: LibraryEntryInvalid, *, spec_paths: bool
) -> RemoteError:
    """Report invalid_params with reason form_errors for a rejected entry.

    data.errors lists {path, message} rows. Use spec_paths for submission
    edits that address the saved Spec, not canonical Form fields.
    """
    errors = exc.spec_errors if spec_paths else exc.errors
    return RemoteError(
        ErrorCode.INVALID_PARAMS,
        str(exc),
        reason="form_errors",
        data={"errors": form_error_rows(errors.messages)},
    )


def _observation(
    data: dict[str, JsonValue],
    preview: FormPreview,
    result: ConfigBase | FormErrors | None,
) -> FormObservation:
    errors = result.messages if isinstance(result, FormErrors) else {}
    return {
        "input": data,
        "values": [
            {"path": list(path), "value": context_wire_value(value)}
            for path, value in preview.values.items()
        ],
        "errors": form_error_rows(errors),
    }


def form_error_rows(messages: Mapping[FormPath, str]) -> list[FormError]:
    """Turn path-to-message entries into wire rows in mapping order.

    Copy paths to lists, preserving empty paths and any integer indices.
    """
    return [
        {"path": list(path), "message": message} for path, message in messages.items()
    ]


def form_writes(raw: object) -> Mapping[FormWritePath, JsonValue]:
    """Decode unique path/value edits; the resource owns path and value semantics.

    Reject malformed edit objects, paths, duplicate paths and non-JSON input
    with invalid_params before invoking the resource. Values retain Form tags.
    """
    if not isinstance(raw, list):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "edits must be an array")
    batch: dict[FormWritePath, JsonValue] = {}
    for edit in raw:
        if not isinstance(edit, dict) or set(edit) != {"path", "value"}:
            raise RemoteError(ErrorCode.INVALID_PARAMS, "edits require path and value")
        raw_path = edit["path"]
        if not isinstance(raw_path, list) or not raw_path:
            raise RemoteError(ErrorCode.INVALID_PARAMS, "path must be a nonempty array")
        segments: list[str | int] = []
        for segment in raw_path:
            if not isinstance(segment, (str, int)) or segment == "":
                raise RemoteError(
                    ErrorCode.INVALID_PARAMS,
                    "path segments must be field names or integer indexes",
                )
            segments.append(segment)
        path = tuple(segments)
        if path in batch:
            raise RemoteError(ErrorCode.INVALID_PARAMS, "duplicate edit path")
        try:
            value = TypeAdapter(JsonValue).validate_python(edit["value"])
        except ValueError as error:
            raise RemoteError(ErrorCode.INVALID_PARAMS, str(error)) from error
        batch[path] = value
    return batch
