"""Measure Form wire projection, using each Form owner's fixed capture."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

from pydantic import JsonValue

from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.form import (
    FormEnv,
    FormErrors,
    FormModel,
    FormPath,
    FormState,
    FormValue,
    FormWritePath,
)
from zcu_tools.gui.form_adapter import (
    LogicalFieldObservation,
    authored_view,
    logical_errors,
    logical_paths,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.library_entry import (
    LibraryEntryInvalid,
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


class DraftObservation(TypedDict):
    """Draft slice with absolute logical paths.

    path identifies the requested subtree; input is its authored JSON, without
    generated wrappers, or None if absent. values lists ordinary preview
    leaves and errors lists validation failures within that subtree.
    """

    path: list[str | int]
    input: JsonValue
    values: list[FormWrite]
    errors: list[FormError]


def observe_draft(resource: TabFormResource, path: FormWritePath) -> DraftObservation:
    """Project a logical subtree from the current fixed-source tab draft.

    path uses field names and original integer indexes; () reads the root.
    Validation/source failures from the field or resource propagate. Missing
    authored input is null; all row paths stay absolute. No state is changed.
    """
    if path:
        resource.read_recipe_field(path)
    draft = resource.draft_snapshot()
    return draft_read_wire(path, draft.input, draft.values, draft.errors)


def draft_read_wire(
    path: FormWritePath,
    input: JsonValue,
    values: Mapping[FormPath, FormValue],
    errors: FormErrors | None,
) -> DraftObservation:
    """Slice logical root input and filter absolute value/error rows by path.

    The caller validates path first. Missing authored input is null; row paths
    stay absolute.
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
    return _form_wire(
        authored_view(resource.input, resource.env),
        resource.recipe_preview().values,
        resource.recipe_ready_errors(),
    )


def observe_workflow_form(state: FormState[FormModel], env: FormEnv) -> FormObservation:
    """Project a complete workflow draft with logical preview and error paths."""
    input, preview = state.input, state.preview(env)
    return _form_wire(
        authored_view(input, env),
        logical_paths(input, preview.values, env, omit_wrapper_tags=True),
        logical_errors(input, preview.errors, env),
    )


def _form_wire(
    input: dict[str, JsonValue],
    values: Mapping[FormPath, FormValue],
    errors: FormErrors | None,
) -> FormObservation:
    return {
        "input": input,
        "values": [
            {"path": list(path), "value": context_wire_value(value)}
            for path, value in values.items()
        ],
        "errors": form_error_rows(errors.messages if errors is not None else {}),
    }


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


def form_error_rows(messages: Mapping[FormPath, str]) -> list[FormError]:
    """Turn path-to-message entries into wire rows in mapping order.

    Copy paths to lists, preserving empty paths and any integer indices.
    """
    return [
        {"path": list(path), "message": message} for path, message in messages.items()
    ]
