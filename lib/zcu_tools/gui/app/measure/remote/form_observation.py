"""Measure Form wire projection, using each Form owner's fixed capture."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

from pydantic import JsonValue

from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.form import FormPath, FormWritePath
from zcu_tools.gui.form_adapter import DraftView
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
    """Draft slice with absolute paths.

    path identifies the requested subtree; input is its authored JSON, with a
    library reference as its key, or None if absent. values lists ordinary preview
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
    return draft_read_wire(path, resource.view())


def draft_read_wire(path: FormWritePath, draft: DraftView) -> DraftObservation:
    """Slice the root input and filter absolute value/error rows by path.

    The caller validates path first. Missing authored input is null; row paths
    stay absolute.
    """
    size = len(path)
    return {
        "path": list(path),
        "input": draft.input_at(path),
        "values": [
            {"path": list(leaf), "value": context_wire_value(value)}
            for leaf, value in draft.values.items()
            if leaf[:size] == path
        ],
        "errors": [
            {"path": list(leaf), "message": message}
            for leaf, message in (draft.errors.messages.items() if draft.errors else ())
            if leaf[:size] == path
        ],
    }


def describe_draft(resource: TabFormResource, path: FormWritePath) -> DraftDescription:
    """Observe one logical field, using the tab's current input and fixed sources.

    () describes the root. Readonly includes ref ancestry, fixed value,
    fixed selection, and declared readonly. Invalid paths/source/lifetime
    errors propagate; no capture, lowering or installation occurs.
    """
    return draft_description_wire(resource.read_recipe_field(path))


def form_observation(draft: DraftView) -> FormObservation:
    """Project a complete draft view, for example after its sources were recaptured."""
    return {
        "input": draft.input,
        "values": [
            {"path": list(path), "value": context_wire_value(value)}
            for path, value in draft.values.items()
        ],
        "errors": form_error_rows(draft.errors.messages if draft.errors else {}),
    }


def entry_invalid_to_remote(
    exc: LibraryEntryInvalid,
) -> RemoteError:
    """Report invalid_params with reason form_errors for a rejected entry.

    data.errors lists {path, message} rows addressing the saved Spec.
    """
    return RemoteError(
        ErrorCode.INVALID_PARAMS,
        str(exc),
        reason="form_errors",
        data={"errors": form_error_rows(exc.errors.messages)},
    )


def form_error_rows(messages: Mapping[FormPath, str]) -> list[FormError]:
    """Turn path-to-message entries into wire rows in mapping order.

    Copy paths to lists, preserving empty paths and any integer indices.
    """
    return [
        {"path": list(path), "message": message} for path, message in messages.items()
    ]
