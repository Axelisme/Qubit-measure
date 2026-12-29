"""Detached logical form contracts; hosts own capture, guards and publication."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue

from zcu_tools.core.element import ElementIdentity
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.form import (
    FormDescription,
    FormErrors,
    FormPath,
    FormValue,
    FormWritePath,
)


@dataclass(frozen=True)
class LogicalEdit:
    """One logical field and its exact authored JSON replacement, Expr retained.

    A model/container target replaces its entire raw subtree without merging
    defaults; leaf targets replace only that leaf. A field that holds a library
    reference, or contains one, requires the selection operations instead.
    """

    path: FormWritePath
    value: JsonValue


@dataclass(frozen=True)
class LogicalSelection:
    """Select one active branch at path.

    select is an exact GUI option label or captured library key. None selects
    the disabled branch when the field supports it.
    """

    path: FormWritePath
    select: str | None


@dataclass(frozen=True)
class LogicalCommand:
    """Run the declared command name at path."""

    path: FormWritePath
    command: str


type DraftOp = LogicalEdit | LogicalSelection | LogicalCommand
"""One authored value replacement, option selection, or declared command."""


@dataclass(frozen=True)
class DraftView:
    """One detached draft as a user sees it, addressed by draft path.

    input is the authored JSON with each library reference as its key string.
    values maps the currently available leaves. errors holds every message, or
    is None without one.
    """

    input: dict[str, JsonValue]
    values: Mapping[FormPath, FormValue]
    errors: FormErrors | None

    def input_at(self, path: FormWritePath) -> JsonValue:
        """Return the authored JSON at path, or None where nothing is authored."""
        raw: JsonValue = self.input
        for part in path:
            match raw, part:
                case dict() as fields, str() as name:
                    raw = fields.get(name)
                case list() as items, int() as index if 0 <= index < len(items):
                    raw = items[index]
                case _:
                    return None
        return raw


@dataclass(frozen=True)
class LogicalSelector:
    """Target selector identity; never inherited by ordinary descendants.

    mode distinguishes explicit key/inline/null from missing and unresolved
    input. key is the actual string only for key mode, otherwise None.
    available_keys lists captured family-compatible keys in library order;
    it says nothing about declaration locks.
    """

    mode: Literal["key", "inline", "disabled", "missing", "unresolved"]
    key: str | None
    available_keys: tuple[str, ...]


@dataclass(frozen=True)
class LogicalSource:
    """Nearest captured ref supplying a value, not authored input.

    selector_path locates that ref logically; key is its actual library key.
    source_kind identifies its namespace. spec_path locates the requested value
    from that persistent Spec root.
    """

    selector_path: FormWritePath
    key: str
    source_kind: Literal["module", "waveform"]
    spec_path: FormWritePath


@dataclass(frozen=True)
class LogicalFieldObservation:
    """One detached logical read from a fixed input/environment.

    input_present
    distinguishes authored missing from explicit null; input is the authored JSON
    as DraftView shows it, never captured data. value_status distinguishes available (including null),
    missing and unavailable; only available has a meaningful ordinary value.
    selector describes only a generated target. source identifies the nearest
    supplying captured ref, or None. readonly means a ref ancestor was crossed,
    without altering declaration fixed/selection_fixed metadata. errors contains
    only relevant directed errors and root/ancestor failures, or None. element
    is the declaring FixedElements identity from this same input, or None for
    fields outside a declared element. It is not inferred from labels or refs.
    """

    description: FormDescription
    input_present: bool
    input: JsonValue
    value_status: Literal["available", "missing", "unavailable"]
    value: FormValue
    selector: LogicalSelector | None
    source: LogicalSource | None
    readonly: bool
    errors: FormErrors | None
    element: ElementIdentity | None = None


type LogicalEditReason = Literal[
    "form_path",
    "form_option",
    "ref_ancestor",
    "module_selector",
    "form_structure",
    "form_source",
    "readonly",
]


class LogicalEditError(InvalidInputError):
    """Rejected logical mutation; an ordered list keeps the ops before it.

    reason_code classifies path/option/ref ancestry/selector/structure/source
    admission. path is the full request; edit_index is the refused op's
    zero-based index in its ordered list, whatever its action, or None outside a
    list. selector_path identifies the blocking selector, or None. message is
    diagnostic only.
    """

    def __init__(
        self,
        message: str,
        *,
        reason_code: LogicalEditReason,
        path: FormWritePath,
        edit_index: int | None = None,
        selector_path: FormWritePath | None = None,
    ) -> None:
        """Store the structured rejection and diagnostic message."""
        super().__init__(message, reason_code=reason_code)
        self.path = path
        self.edit_index = edit_index
        self.selector_path = selector_path
        self._reason: LogicalEditReason = reason_code

    def at_op(self, index: int, path: FormWritePath, count: int) -> LogicalEditError:
        """Copy the rejection as op index of an ordered list of count ops.

        The message also tells how many ops were applied before it and how many
        after it never ran.
        """
        return LogicalEditError(
            f"ops[{index}] at {path!r}: {self} "
            f"({index} earlier applied, {count - index - 1} later not run)",
            reason_code=self._reason,
            path=path,
            edit_index=index,
            selector_path=self.selector_path,
        )


class LogicalSourceError(FailedPreconditionError):
    """A requested dereference/copy cannot read its captured Spec.

    reason_code is library_source. path is the full logical request;
    selector_path locates the failing ref; key is its literal string or None.
    source_kind chooses the captured namespace. Expected library failures retain
    their cause; unexpected provider failures propagate unchanged.
    """

    def __init__(
        self,
        message: str,
        *,
        path: FormWritePath,
        selector_path: FormWritePath,
        key: str | None,
        source_kind: Literal["module", "waveform"],
    ) -> None:
        """Store the consuming request and captured-source identity."""
        super().__init__(message, reason_code="library_source")
        self.path = path
        self.selector_path = selector_path
        self.key = key
        self.source_kind = source_kind
