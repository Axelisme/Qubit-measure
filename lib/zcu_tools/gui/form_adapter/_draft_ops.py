"""Ordered edits of one logical draft, stopping at the first refusal."""

from collections.abc import Callable, Sequence
from typing import get_args

from pydantic import BaseModel
from pydantic_core import PydanticCustomError

from zcu_tools.gui.form import (
    FormCommandError,
    FormEnv,
    FormInput,
    FormInputRejected,
    FormModel,
    FormPathError,
    FormState,
    FormWritePath,
    StructureError,
)
from zcu_tools.gui.form._selection import resolve
from zcu_tools.gui.form._structure import selected

from ._reading import reference, resolve_field
from ._types import members
from .input_types import LibraryRef, ref_type
from .logical import (
    DraftOp,
    LogicalEdit,
    LogicalEditError,
    LogicalEditReason,
    LogicalSelection,
    LogicalSourceError,
)


def apply_ops[F: FormModel](
    state: FormState[F],
    ops: Sequence[DraftOp],
    env: FormEnv,
    *,
    on_change: Callable[[], None] = lambda: None,
) -> bool:
    """Run ordered logical ops on state's draft and return whether it changed.

    Each op sees the structure left by the previous one. Paths retain original
    list indexes. Use select or command for module and waveform fields, not a
    value; invalid ordinary values stay in the draft.

    The first op refused for its path, guard, structure, option or source stops
    the list: the ops before it stay in the draft, the ones after it never run,
    and LogicalEditError names its index and logical path. Any other exception
    propagates without changing the draft. The result is installed once, and
    on_change runs right after an installation, before a refusal is raised. No
    sources are recaptured.
    """
    current = state.input
    for index, op in enumerate(ops):
        try:
            current = _apply_op(current, op, env)
        except LogicalEditError as exc:
            _install(state, current, on_change)
            raise exc.at_op(index, op.path, len(ops)) from exc
    # Ops can cancel each other; the result describes the net effect of the list.
    return _install(state, current, on_change)


def _install[F: FormModel](
    state: FormState[F], input: FormInput[F], on_change: Callable[[], None]
) -> bool:
    if input.same_as(state.input):
        return False
    state.install_input(input)
    on_change()
    return True


def _apply_op[F: FormModel](
    input: FormInput[F], op: DraftOp, env: FormEnv
) -> FormInput[F]:
    try:
        if isinstance(op, LogicalEdit):
            return _write(input, op, env)
        if isinstance(op, LogicalSelection):
            return _select(input, op, env)
        resolve_field(input, op.path, env, writing=True)
        return prepare_command(input, op.path, op.command, env)
    except (
        FormPathError,
        FormInputRejected,
        FormCommandError,
        PydanticCustomError,
        LogicalSourceError,
    ) as exc:
        raise LogicalEditError(
            str(exc),
            reason_code=_reason(exc),
            path=op.path,
            selector_path=exc.selector_path
            if isinstance(exc, LogicalSourceError)
            else None,
        ) from exc


def _write[F: FormModel](
    input: FormInput[F], op: LogicalEdit, env: FormEnv
) -> FormInput[F]:
    field, _ = resolve_field(input, op.path, env, writing=True)
    if _offers_reference(field.info.annotation):
        raise LogicalEditError(
            "Edit selector-bearing containers through logical children; "
            "use select or command for module selection",
            reason_code="module_selector",
            path=op.path,
            selector_path=op.path if ref_type(field.info.annotation) else None,
        )
    return FormState(input).prepare_write({op.path: op.value}, env)


def _offers_reference(annotation: object) -> bool:
    """Whether a value of this type could replace a library reference.

    Look through every declared branch and container item, active or not.
    """
    pending: list[object] = [annotation]
    seen: set[object] = set()
    while pending:
        for member in members(pending.pop()):
            if member in seen:
                continue
            seen.add(member)
            if not isinstance(member, type) or not issubclass(member, BaseModel):
                pending.extend(get_args(member))
            elif issubclass(member, LibraryRef):
                return True
            else:
                pending.extend(i.annotation for i in member.model_fields.values())
    return False


def _select[F: FormModel](
    input: FormInput[F], op: LogicalSelection, env: FormEnv
) -> FormInput[F]:
    field, _ = resolve_field(input, op.path, env, writing=True)
    matches = [
        option
        for option in field.options or ()
        if (option.value is None if op.select is None else option.label == op.select)
    ]
    if len(matches) == 1:
        return FormState(input).prepare_selection(op.path, matches[0].value, env)
    if op.select is None and ref_type(field.info.annotation) is not None:
        raise LogicalEditError(
            "Selector is not nullable",
            reason_code="module_selector",
            path=op.path,
            selector_path=op.path,
        )
    raise LogicalEditError(
        "Unknown or ambiguous Form option",
        reason_code="form_option",
        path=op.path,
        selector_path=op.path,
    )


def prepare_command[F: FormModel](
    input: FormInput[F], path: FormWritePath, name: str, env: FormEnv
) -> FormInput[F]:
    """Return input after one declared command at path, without installing it.

    to_inline copies a library reference's captured Spec. On contents that are
    already inline it returns the input unchanged. Unknown or inactive paths
    raise FormPathError, unavailable commands FormCommandError; guard and
    source errors propagate.
    """
    if name == "to_inline":
        field = resolve(input.model, input.data, path, env, input.selections)
        inline = selected(field.info, field.level.value(field.name)) is not None
        if ref_type(field.info.annotation) and inline and reference(field) is None:
            return input
    state = FormState(input)
    state.run_command(path, name, env)
    return state.input


def _reason(
    exc: FormPathError
    | FormInputRejected
    | FormCommandError
    | PydanticCustomError
    | LogicalSourceError,
) -> LogicalEditReason:
    if isinstance(exc, FormPathError):
        return "form_path"
    if isinstance(exc, FormInputRejected):
        return exc.reason or "form_structure"
    if isinstance(exc, (PydanticCustomError, LogicalSourceError)):
        return "form_source"
    if isinstance(exc, StructureError):
        return "form_structure"
    return "form_option"
