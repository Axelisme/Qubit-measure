"""Ordered edits of one logical draft, stopping at the first refusal."""

from collections.abc import Callable, Sequence

from pydantic_core import PydanticCustomError

from zcu_tools.gui.form import (
    FormCommandError,
    FormEnv,
    FormInput,
    FormInputRejected,
    FormModel,
    FormPathError,
    FormState,
    StructureError,
)

from ._logical import (
    prepare_logical_command,
    prepare_logical_edits,
    prepare_logical_selection,
)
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

    Each op sees the structure left by the previous one. Paths omit generated
    module wrappers and retain original list indexes. Use select or command for
    generated module selectors; ordinary values follow logical write rules, and
    invalid values stay in the draft.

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
            return prepare_logical_edits(input, (op,), env).input
        if isinstance(op, LogicalSelection):
            return prepare_logical_selection(input, op.path, op.select, env).input
        return prepare_logical_command(input, op.path, op.command, env).input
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
