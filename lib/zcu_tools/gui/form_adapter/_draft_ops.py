"""Ordered edits against a detached logical draft."""

from collections.abc import Sequence

from pydantic_core import PydanticCustomError

from zcu_tools.gui.form import (
    FormCommandError,
    FormEnv,
    FormInput,
    FormInputRejected,
    FormModel,
    FormPathError,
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
    LogicalEditCandidate,
    LogicalEditError,
    LogicalEditReason,
    LogicalSelection,
    LogicalSourceError,
)


def prepare_ops[F: FormModel](
    input: FormInput[F], ops: Sequence[DraftOp], env: FormEnv
) -> LogicalEditCandidate[F]:
    """Prepare ordered logical draft operations in the fixed environment.

    Each op sees the active structure left by the previous one. Paths omit
    generated module wrappers and retain original list indexes. Use select or
    command for generated module selectors; ordinary values (including unions
    without generated selectors) follow logical write rules. Invalid values stay
    in the draft. Expected path, guard, structure, option and source refusals
    raise LogicalEditError with the failing index and logical path. No prefix
    is installed and no sources are recaptured.
    """
    current = FormInput(input.model, input.data, selections=input.selections)
    for index, op in enumerate(ops):
        try:
            current = _apply_op(current, op, env)
        except LogicalEditError as exc:
            raise exc.at_op(index, op.path) from exc
        except (
            FormPathError,
            FormInputRejected,
            FormCommandError,
            PydanticCustomError,
            LogicalSourceError,
        ) as exc:
            raise LogicalEditError(
                f"ops[{index}] at {op.path!r}: {exc}",
                reason_code=_reason(exc),
                path=op.path,
                edit_index=index,
                selector_path=exc.selector_path
                if isinstance(exc, LogicalSourceError)
                else None,
            ) from exc
    # Ops can cancel each other; changed describes the net effect of the batch.
    return LogicalEditCandidate(current, not current.same_as(input))


def _apply_op[F: FormModel](
    input: FormInput[F], op: DraftOp, env: FormEnv
) -> FormInput[F]:
    if isinstance(op, LogicalEdit):
        return prepare_logical_edits(input, (op,), env).input
    if isinstance(op, LogicalSelection):
        return prepare_logical_selection(input, op.path, op.select, env).input
    return prepare_logical_command(input, op.path, op.command, env).input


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
