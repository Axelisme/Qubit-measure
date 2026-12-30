"""Item-level draft operations and proposal projections for the writeback owner."""

from collections.abc import Sequence
from copy import deepcopy

from zcu_tools.gui.form_adapter import (
    DraftOp,
    LogicalEdit,
    LogicalEditError,
)
from zcu_tools.gui.session.types import DocumentSetCapture

from .assets import proposed_arb_summary
from .contracts import WritebackValueDraft
from .items import (
    ArbAssetWriteback,
    ModuleWriteback,
    ParameterWriteback,
    RecordWriteback,
    WritebackItem,
)
from .values import destination_path, destination_value


def snapshot_item_value(item: WritebackItem) -> WritebackValueDraft:
    """Copy a parameter or record proposal, or summarize an arb asset without I/O.

    Only parameters are editable. A module has a Form instead and raises TypeError.
    """
    if isinstance(item, ParameterWriteback):
        return WritebackValueDraft(deepcopy(item.proposed_value), readonly=False)
    if isinstance(item, RecordWriteback):
        return WritebackValueDraft(deepcopy(item.record), readonly=True)
    if isinstance(item, ArbAssetWriteback):
        return WritebackValueDraft(proposed_arb_summary(item), readonly=True)
    raise TypeError(f"Unsupported root writeback value: {type(item).__name__}")


def read_parameter_ops(
    value: object, ops: Sequence[DraftOp]
) -> tuple[object, LogicalEditError | None]:
    """Return the value after the accepted ops, and the refusal that stopped them.

    A parameter accepts only value ops at (). The refusal identifies the first
    op with another path or action, or is None. Nothing is changed here.
    """
    for index, op in enumerate(ops):
        if op.path or not isinstance(op, LogicalEdit):
            refusal = LogicalEditError(
                "Parameter draft accepts only value ops at its root path",
                reason_code="form_path" if op.path else "form_option",
                path=op.path,
            )
            return value, refusal.at_op(index, op.path, len(ops))
        value = op.value
    return value, None


def capture_summaries(
    item: WritebackItem, parameters: DocumentSetCapture | None
) -> tuple[str | None, str | None]:
    """Return display-only current/proposed summaries from the creation capture.

    None for parameters means no captured document set. Arb items compute their
    display values separately and return (None, None) here.
    """
    if isinstance(item, RecordWriteback):
        return "entry record", summarize_value(item.record)
    if isinstance(item, ParameterWriteback):
        current = (
            None
            if parameters is None
            else destination_value(item, parameters, destination_path(item, parameters))
        )
        return summarize_value(current), summarize_value(item.proposed_value)
    if isinstance(item, ModuleWriteback):
        exists = parameters is not None and (
            destination_path(item, parameters) in parameters.library.module_keys()
        )
        current = "present" if exists else "— not present"
        action = "update" if exists else "create"
        proposed = (
            f"{action} {item.role_id}"
            if item.role_id
            else f"{action} → {item.target_name}"
        )
        return current, proposed
    return None, None


def summarize_value(value: object) -> str:
    """Bound a working-unit value to a short ledger display summary."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, complex):
        return f"{value.real:.4g}{value.imag:+.4g}j"
    if isinstance(value, (list, tuple)):
        return _summarize_sequence(value)
    if isinstance(value, dict):
        return f"map[{len(value)}]"
    text = repr(value)
    return text if len(text) <= 48 else f"{text[:45]}..."


def _summarize_sequence(value: list[object] | tuple[object, ...]) -> str:
    """Summarize rectangular nonempty scalar rows as a matrix, else as a list."""
    rows: list[list[object] | tuple[object, ...]] = []
    for row in value:
        if not isinstance(row, (list, tuple)):
            return f"list[{len(value)}]"
        rows.append(row)
    if not rows:
        return f"list[{len(value)}]"
    row_lengths = {len(row) for row in rows}
    scalar_cells = all(
        not isinstance(cell, (list, tuple, dict)) for row in rows for cell in row
    )
    if len(row_lengths) == 1 and next(iter(row_lengths)) > 0 and scalar_cells:
        return f"{len(value)} × {next(iter(row_lengths))} matrix"
    return f"list[{len(value)}]"
