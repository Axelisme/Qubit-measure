"""Item-level draft operations and proposal projections for the writeback owner."""

from collections.abc import Sequence
from copy import deepcopy

from zcu_tools.gui.form_adapter import (
    DraftOp,
    LogicalEdit,
    LogicalEditError,
)

from .assets import proposed_arb_summary
from .contracts import WritebackValueDraft
from .items import (
    ArbAssetWriteback,
    ParameterWriteback,
    RecordWriteback,
    WritebackItem,
)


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
