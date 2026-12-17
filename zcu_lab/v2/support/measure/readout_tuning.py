"""Build tuning proposals against the point's captured pulse-readout slot."""

from collections.abc import Sequence

from zcu_tools.cfg_model import PulseReadoutSpec
from zcu_tools.gui.app.measure.adapter import SessionEnv, WritebackItem
from zcu_tools.program.v2.modules import PulseReadoutCfg

from zcu_lab.v2.support.measure.writeback_helpers import module_writeback


def _tuning_readout_target(ctx: SessionEnv) -> str | None:
    """Return the captured point's concrete pulse-readout library key.

    Return None for no capture, missing slot, or non-pulse readout. Resolution
    errors propagate. This does not read the live point or apply changes.
    """
    parameters = ctx.parameters
    slot = "$resonator.module.readout"
    if parameters is None or not parameters.has_library_key(slot):
        return None
    target = parameters.library_key(slot)
    readout = parameters.library.module_spec(target)
    if not isinstance(readout, PulseReadoutSpec):
        return None
    return target


def tuning_writeback(
    ctx: SessionEnv,
    readout: PulseReadoutCfg,
    *,
    field_updates: Sequence[tuple[str, float]],
    description: str,
    note: str | None = None,
) -> list[WritebackItem]:
    """Propose the Run's readout module with only the selected fields replaced.

    field_updates uses module_writeback paths, such as ("freq", 7100.0) in MHz.
    description and note are displayed with the proposal. Return no item
    without a captured pulse-readout slot. Invalid updates raise; nothing is applied.
    """
    target = _tuning_readout_target(ctx)
    if target is None:
        return []
    item = module_writeback(
        readout, target=target, description=description, field_updates=field_updates
    )
    item.note = note
    return [item]
