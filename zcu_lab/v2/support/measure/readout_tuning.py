"""Build tuning proposals against the point's captured pulse-readout slot."""

from typing import Literal

from zcu_tools.cfg_model import PulseReadoutSpec
from zcu_tools.gui.app.measure.adapter import ModuleWriteback, SessionEnv, WritebackItem


def tuning_readout_target(ctx: SessionEnv) -> tuple[str, PulseReadoutSpec] | None:
    """Resolve the captured readout slot to its concrete key and pulse spec.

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
    return target, readout


def tuning_scalar_writeback(
    ctx: SessionEnv, field: Literal["gain", "freq"], value: float | None
) -> list[WritebackItem]:
    """Propose just the selected gain (a.u.) or frequency (MHz) without applying it.

    Use the captured pulse readout spec so referenced waveforms stay referenced.
    No selected value, missing capture or missing pulse readout yields no item.
    """
    if value is None or (source := tuning_readout_target(ctx)) is None:
        return []
    target, readout = source
    label = "gain" if field == "gain" else "frequency"
    return [
        ModuleWriteback(
            target_name=target,
            description=f"Readout {label} selected by smoothed repeatability",
            proposal=readout.model_copy(update={field: value}),
        )
    ]
