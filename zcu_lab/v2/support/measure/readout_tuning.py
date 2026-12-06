"""Build tuning proposals against the point's captured pulse-readout slot."""

from zcu_tools.cfg_model import PulseReadoutSpec
from zcu_tools.gui.app.measure.adapter import SessionEnv, WritebackItem
from zcu_tools.program.v2.modules import PulseReadoutCfg

from zcu_lab.v2.support.measure.writeback_helpers import module_writeback
from zcu_lab.v2.support.readout_tuning import resized_pulse_length


def tuning_readout_target(ctx: SessionEnv) -> str | None:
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


def tuning_scalar_writeback(
    ctx: SessionEnv,
    readout: PulseReadoutCfg,
    *,
    gain: float,
    freq: float,
    window: float,
    description: str,
) -> list[WritebackItem]:
    """Propose the gain or frequency sweep's selected cell without applying it.

    Use the Run's readout module with the cell's gain (a.u.), frequency (MHz),
    and fixed window (µs). If the window changed, resize the pulse as in the
    Run, retaining its pulse-minus-window margin. The capture only supplies
    the target key; without a captured pulse-readout target, return no item.
    Invalid module conversion or unsupported resizing raises.
    """
    target = tuning_readout_target(ctx)
    if target is None:
        return []
    if window != float(readout.ro_length):
        pulse_length = resized_pulse_length(readout, window)
        readout = readout.model_copy(deep=True)
        readout.set_param("length", pulse_length)
    return [
        module_writeback(
            readout,
            target=target,
            description=description,
            field_updates=(("gain", gain), ("freq", freq), ("ro_length", window)),
        )
    ]
