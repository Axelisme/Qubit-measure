"""Shared readout sweep defaults from the point captured at Open or Reset."""

from __future__ import annotations

from typing import TYPE_CHECKING

from zcu_tools.cfg_model import Expr, PulseReadoutSpec, Range

if TYPE_CHECKING:
    from zcu_tools.gui.form_adapter import FormContext

_READOUT = "$resonator.module.readout"
_GAIN = f"{_READOUT}.gain"


def gain_sweep_range(
    ctx: FormContext, *, fallback: tuple[float, float], expts: int
) -> Range:
    """Seed `expts` gain points from 0.5g to 1.41g, clipped to [-1, 1].

    Read g from the captured pulse readout, preserving its sign and endpoint
    order. Use the caller's (start, stop) fallback for an unavailable slot or
    zero gain. A slot referring to a different module type raises TypeError.
    """
    if not _has_nonzero_gain(ctx):
        return Range(*fallback, expts=expts)
    return Range(
        f"max(-1.0, min(1.0, 0.5 * {_GAIN}))",
        f"max(-1.0, min(1.0, 1.41 * {_GAIN}))",
        expts=expts,
    )


def length_sweep_range(ctx: FormContext, *, expts: int) -> Range:
    """Seed `expts` points from 1/4 to 4 times the captured ADC window in µs.

    Use 0.5–5.0 µs if no readout slot is available in `ctx`.
    """
    if not ctx.has(_READOUT):
        return Range(0.5, 5.0, expts=expts)
    return Range(f"0.25 * {_READOUT}.ro_length", f"4 * {_READOUT}.ro_length", expts)


def freq_sweep_range(ctx: FormContext, *, kappa_halfwidth: float, expts: int) -> Range:
    """Seed `expts` frequency points in MHz, with half-width `kappa_halfwidth` × κ.

    Center on the captured readout frequency, or `$resonator.freq` if the
    readout slot is unavailable. The form leaves both endpoints blank when
    it cannot resolve `$resonator.kappa`.
    """
    center = f"{_READOUT}.freq" if ctx.has(_READOUT) else "$resonator.freq"
    return Range.around(center, f"{kappa_halfwidth} * $resonator.kappa", expts)


def fixed_readout_gain(ctx: FormContext) -> Expr | float:
    """Seed the signed pulse readout gain, or 0.1 without a slot or at zero gain.

    A captured slot referring to a different module type raises TypeError.
    """
    return Expr(_GAIN) if _has_nonzero_gain(ctx) else 0.1


def _has_nonzero_gain(ctx: FormContext) -> bool:
    parameters = ctx.parameters
    if parameters is None or not ctx.has(_READOUT):
        return False
    readout = parameters.library.module_spec(parameters.library_key(_READOUT))
    if not isinstance(readout, PulseReadoutSpec):
        raise TypeError("Resonator readout slot must reference a PulseReadoutSpec")
    return readout.gain != 0
