"""Shared readout range defaults from the point captured at Open or Reset."""

from __future__ import annotations

from typing import TYPE_CHECKING

from zcu_tools.cfg_model import Expr, PulseReadoutSpec, Range

if TYPE_CHECKING:
    from zcu_tools.gui.form_adapter import FormContext

_READOUT = "$resonator.module.readout"
_GAIN = f"{_READOUT}.gain"
_LENGTH_FALLBACK = (0.5, 5.0)
_SWEEP_EXPTS = 31
_KAPPA_HALFWIDTH = 1.0


def gain_sweep_range(ctx: FormContext, *, fallback: tuple[float, float]) -> Range:
    """Seed 31 gain points from 0.5g to 1.41g, clipped to [-1, 1].

    Read g from the captured pulse readout, preserving its sign and endpoint
    order. Use the caller's (start, stop) fallback for an unavailable slot or
    zero gain. A slot referring to a different module type raises TypeError.
    """
    return Range(*_gain_bounds(ctx, fallback), expts=_SWEEP_EXPTS)


def length_sweep_range(ctx: FormContext) -> Range:
    """Seed 31 points from 1/4 to 4 times the captured ADC window in µs.

    Use 0.5–5.0 µs if no readout slot is available in `ctx`.
    """
    return Range(*_length_bounds(ctx), expts=_SWEEP_EXPTS)


def freq_sweep_range(ctx: FormContext) -> Range:
    """Seed 31 frequency points in MHz with half-width κ.

    Center on the captured readout frequency, or `$resonator.freq` if the
    readout slot is unavailable. The form leaves both endpoints blank when
    it cannot resolve `$resonator.kappa`.
    """
    return Range(*_freq_bounds(ctx), expts=_SWEEP_EXPTS)


def auto_freq_range(ctx: FormContext) -> dict[str, Expr | float]:
    """Return Form seeds `start` and `stop` in MHz at center ± κ.

    Read the center from the readout slot in ctx's Open or Reset capture,
    or use `$resonator.freq` when the slot is missing. Unresolved expressions,
    including missing κ, leave the endpoints blank in the form.
    """
    start, stop = _freq_bounds(ctx)
    return {"start": start, "stop": stop}


def auto_gain_range(ctx: FormContext) -> dict[str, Expr | float]:
    """Return Form seeds `start` and `stop` at 0.5g and 1.41g, clipped to [-1, 1].

    Read g from the pulse readout in ctx's Open or Reset capture, preserving
    its sign and endpoint order. Use 0.01–1.0 for a missing slot or zero gain.
    A slot pointing to a different module type raises TypeError.
    """
    start, stop = _gain_bounds(ctx, (0.01, 1.0))
    return {"start": start, "stop": stop}


def auto_length_range(ctx: FormContext) -> dict[str, Expr | float]:
    """Return Form seeds `start` and `stop` in µs at ¼ and 4 times the ADC window.

    Read the window from the pulse readout in ctx's Open or Reset capture.
    Use 0.5–5.0 µs for a missing slot or zero gain. A slot pointing to a
    different module type raises TypeError.
    """
    start, stop = _length_bounds(ctx) if _has_nonzero_gain(ctx) else _LENGTH_FALLBACK
    return {"start": start, "stop": stop}


def auto_initial_values(ctx: FormContext) -> dict[str, Expr | None]:
    """Seed init_freq, init_gain and init_length from the captured pulse readout.

    Return three blank seeds for a missing slot or zero gain. A slot pointing
    to a different module type raises TypeError. Pass these keys into the Form
    tree so operators can change or clear the initial point independently.
    """
    if not _has_nonzero_gain(ctx):
        return {"init_freq": None, "init_gain": None, "init_length": None}
    return {
        "init_freq": Expr(f"{_READOUT}.freq"),
        "init_gain": Expr(_GAIN),
        "init_length": Expr(f"{_READOUT}.ro_length"),
    }


def _gain_bounds(
    ctx: FormContext, fallback: tuple[float, float]
) -> tuple[Expr | float, Expr | float]:
    if not _has_nonzero_gain(ctx):
        return fallback
    return (
        Expr(f"max(-1.0, min(1.0, 0.5 * {_GAIN}))"),
        Expr(f"max(-1.0, min(1.0, 1.41 * {_GAIN}))"),
    )


def _length_bounds(ctx: FormContext) -> tuple[Expr | float, Expr | float]:
    if not ctx.has(_READOUT):
        return _LENGTH_FALLBACK
    return Expr(f"0.25 * {_READOUT}.ro_length"), Expr(f"4 * {_READOUT}.ro_length")


def _freq_bounds(ctx: FormContext) -> tuple[Expr, Expr]:
    center = f"{_READOUT}.freq" if ctx.has(_READOUT) else "$resonator.freq"
    halfwidth = f"{_KAPPA_HALFWIDTH} * $resonator.kappa"
    return Expr(f"({center}) - ({halfwidth})"), Expr(f"({center}) + ({halfwidth})")


def _has_nonzero_gain(ctx: FormContext) -> bool:
    parameters = ctx.parameters
    if parameters is None or not ctx.has(_READOUT):
        return False
    readout = parameters.library.module_spec(parameters.library_key(_READOUT))
    if not isinstance(readout, PulseReadoutSpec):
        raise TypeError("Resonator readout slot must reference a PulseReadoutSpec")
    return readout.gain != 0
