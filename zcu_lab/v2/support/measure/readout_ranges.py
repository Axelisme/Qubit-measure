"""Shared readout range defaults from the point captured at Open or Reset."""

from __future__ import annotations

from typing import TYPE_CHECKING

from zcu_tools.cfg_model import Expr, FieldMeta, PulseReadoutSpec, Range

from zcu_lab.templates import READOUT_ADC_WINDOW_US

from .seed_metadata import seed_metadata

if TYPE_CHECKING:
    from collections.abc import Mapping

    from zcu_tools.gui.form import FormWritePath
    from zcu_tools.gui.form_adapter import FormContext

_READOUT = "$resonator.module.readout"
_GAIN = f"{_READOUT}.gain"
_LENGTH_FALLBACK = (0.5, 5.0)


def gain_sweep_range(
    ctx: FormContext, *, fallback: tuple[float, float], expts: int
) -> Range:
    """Seed `expts` gain points from 0.5g to 1.41g, clipped to [-1, 1].

    Read g from the captured pulse readout, preserving its sign and endpoint
    order. Use the caller's (start, stop) fallback for an unavailable slot or
    zero gain. A slot referring to a different module type raises TypeError.
    """
    return Range(*_gain_bounds(ctx, fallback), expts=expts)


def length_sweep_range(ctx: FormContext, *, expts: int) -> Range:
    """Seed `expts` points from 1/4 to 4 times the captured ADC window in µs.

    Use 0.5–5.0 µs if no readout slot is available in `ctx`.
    """
    return Range(*_length_bounds(ctx), expts=expts)


def freq_sweep_range(ctx: FormContext, *, kappa_halfwidth: float, expts: int) -> Range:
    """Seed `expts` frequency points in MHz, with half-width `kappa_halfwidth` × κ.

    Center on the captured readout frequency, or `$resonator.freq` if the
    readout slot is unavailable. The form leaves both endpoints blank when
    it cannot resolve `$resonator.kappa`.
    """
    return Range(*_freq_bounds(ctx, kappa_halfwidth), expts=expts)


def auto_freq_range(ctx: FormContext) -> dict[str, Expr | float]:
    """Return Form seeds `start` and `stop` in MHz at center ± κ.

    Read the center from the readout slot in ctx's Open or Reset capture,
    or use `$resonator.freq` when the slot is missing. Unresolved expressions,
    including missing κ, leave the endpoints blank in the form.
    """
    start, stop = _freq_bounds(ctx, 1.0)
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


def _freq_bounds(ctx: FormContext, kappa_halfwidth: float) -> tuple[Expr, Expr]:
    center = f"{_READOUT}.freq" if ctx.has(_READOUT) else "$resonator.freq"
    halfwidth = f"{kappa_halfwidth} * $resonator.kappa"
    return Expr(f"({center}) - ({halfwidth})"), Expr(f"({center}) + ({halfwidth})")


def fixed_readout_gain(ctx: FormContext) -> Expr | float:
    """Seed the signed pulse readout gain, or 0.1 without a slot or at zero gain.

    A captured slot referring to a different module type raises TypeError.
    """
    return Expr(_GAIN) if _has_nonzero_gain(ctx) else 0.1


def fixed_readout_window(ctx: FormContext) -> Expr | float:
    """Seed the ADC window in µs from the captured readout or its template."""
    return Expr(f"{_READOUT}.ro_length") if ctx.has(_READOUT) else READOUT_ADC_WINDOW_US


def readout_fallback_seed_metadata(
    *,
    gain: Range | Mapping[str, Expr | float] | None = None,
    length: Range | Mapping[str, Expr | float] | None = None,
    readout_gain: Expr | float | None = None,
    readout_length: Expr | float | None = None,
) -> dict[FormWritePath, FieldMeta]:
    """Describe literal fallbacks returned by the readout default helpers.

    Pass the nodes placed at the corresponding root Form paths: a Range for
    a sweep, or a mapping with `start` and `stop` from the continuous auto range
    helpers. Only literal endpoints and fixed values are marked uncalibrated;
    omitted arguments and expressions produce no metadata. Attach the result
    with with_seed_metadata.
    """
    metadata: dict[FormWritePath, FieldMeta] = {}
    for name, sweep, unit, condition in (
        ("gain", gain, "a.u.", "readout gain is zero or the module is missing"),
        ("length", length, "µs", "the readout module is missing"),
    ):
        if sweep is None:
            continue
        if isinstance(sweep, Range):
            start, stop = sweep.start, sweep.stop
        else:
            start, stop = sweep["start"], sweep["stop"]
            if name == "length":
                condition = "readout gain is zero or the module is missing"
        for endpoint, value in (("start", start), ("stop", stop)):
            if value is not None and not isinstance(value, Expr):
                metadata[(name, endpoint)] = seed_metadata(
                    f"{value:g} {unit} when {condition}; operator confirmation required.",
                    fallback=True,
                )
    if readout_gain is not None and not isinstance(readout_gain, Expr):
        metadata[("readout_gain",)] = seed_metadata(
            f"{readout_gain:g} a.u. when readout gain is zero or the module is missing; "
            "operator confirmation required.",
            fallback=True,
        )
    if readout_length is not None and not isinstance(readout_length, Expr):
        metadata[("readout_length",)] = seed_metadata(
            f"Readout template ADC window {readout_length:g} µs when the module is missing; "
            "operator confirmation required.",
            fallback=True,
        )
    return metadata


def _has_nonzero_gain(ctx: FormContext) -> bool:
    parameters = ctx.parameters
    if parameters is None or not ctx.has(_READOUT):
        return False
    readout = parameters.library.module_spec(parameters.library_key(_READOUT))
    if not isinstance(readout, PulseReadoutSpec):
        raise TypeError("Resonator readout slot must reference a PulseReadoutSpec")
    return readout.gain != 0
