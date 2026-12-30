"""Fixed-capture CZ gate seeds and Run-sourced writeback proposals."""

from collections.abc import Sequence
from typing import TypedDict, Unpack

from zcu_tools.cfg_model import ArbWaveformCfg as ArbWaveformSpec
from zcu_tools.cfg_model import (
    CZGateSpec,
    Expr,
    FlatTopWaveformSpec,
    Hidden,
    Range,
    Slot,
    Template,
    TemplateSeed,
    WaveformSpec,
)
from zcu_tools.gui.app.measure.adapter import ModuleWriteback, ParameterWriteback
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.program.v2 import CZGate, ModuleCfgFactory

from .paired_qubits import CapturedQubits


def captured_cz_gate(
    ctx: FormContext,
    qubits: CapturedQubits,
    *,
    cosine_fallback: bool = False,
    hide_swept_frequency: bool = False,
    gain_from_x180: bool = False,
) -> Slot | Template:
    """Seed the CZ gate from the fixed Open/Defaults capture.

    Get qubits via captured_qubits(ctx, require_coupler=True) unless the
    experiment allows an unbound coupler and passes cosine_fallback=True.
    An available slot must hold a CZ gate whose names match the captured
    Qubit1 and Qubit2 positions. Return its reference-only Slot. A mismatch
    raises ValueError with the position, actual name and expected binding.
    An incompatible family, missing capture or invalid source data also raises.

    By default, an unset or dangling slot leaves the required gate input
    blank. With cosine_fallback=True, use the lab's inline cz_gate template
    instead, including when the coupler is unbound. It supplies the qubit
    names, generator wiring and cosine shape; carrier, gain, NQZ, and
    duration are left blank, and both local Z corrections are null.
    gain_from_x180=True starts each template gain at that qubit's
    $qubitN.module.x180 gain / √2; a gain without that pulse stays blank.
    Set hide_swept_frequency only when Run or another Form field overwrites both
    frequencies. It hides the inline carriers without changing a captured reference.
    """
    parameters = ctx.parameters
    if parameters is None or (qubits.coupler is None and not cosine_fallback):
        raise ValueError("CZ gate requires a fixed capture with $coupler bound")
    seeds: dict[str, TemplateSeed] = {}
    if hide_swept_frequency:
        # ADR-0073: Hide both Run-overwritten carriers without copying the ref.
        seeds = {"pulse_qubit1.freq": Hidden(0.0), "pulse_qubit2.freq": Hidden(0.0)}
    slot = "$coupler.module.cz"
    if ctx.has(slot):
        gate = parameters.library.module_spec(parameters.library_key(slot))
        if not isinstance(gate, CZGateSpec):
            raise ValueError(f"{slot} must provide a gate/cz, got {gate.type!r}")
        for position, actual, expected in (
            ("qubit1", gate.qubit1, qubits.qubit1),
            ("qubit2", gate.qubit2, qubits.qubit2),
        ):
            if actual != expected:
                raise ValueError(
                    f"{slot}: {position} names {actual!r}; "
                    f"expected ${position}={expected!r}"
                )
    elif cosine_fallback:
        if gain_from_x180:
            for qubit in ("qubit1", "qubit2"):
                if ctx.has(f"${qubit}.module.x180"):
                    seeds[f"pulse_{qubit}.gain"] = Expr(
                        f"${qubit}.module.x180.gain / sqrt(2)"
                    )
        return Template(
            "cz_gate",
            set=seeds,
            bindings={"qubit1": qubits.qubit1, "qubit2": qubits.qubit2},
        )
    return Slot(slot, set=seeds)


def cz_frequency_range(ctx: FormContext, *, cycles: float, expts: int) -> Range:
    """Seed a sweep of the shared CZ carrier (MHz) around the captured gate's.

    It reaches cycles / gate length to each side, so a faster gate gets a wider
    window. Both endpoints stay blank without $coupler.module.cz or with an Arb
    pulse, whose length the library does not hold. Call captured_cz_gate first:
    it checks that the slot holds a CZ gate.
    """
    parameters = ctx.parameters
    if parameters is None or not ctx.has("$coupler.module.cz"):
        return Range(None, None, expts)
    waveforms = _gate_waveforms(parameters)
    if any(isinstance(waveform, ArbWaveformSpec) for waveform in waveforms):
        return Range(None, None, expts)
    # Both pulses of a CZ gate have the same frequency and length.
    pulse = "$coupler.module.cz.pulse_qubit1"
    return Range.around(f"{pulse}.freq", f"{cycles} / {pulse}.waveform.length", expts)


def cz_drive_frequency(ctx: FormContext) -> Expr | None:
    """Seed the shared CZ carrier (MHz) from the captured gate, or blank without one.

    Call captured_cz_gate first: it checks that the slot holds a CZ gate.
    """
    if not ctx.has("$coupler.module.cz"):
        return None
    # Both pulses of a CZ gate have the same frequency.
    return Expr("$coupler.module.cz.pulse_qubit1.freq")


def cz_probe_frequency_range(
    ctx: FormContext, *, halfwidth: float, expts: int
) -> Range:
    """Seed a spectroscopy sweep that reaches halfwidth (MHz) to each side of the gate.

    Both endpoints stay blank without $coupler.module.cz. Call captured_cz_gate
    first: it checks that the slot holds a CZ gate.
    """
    if not ctx.has("$coupler.module.cz"):
        return Range(None, None, expts)
    return Range.around("$coupler.module.cz.pulse_qubit1.freq", halfwidth, expts)


def cz_probe_gain_scale(ctx: FormContext) -> float:
    """Seed the factor on both CZ gains for spectroscopy.

    A captured gate returns the population after one full turn, which splits a
    spectroscopy dip in two, so it starts at half its gains. An inline gate
    starts at 1, because its gains are entered for the probe itself.
    """
    return 0.5 if ctx.has("$coupler.module.cz") else 1.0


def scale_cz_gains(gate: CZGate.Cfg, scale: float) -> CZGate.Cfg:
    """Return a copy of gate with both pulse gains multiplied by scale.

    Raises ValidationError if a gain then exceeds full scale.
    """
    first, second = gate.pulse_qubit1, gate.pulse_qubit2
    return gate.with_updates(
        pulse_qubit1={"gain": float(first.gain) * scale},
        pulse_qubit2={"gain": float(second.gain) * scale},
    )


def cz_duration_range(ctx: FormContext, *, expts: int) -> Range:
    """Seed a sweep of the CZ envelope length (µs), about three return periods long.

    It runs from 0.03 µs to three times the captured gate's length. With flat-top
    pulses it starts at least 10 ns above their rise and fall together. Both endpoints
    stay blank without $coupler.module.cz or with an Arb pulse, whose length
    cannot change; an Arb rise and fall leaves only the start blank. Call
    captured_cz_gate first: it checks that the slot holds a CZ gate.
    """
    parameters = ctx.parameters
    if parameters is None or not ctx.has("$coupler.module.cz"):
        return Range(None, None, expts)
    waveforms = _gate_waveforms(parameters)
    if any(isinstance(waveform, ArbWaveformSpec) for waveform in waveforms):
        return Range(None, None, expts)
    start: float | None = 0.03
    for waveform in waveforms:
        if not isinstance(waveform, FlatTopWaveformSpec):
            continue
        ramp = _resolved_waveform(parameters, waveform.raise_waveform)
        if isinstance(ramp, ArbWaveformSpec):
            start = None
        elif start is not None:
            # QICK rejects a flat part shorter than three generator clock cycles.
            start = max(start, float(ramp.length) + 0.01)
    # Both pulses of a CZ gate have the same length.
    return Range(
        start, Expr("3 * $coupler.module.cz.pulse_qubit1.waveform.length"), expts
    )


def cz_scale_range(ctx: FormContext, *, expts: int) -> Range:
    """Seed a sweep of one multiplier on both CZ gains, from no drive to 1.5.

    It stops earlier where the captured gate's larger |gain| would reach full scale:
    a gain of 0.8 stops at 1.25. Both endpoints stay blank without
    $coupler.module.cz. Call captured_cz_gate first: it checks that the slot holds
    a CZ gate.
    """
    if not ctx.has("$coupler.module.cz"):
        return Range(None, None, expts)
    qubit1, qubit2 = (f"abs($coupler.module.cz.pulse_qubit{n}.gain)" for n in (1, 2))
    # The 0.5 only avoids 1 / 0: gains below it can always reach 1.5.
    return Range(0.0, Expr(f"min(1.5, 1 / max({qubit1}, {qubit2}, 0.5))"), expts)


def _gate_waveforms(parameters: DocumentSetCapture) -> tuple[WaveformSpec, ...]:
    """Return the Qubit1 and Qubit2 envelopes of the captured CZ gate."""
    slot = "$coupler.module.cz"
    gate = parameters.library.module_spec(parameters.library_key(slot))
    if not isinstance(gate, CZGateSpec):
        raise ValueError(f"{slot} must provide a gate/cz, got {gate.type!r}")
    return tuple(
        _resolved_waveform(parameters, pulse.waveform)
        for pulse in (gate.pulse_qubit1, gate.pulse_qubit2)
    )


def _resolved_waveform(
    parameters: DocumentSetCapture, waveform: WaveformSpec | str
) -> WaveformSpec:
    """Follow a waveform's library key, if it is one."""
    if isinstance(waveform, str):
        return parameters.library.waveform_spec(waveform)
    return waveform


class _InitialSelection(TypedDict, total=False):
    selected: bool
    note: str | None


def cz_gate_writeback_items(
    gate: CZGate.Cfg,
    parameters: DocumentSetCapture,
    *,
    description: str,
    field_updates: Sequence[tuple[str, float]] = (),
    arb_waveform: ArbWaveformSpec | None = None,
    **initial_selection: Unpack[_InitialSelection],
) -> tuple[ModuleWriteback, ParameterWriteback]:
    """Propose the Run's gate at $coupler.cz and select it via $coupler.module.cz.

    gate is the native cfg actually played by this Run or restored from its
    record. field_updates replaces named Spec fields with fitted scalars in
    their working units (e.g. ("pulse_qubit2.phase", 120.0), in degrees).
    Other fields are retained, including corrections. Both child pulses are
    written inline; their source library keys are not retained. File-backed
    arb waveforms retain their logical data keys, not their playback paths.
    Pass arb_waveform to replace both child waveforms with the same new arb
    asset reference after projecting the Run gate. The caller supplies any
    asset publication; this helper neither reads nor writes assets.

    description labels the gate row. Pass selected and note to set both rows'
    initial checkbox state and explanation; defaults are selected and no note.
    parameters resolves the coupler alias from the same Run/Load capture.
    Source, update path and Spec validation failures
    propagate; a non-gate projection raises TypeError. Nothing is applied
    and the Run cfg, capture and update values are not modified.
    """
    spec = ModuleCfgFactory.to_spec(gate, field_updates=field_updates)
    if not isinstance(spec, CZGateSpec):
        raise TypeError("A native CZ gate must project to a gate/cz Spec")
    if arb_waveform is not None:
        spec = CZGateSpec.model_validate(
            {
                **spec.model_dump(),
                "pulse_qubit1": {
                    **spec.pulse_qubit1.model_dump(),
                    "waveform": arb_waveform,
                },
                "pulse_qubit2": {
                    **spec.pulse_qubit2.model_dump(),
                    "waveform": arb_waveform,
                },
            }
        )
    target = "$coupler.cz"
    return (
        ModuleWriteback(
            target_name=target,
            description=description,
            proposal=spec,
            **initial_selection,
        ),
        ParameterWriteback(
            target_name="$coupler.module.cz",
            description="Select CZ gate for downstream experiments",
            proposed_value=parameters.library_key(target),
            **initial_selection,
        ),
    )
