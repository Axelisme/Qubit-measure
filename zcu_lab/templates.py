"""Persistent module/waveform creation templates, retained across reloads.

Only Expr seeds evaluate; ordinary strings, numbers and bools remain literal.
Slot seeds retain library links. The composition root injects TEMPLATES once
into its measure Registry. This module does not register anything at import time.
Placeholder names are lab declarations, not framework defaults. Callers must
supply Template.bindings or register defaults through the startup context.
"""

from __future__ import annotations

from zcu_tools.cfg_model import (
    BathResetSpec,
    CZGateSpec,
    Expr,
    GaussWaveformCfg,
    MuxHeraldResetSpec,
    MuxReadoutSpec,
    PulseReadoutSpec,
    PulseResetSpec,
    PulseSpec,
    Slot,
    TemplateDef,
    TemplateSeed,
    TwoPulseResetSpec,
)

_QUBIT_FREQ = Expr("{qubit}.freq")
_QUBIT_CH = Expr("{qubit}.wiring.ch")
_RESONATOR_FREQ = Expr("{resonator}.freq")
_RESONATOR_CH = Expr("{resonator}.wiring.ch")
_RESONATOR_RO_CH = Expr("{resonator}.wiring.ro_ch")

# Time the pulse covers on each side of the ADC window.
_READOUT_WINDOW_EDGE_MARGIN_US = 0.015
READOUT_LENGTH_MARGIN_US = 2 * _READOUT_WINDOW_EDGE_MARGIN_US
READOUT_PULSE_LENGTH_US = 1.0
READOUT_ADC_WINDOW_US = READOUT_PULSE_LENGTH_US - READOUT_LENGTH_MARGIN_US
_READOUT_TRIGGER_OFFSET = Expr(
    f"{{resonator}}.time_of_fly + {_READOUT_WINDOW_EDGE_MARGIN_US}"
)


def pulse(
    *,
    freq: TemplateSeed = _QUBIT_FREQ,
    ch: TemplateSeed = _QUBIT_CH,
    gain: TemplateSeed = 0.1,
    length: TemplateSeed = 5.1,
    at: str = "",
) -> dict[str, TemplateSeed]:
    """Return partial pulse seeds relative to a persistent module root.

    ``freq`` is MHz, ``ch`` is a generator channel or None to leave it blank and
    required, ``gain`` is normalized amplitude, and ``length`` is waveform
    duration in us. ``at`` is an optional
    dotted path to the pulse section; an empty path seeds a root PulseSpec.
    The Nyquist zone is 2 and the waveform style is explicitly const, preserving
    the legacy creation value without adding a persistent Spec default.
    No library lookup or evaluation occurs here.
    Wrap expressions in Expr; ordinary strings, including those starting with
    ``$``, are literal values. Both string kinds may use ``{qubit}`` and
    ``{resonator}``; TemplateDef validates and expands these placeholders.
    Seed paths and value compatibility are checked by the consuming catalog.
    """
    prefix = f"{at}." if at else ""
    return {
        f"{prefix}freq": freq,
        f"{prefix}ch": ch,
        f"{prefix}nqz": 2,
        f"{prefix}gain": gain,
        f"{prefix}waveform.style": "const",
        f"{prefix}waveform.length": length,
    }


def ro(
    *,
    freq: TemplateSeed = _RESONATOR_FREQ,
    gen_ch: TemplateSeed = _RESONATOR_CH,
    ro_ch: TemplateSeed = _RESONATOR_RO_CH,
    ro_length: TemplateSeed = READOUT_ADC_WINDOW_US,
    trig_offset: TemplateSeed = _READOUT_TRIGGER_OFFSET,
    at: str = "",
) -> dict[str, TemplateSeed]:
    """Return partial flat readout seeds beneath the optional dotted path ``at``.

    ``freq`` is the shared generator/ADC frequency in MHz. ``gen_ch`` and
    ``ro_ch`` select generator and ADC channels. ``ro_length`` and
    ``trig_offset`` are us. Waveform, gain and Nyquist zone remain caller-owned.
    The default ADC window is 0.97 us. The default trigger offset is the
    resonator time of flight plus 0.015 us; missing calibration remains Invalid
    in the consumer.
    Expr seeds evaluate only in the consuming Form. Ordinary strings are literal;
    TemplateDef validates and expands ``{qubit}`` and ``{resonator}`` placeholders.
    This helper does not evaluate or read a library. The consuming catalog checks
    seed paths and value compatibility.
    """
    prefix = f"{at}." if at else ""
    return {
        f"{prefix}freq": freq,
        f"{prefix}gen_ch": gen_ch,
        f"{prefix}ro_ch": ro_ch,
        f"{prefix}ro_length": ro_length,
        f"{prefix}trig_offset": trig_offset,
    }


# Insertion order preserves library creation menus.
TEMPLATES: dict[str, TemplateDef] = {
    "waveform:gauss": TemplateDef(GaussWaveformCfg, "Gaussian envelope", {}),
    "res_probe": TemplateDef(
        PulseSpec,
        "Resonator probe",
        pulse(
            freq=Expr("{resonator}.freq"),
            ch=Expr("{resonator}.wiring.ch"),
            gain=0.05,
            length=1.0,
        ),
        default_name="{resonator}.res_probe",
    ),
    "readout": TemplateDef(
        PulseReadoutSpec,
        "Pulse readout",
        {
            **ro(),
            "nqz": 2,
            "gain": 0.1,
            "waveform.style": "const",
            "waveform.length": READOUT_PULSE_LENGTH_US,
        },
        default_name="{resonator}.readout_rf",
    ),
    "readout_dpm": TemplateDef(
        PulseReadoutSpec,
        "Optimized readout (DPM)",
        {
            **ro(
                freq=Expr("{qubit}.ext.best_ro_freq"),
                ro_length=Expr("{qubit}.ext.best_ro_length"),
            ),
            "nqz": 2,
            "gain": Expr("{qubit}.ext.best_ro_gain"),
            "waveform.style": "const",
            "waveform.length": Expr(
                f"{{qubit}}.ext.best_ro_length + {READOUT_LENGTH_MARGIN_US}"
            ),
        },
        default_name="{resonator}.readout_dpm",
    ),
    "qub_probe": TemplateDef(
        PulseSpec,
        "Qubit probe pulse",
        pulse(length=1.0),
        # Flux workflows look up this name for their probe.
        default_name="{qubit}.qub_probe",
    ),
    "pi_pulse": TemplateDef(
        PulseSpec, "Pi pulse", pulse(), default_name="{qubit}.pi_amp"
    ),
    "pi2_pulse": TemplateDef(
        PulseSpec, "Pi/2 pulse", pulse(), default_name="{qubit}.pi2_amp"
    ),
    "reset": TemplateDef(
        PulseResetSpec,
        "Pulse reset",
        pulse(gain=0.2, length=1.0, at="pulse_cfg"),
        default_name="{qubit}.reset_10",
    ),
    "flux_reset": TemplateDef(
        PulseResetSpec,
        "Flux reset",
        pulse(
            freq=0.0,
            ch=Expr("{qubit}.wiring.lo_flux_ch"),
            gain=Expr("{qubit}.ext.flux_reset_gain"),
            length=Expr("{qubit}.ext.flux_reset_length"),
            at="pulse_cfg",
        ),
        default_name="{qubit}.flux_reset",
    ),
    "two_pulse_reset": TemplateDef(
        TwoPulseResetSpec,
        "Two-pulse reset",
        {
            # The tones overlap, so they need two different lines; the user picks both.
            **pulse(ch=None, gain=0.2, length=1.0, at="pulse1_cfg"),
            **pulse(ch=None, gain=0.2, length=1.0, at="pulse2_cfg"),
        },
        default_name="{qubit}.reset_120",
    ),
    "bath_reset": TemplateDef(
        BathResetSpec,
        "Bath reset",
        {
            **pulse(
                freq=Expr("{resonator}.freq"),
                ch=Expr("{resonator}.wiring.ch"),
                gain=0.1,
                length=1.0,
                at="cavity_tone_cfg",
            ),
            **pulse(gain=0.2, length=1.0, at="qubit_tone_cfg"),
            "pi2_cfg": Slot("{qubit}.module.x90"),
        },
        default_name="{qubit}.reset_bath",
    ),
    # Two-qubit experiments keep only the shots that start in gg.
    "mux_herald": TemplateDef(
        MuxHeraldResetSpec,
        "Mux herald (keep gg)",
        {
            "readout": Slot("{mux}.module.readout"),
            # Positions in the full mux readout; edit them if the pair is not 0 and 1.
            "keep.0": "g",
            "keep.1": "g",
        },
        default_name="{mux}.herald_gg",
    ),
    "cz_gate": TemplateDef(
        CZGateSpec,
        "CZ gate",
        {
            "qubit1": "{qubit1}",
            "qubit2": "{qubit2}",
            "pulse_qubit1.ch": Expr("{qubit1}.wiring.ch"),
            "pulse_qubit1.waveform.style": "cosine",
            "pulse_qubit2.ch": Expr("{qubit2}.wiring.ch"),
            "pulse_qubit2.waveform.style": "cosine",
            "correction_qubit1_deg": None,
            "correction_qubit2_deg": None,
        },
        default_name="{coupler}.cz",
    ),
    "flux_pulse": TemplateDef(
        PulseSpec,
        "Flux pulse",
        {
            "ch": Expr("{qubit}.wiring.lo_flux_ch"),
            "freq": 0.0,
            "gain": 1.0,
            "nqz": 2,
            "waveform.style": "const",
            "waveform.length": 1.0,
        },
        default_name="{qubit}.flux_pulse",
    ),
    "pulse:blank": TemplateDef(
        PulseSpec,
        "Blank: pulse",
        {
            "nqz": 1,
            "phase": 0.0,
            "pre_delay": 0.0,
            "post_delay": 0.0,
            "waveform.style": "const",
        },
    ),
    # Blank templates leave required channels, amplitudes and durations unfilled.
    "readout/mux:blank": TemplateDef(
        MuxReadoutSpec,
        "Blank: readout/mux",
        {
            "nqz": 1,
            "pre_delay": 0.0,
            "post_delay": 0.0,
            # None overrides the Spec default so uncalibrated timing stays required.
            "trig_offset": None,
        },
        default_name="{mux}.readout_rf",
    ),
}
