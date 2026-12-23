"""Persistent module Specs and materialized Cfgs, without program execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from math import isfinite
from typing import Annotated, Literal, Protocol

from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    TypeAdapter,
    field_validator,
)
from qick.asm_v2 import QickParam

from .base import ConfigBase
from .classifier import ReadoutClassifier
from .field_meta import FieldMeta
from .gain import Gain
from .module_metadata import ModuleMetadata
from .waveform import ArbWaveformCfg, WaveformCfg, WaveformSpec


class _ModuleFields(ConfigBase):
    """Module family tag and metadata not used during execution."""

    type: str
    metadata: ModuleMetadata = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )


class AbsModuleCfg(_ModuleFields, ABC):
    """Materialized module parameters; mutation validates assignments."""

    @abstractmethod
    def set_param(self, name: str, value: float | QickParam) -> None:
        """Update a family-specific knob; unsupported names or values raise ValueError."""


class _PulseFields[WaveformT](_ModuleFields):
    """Pulse waveform and scalar knobs shared by persistent and materialized schemas.

    type is pulse. ch is the explicit generator channel; nqz is Nyquist zone 1
    or 2. freq and mixer_freq are MHz, phase is degrees,
    gain is the DAC full-scale fraction in a.u., within [-1, 1],
    and pre_delay/post_delay are µs. freq, phase, gain and delays accept QICK
    sweeps. Optional mixer_freq configures mixing; None leaves it unspecified.
    Readout-channel matching is supplied at runtime, not persisted.
    """

    type: Literal["pulse"] = "pulse"
    waveform: Annotated[WaveformT, FieldMeta(label="Waveform")]
    ch: Annotated[int, FieldMeta(label="Gen ch")]
    freq: Annotated[
        float | QickParam, FieldMeta(label="Frequency", unit="MHz", decimals=3)
    ]
    gain: Annotated[Gain | QickParam, FieldMeta(label="Gain", unit="a.u.", decimals=4)]
    nqz: Annotated[Literal[1, 2], FieldMeta(label="NQZ", group="Advanced")]
    phase: Annotated[
        float | QickParam,
        FieldMeta(label="Phase", unit="deg", decimals=2, group="Advanced"),
    ] = 0.0
    pre_delay: Annotated[
        float | QickParam,
        FieldMeta(label="Pre-delay", unit="µs", decimals=3, group="Advanced"),
    ] = 0.0
    post_delay: Annotated[
        float | QickParam,
        FieldMeta(label="Post-delay", unit="µs", decimals=3, group="Advanced"),
    ] = 0.0
    mixer_freq: Annotated[
        float | None,
        FieldMeta(label="Mixer freq", unit="MHz", decimals=3, group="Advanced"),
    ] = None


class PulseSpec(_PulseFields[str | WaveformSpec]):
    """Persistent pulse; waveform is a concrete library key or inline WaveformSpec."""


class PulseCfg(_PulseFields[WaveformCfg], AbsModuleCfg):
    """Materialized pulse; waveform is an expanded, validated WaveformCfg."""

    def set_param(self, name: str, value: float | QickParam) -> None:
        """Set gain/freq/phase or delegate length to the waveform; otherwise raise ValueError."""
        if name == "length":
            self.waveform.set_param(name, value)
        elif name in {"gain", "freq", "phase"}:
            setattr(self, name, value)
        else:
            raise ValueError(f"Unknown parameter: {name}")


class AbsReadoutCfg(AbsModuleCfg):
    """Materialized readout family with generator-driven acquisition."""


class _PulseReadoutFields[WaveformT](_ModuleFields):
    """Independent generator and ADC settings for type readout/pulse.

    gen_ch selects the generator and ro_ch the ADC. nqz is Nyquist zone 1 or 2.
    freq is the shared generator/ADC frequency in MHz; mixer_freq is an optional
    generator mixer frequency in MHz. Gain is the DAC full-scale fraction in
    a.u., within [-1, 1]. Phase is degrees.
    pre_delay/post_delay are generator delays in µs; ro_length is the integration
    window in µs and trig_offset is the trigger delay in µs. Frequency, gain,
    phase and timing accept QICK sweeps in materialized cfgs, not persistent Specs.
    classifier stores offset-free normalized ADC calibration; None means no
    calibration is available. The readout module does not apply classification.
    weights is an optional arb asset of complex I/Q weights applied to each ADC
    sample before integration, starting at the ADC window; None integrates the
    window uniformly. A None value is not written to files.
    """

    type: Literal["readout/pulse"] = "readout/pulse"
    waveform: Annotated[WaveformT, FieldMeta(label="Waveform")]
    gen_ch: Annotated[int, FieldMeta(label="Gen ch")]
    freq: Annotated[
        float | QickParam, FieldMeta(label="Frequency", unit="MHz", decimals=3)
    ]
    gain: Annotated[Gain | QickParam, FieldMeta(label="Gain", unit="a.u.", decimals=4)]
    ro_ch: Annotated[int, FieldMeta(label="RO ch")]
    ro_length: Annotated[
        float | QickParam, FieldMeta(label="RO length", unit="µs", decimals=3)
    ]
    trig_offset: Annotated[
        float | QickParam, FieldMeta(label="Trig offset", unit="µs", decimals=3)
    ] = 0.0
    classifier: Annotated[
        ReadoutClassifier | None, FieldMeta(label="Classifier", group="Advanced")
    ] = None
    weights: Annotated[
        ArbWaveformCfg | None, FieldMeta(label="Weights", group="Advanced")
    ] = Field(default=None, exclude_if=lambda value: value is None)
    nqz: Annotated[Literal[1, 2], FieldMeta(label="NQZ", group="Advanced")]
    phase: Annotated[
        float | QickParam,
        FieldMeta(label="Phase", unit="deg", decimals=2, group="Advanced"),
    ] = 0.0
    mixer_freq: Annotated[
        float | None,
        FieldMeta(label="Mixer freq", unit="MHz", decimals=3, group="Advanced"),
    ] = None
    pre_delay: Annotated[
        float | QickParam,
        FieldMeta(label="Pre-delay", unit="µs", decimals=3, group="Advanced"),
    ] = 0.0
    post_delay: Annotated[
        float | QickParam,
        FieldMeta(label="Post-delay", unit="µs", decimals=3, group="Advanced"),
    ] = 0.0


class PulseReadoutSpec(_PulseReadoutFields[str | WaveformSpec]):
    """Persistent readout; waveform is a concrete key or inline WaveformSpec."""


class PulseReadoutCfg(_PulseReadoutFields[WaveformCfg], AbsReadoutCfg):
    """Materialized readout; waveform is an expanded, validated WaveformCfg."""

    def set_param(self, name: str, value: float | QickParam) -> None:
        """Set freq (MHz), gain, phase (deg), length or ro_length (µs); otherwise raise ValueError.

        freq supplies both generator and ADC. Waveform length restrictions apply.
        """
        if name == "length":
            self.waveform.set_param(name, value)
        elif name in {"freq", "gain", "phase", "ro_length"}:
            setattr(self, name, value)
        else:
            raise ValueError(f"Unknown parameter: {name}")


class MuxReadoutTone(ConfigBase):
    """One ordered, numeric DAC tone and its explicit logical ADC channel.

    freq is finite absolute MHz (negative values are permitted), gain is finite
    DAC full-scale fraction in a.u., within [-1, 1], phase is any finite degree value, and ro_ch
    is a nonnegative integer, never bool. Equal frequencies are permitted. Tone
    order, not frequency or channel order, defines identity. label is optional
    display text, defaults to the empty string, and may repeat; it is not a
    component identity and program execution does not interpret it. No rescaling
    occurs; the author owns summed-signal headroom. classifier stores optional
    offset-free normalized ADC calibration; None means no calibration is
    available. The module itself does not apply classification.
    """

    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    freq: Annotated[float, FieldMeta(label="Frequency", unit="MHz")]
    gain: Annotated[Gain, FieldMeta(label="Gain", unit="a.u.")]
    phase: Annotated[float, FieldMeta(label="Phase", unit="deg")] = 0.0
    ro_ch: Annotated[int, Field(ge=0)]
    label: str = ""
    classifier: Annotated[
        ReadoutClassifier | None, FieldMeta(label="Classifier", group="Advanced")
    ] = None


class _MuxReadoutFields(_ModuleFields):
    """Numeric readout/mux settings shared by persistent Spec and runtime cfg.

    gen_ch is the explicit nonnegative integer generator channel (not bool).
    nqz must be integer 1 or 2, and mixer_freq is required finite MHz. tones is
    an ordered list of 1..8 MuxReadoutTone values, each carrying its own ro_ch.
    length is the common positive const-playback duration in µs; ro_length is
    the common positive ADC window in µs. pre_delay/post_delay bracket playback,
    and trig_offset delays the common ADC trigger, all finite nonnegative µs.
    Metadata and tone labels are display-only. Execution
    fields accept only numeric scalars, not references, expressions, waveforms,
    QICK sweeps or register words.
    """

    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    type: Literal["readout/mux"] = "readout/mux"
    gen_ch: Annotated[int, Field(ge=0)]
    nqz: Literal[1, 2]
    mixer_freq: Annotated[float, FieldMeta(label="Mixer freq", unit="MHz", decimals=3)]
    tones: Annotated[
        list[MuxReadoutTone],
        Field(min_length=1, max_length=8),
        FieldMeta(element_label="label"),
    ]
    length: Annotated[
        float, Field(gt=0), FieldMeta(label="Length", unit="µs", decimals=3)
    ]
    ro_length: Annotated[
        float, Field(gt=0), FieldMeta(label="RO length", unit="µs", decimals=3)
    ]
    pre_delay: Annotated[float, Field(ge=0), FieldMeta(unit="µs")] = 0.0
    post_delay: Annotated[float, Field(ge=0), FieldMeta(unit="µs")] = 0.0
    trig_offset: Annotated[float, Field(ge=0), FieldMeta(unit="µs")] = 0.0

    @field_validator("nqz", mode="before")
    @classmethod
    def _integer_nqz(cls, value: object) -> object:
        # Literal validation alone accepts True and 1.0 as zone 1.
        if type(value) is not int:
            raise ValueError("nqz must be integer 1 or 2, not bool or float")
        return value


class MuxReadoutSpec(_MuxReadoutFields):
    """Persistent numeric mux module; only the entire module may use a library key."""


class MuxReadoutCfg(_MuxReadoutFields, AbsReadoutCfg):
    """Materialized numeric mux module with no assets, resolver or runtime objects."""

    def set_param(self, name: str, value: float | QickParam) -> None:
        """Reject every knob with ValueError; rebuild numeric cfg and program instead."""
        raise ValueError(
            f"MuxReadout does not support set_param({name!r}, {value!r}); "
            "rebuild numeric cfg and program instead"
        )


class AbsResetCfg(AbsModuleCfg):
    """Materialized reset family, with one, two, or bath pulse content."""


class _PulseResetFields(_ModuleFields):
    """One-pulse reset family; type is reset/pulse."""

    type: Literal["reset/pulse"] = "reset/pulse"


class PulseResetSpec(_PulseResetFields):
    """Persistent one-pulse reset; pulse_cfg is a concrete key or inline PulseSpec."""

    pulse_cfg: Annotated[str | PulseSpec, FieldMeta(label="Pulse")]


class PulseResetCfg(_PulseResetFields, AbsResetCfg):
    """Materialized one-pulse reset; pulse_cfg is an expanded PulseCfg."""

    pulse_cfg: PulseCfg

    def set_param(self, name: str, value: float | QickParam) -> None:
        """Delegate the knob to the pulse, including its units and ValueError failures."""
        self.pulse_cfg.set_param(name, value)


class _TwoPulseResetFields(_ModuleFields):
    """Two-pulse reset family; type is reset/two_pulse."""

    type: Literal["reset/two_pulse"] = "reset/two_pulse"


class TwoPulseResetSpec(_TwoPulseResetFields):
    """Persistent two-pulse reset; pulse1_cfg/pulse2_cfg are keys or inline PulseSpecs."""

    pulse1_cfg: Annotated[str | PulseSpec, FieldMeta(label="Pulse 1")]
    pulse2_cfg: Annotated[str | PulseSpec, FieldMeta(label="Pulse 2")]


class TwoPulseResetCfg(_TwoPulseResetFields, AbsResetCfg):
    """Materialized two-pulse reset; pulse1_cfg/pulse2_cfg are expanded PulseCfgs."""

    pulse1_cfg: PulseCfg
    pulse2_cfg: PulseCfg

    def set_param(self, name: str, value: float | QickParam) -> None:
        """Set gain1/freq1, gain2/freq2, or length on both pulses; otherwise raise ValueError."""
        if name in ["gain1", "freq1"]:
            self.pulse1_cfg.set_param(name.replace("1", ""), value)
        elif name in ["gain2", "freq2"]:
            self.pulse2_cfg.set_param(name.replace("2", ""), value)
        elif name == "length":
            self.pulse1_cfg.set_param("length", value)
            self.pulse2_cfg.set_param("length", value)
        else:
            raise ValueError(f"Unknown parameter: {name}")


class _BathResetFields(_ModuleFields):
    """Bath reset family; type is reset/bath."""

    type: Literal["reset/bath"] = "reset/bath"


class BathResetSpec(_BathResetFields):
    """Persistent bath reset; cavity_tone_cfg/qubit_tone_cfg/pi2_cfg are keys or PulseSpecs."""

    cavity_tone_cfg: Annotated[str | PulseSpec, FieldMeta(label="Cavity Tone")]
    qubit_tone_cfg: Annotated[str | PulseSpec, FieldMeta(label="Qubit Tone")]
    pi2_cfg: Annotated[str | PulseSpec, FieldMeta(label="Pi/2 Pulse")]


class BathResetCfg(_BathResetFields, AbsResetCfg):
    """Materialized bath reset; all three children are expanded PulseCfgs."""

    cavity_tone_cfg: PulseCfg
    qubit_tone_cfg: PulseCfg
    pi2_cfg: PulseCfg

    def set_param(self, name: str, value: float | QickParam) -> None:
        """Set qub_gain/freq/length, res_gain/freq/length, or pi2_phase.

        Qubit/cavity knobs delegate to the corresponding tone; pi2_phase sets the
        third pulse's phase in degrees. Unsupported names/values raise ValueError.
        """
        if name in ["qub_gain", "qub_freq"]:
            self.qubit_tone_cfg.set_param(name.replace("qub_", ""), value)
        elif name in ["res_gain", "res_freq"]:
            self.cavity_tone_cfg.set_param(name.replace("res_", ""), value)
        elif name == "qub_length":
            self.qubit_tone_cfg.set_param("length", value)
        elif name == "res_length":
            self.cavity_tone_cfg.set_param("length", value)
        elif name == "pi2_phase":
            self.pi2_cfg.set_param("phase", value)
        else:
            raise ValueError(f"Unknown parameter: {name}")


type ReadoutSpec = Annotated[
    PulseReadoutSpec | MuxReadoutSpec, Field(discriminator="type")
]
type ReadoutCfg = Annotated[
    PulseReadoutCfg | MuxReadoutCfg, Field(discriminator="type")
]
type ResetSpec = Annotated[
    PulseResetSpec | TwoPulseResetSpec | BathResetSpec,
    Field(discriminator="type"),
]
type ResetCfg = Annotated[
    PulseResetCfg | TwoPulseResetCfg | BathResetCfg,
    Field(discriminator="type"),
]
type HeraldState = Literal["g", "e", "other"]
type PrepareSpec = Annotated[PulseSpec | ResetSpec, Field(discriminator="type")]
type PrepareCfg = Annotated[PulseCfg | ResetCfg, Field(discriminator="type")]


class _HeraldResetFields[ReadoutT, PrepareT](_ModuleFields):
    type: Literal["reset/herald"] = "reset/herald"
    readout: ReadoutT
    keep: HeraldState
    prepare: PrepareT | None = None


class HeraldResetSpec(_HeraldResetFields[str | PulseReadoutSpec, str | PrepareSpec]):
    """Select one pulse-readout state. Readout and optional preparation are keys or inline Specs."""


class _AbsHeraldResetCfg(AbsModuleCfg):
    def set_param(self, name: str, value: float | QickParam) -> None:
        """Reject every sweep knob; a herald reset has no tunable playback parameters."""
        raise ValueError(f"{self.type} does not support parameter {name!r}={value!r}")


class HeraldResetCfg(
    _HeraldResetFields[PulseReadoutCfg, PrepareCfg], _AbsHeraldResetCfg
):
    """Use the resolved pulse readout; keep g/e/other. Run prepare first if present."""


def _mux_tone_positions(value: object) -> dict[int, object]:
    """Convert quoted decimal keys to positions without coercion or key collisions."""
    positions: dict[int, object] = {}
    for key, state in TypeAdapter(dict[object, object]).validate_python(value).items():
        if type(key) is int and key >= 0:
            index = key
        elif isinstance(key, str) and key.isascii() and key.isdecimal():
            index = int(key)
        else:
            raise ValueError(
                f"keep tone {key!r}: expected a non-negative decimal string"
            )
        if index in positions:
            raise ValueError(f"keep tone {key!r}: duplicate tone position {index}")
        positions[index] = state
    return positions


type MuxHeraldKeep = Annotated[
    dict[int, HeraldState], BeforeValidator(_mux_tone_positions)
]
type _DecimalPosition = Annotated[str, Field(pattern=r"^[0-9]+$")]


class _MuxHeraldResetFields[ReadoutT, KeepT, PrepareT](_ModuleFields):
    type: Literal["reset/mux_herald"] = "reset/mux_herald"
    readout: ReadoutT
    keep: KeepT
    prepare: PrepareT | None = None


class MuxHeraldResetSpec(
    _MuxHeraldResetFields[
        str | MuxReadoutSpec, dict[_DecimalPosition, HeraldState], str | PrepareSpec
    ]
):
    """Keep states by quoted non-negative decimal tone positions; readout and prepare can be keys or inline Specs."""


class MuxHeraldResetCfg(
    _MuxHeraldResetFields[MuxReadoutCfg, MuxHeraldKeep, PrepareCfg], _AbsHeraldResetCfg
):
    """Use the resolved mux readout; keep maps full tone positions to g/e/other. Run prepare first if present."""


type ResetWithHeraldSpec = Annotated[
    ResetSpec | HeraldResetSpec | MuxHeraldResetSpec, Field(discriminator="type")
]
type ResetWithHeraldCfg = Annotated[
    ResetCfg | HeraldResetCfg | MuxHeraldResetCfg, Field(discriminator="type")
]


class _CZGateFields[PulseT](_ModuleFields):
    """Two named component positions and their drive pulses.

    qubit1/qubit2 are the component names, in pulse order. The optional
    correction angles are virtual Z rotations in degrees after one CZ.
    None means that position's local Z correction has not been calibrated.
    """

    type: Literal["gate/cz"] = "gate/cz"
    qubit1: Annotated[str, Field(min_length=1, pattern=r"^[^.]+$")]
    qubit2: Annotated[str, Field(min_length=1, pattern=r"^[^.]+$")]
    pulse_qubit1: Annotated[PulseT, FieldMeta(label="Qubit 1 pulse")]
    pulse_qubit2: Annotated[PulseT, FieldMeta(label="Qubit 2 pulse")]
    correction_qubit1_deg: (
        Annotated[
            FiniteFloat,
            Field(strict=True),
            FieldMeta(label="Qubit 1 correction", unit="deg"),
        ]
        | None
    ) = None
    correction_qubit2_deg: (
        Annotated[
            FiniteFloat,
            Field(strict=True),
            FieldMeta(label="Qubit 2 correction", unit="deg"),
        ]
        | None
    ) = None


class CZGateSpec(_CZGateFields[PulseSpec]):
    """Persistent CZ gate with two inline pulses. Each waveform may use a library key."""


class _TunablePulse(Protocol):
    @property
    def freq(self) -> float | QickParam: ...
    @property
    def gain(self) -> float | QickParam: ...
    @property
    def phase(self) -> float | QickParam: ...
    @property
    def pre_delay(self) -> float | QickParam: ...
    @property
    def post_delay(self) -> float | QickParam: ...

    def set_param(self, name: str, value: float | QickParam) -> None: ...


class CZGatePlaybackFields[PulseT](_CZGateFields[PulseT]):
    """CZ settings shared by core and native playback; pulses have resolved knobs."""

    # Keep the Protocol bound off the Pydantic model's schema parameters.
    def validate_pair[T: _TunablePulse](
        self: CZGatePlaybackFields[T],
        length_of: Callable[[T], float | QickParam | None],
    ) -> None:
        """Validate both pulses at construction, before set_param can apply sweeps.

        length_of reports each envelope length in µs, or None if its playback
        asset is missing. Raise ValueError naming non-scalar or non-finite
        knobs, non-positive known lengths, and mismatches in carrier,
        pre-delay or two known lengths. Asset read and format errors propagate.
        """
        first, second = self.pulse_qubit1, self.pulse_qubit2
        first_length = _validate_cz_pulse_and_get_length(
            first, "pulse_qubit1", length_of
        )
        second_length = _validate_cz_pulse_and_get_length(
            second, "pulse_qubit2", length_of
        )
        if first.freq != second.freq:
            raise ValueError("pulse_qubit2.freq must match pulse_qubit1.freq")
        if (
            first_length is not None
            and second_length is not None
            and first_length != second_length
        ):
            raise ValueError(
                "pulse_qubit2.waveform.length must match pulse_qubit1.waveform.length"
            )
        if first.pre_delay != second.pre_delay:
            raise ValueError("pulse_qubit2.pre_delay must match pulse_qubit1.pre_delay")

    def set_param[T: _TunablePulse](
        self: CZGatePlaybackFields[T], name: str, value: float | QickParam
    ) -> None:
        """Set both frequencies (MHz), both lengths (µs), or one gain (gain1/gain2).

        Values may be scalar or QICK sweeps. Unknown names and values rejected
        by the child pulse or its waveform raise ValueError.
        """
        if name in ("freq", "length"):
            # Prepare both updates before committing either in case one rejects the value.
            first = deepcopy(self.pulse_qubit1)
            second = deepcopy(self.pulse_qubit2)
            first.set_param(name, value)
            second.set_param(name, value)
            self.pulse_qubit1 = first
            self.pulse_qubit2 = second
        elif name == "gain1":
            self.pulse_qubit1.set_param("gain", value)
        elif name == "gain2":
            self.pulse_qubit2.set_param("gain", value)
        else:
            raise ValueError(f"Unknown CZ gate parameter: {name}")


def _validate_cz_pulse_and_get_length[T: _TunablePulse](
    pulse: T, field: str, length_of: Callable[[T], float | QickParam | None]
) -> float | None:
    for knob, value in (
        ("freq", pulse.freq),
        ("gain", pulse.gain),
        ("phase", pulse.phase),
        ("pre_delay", pulse.pre_delay),
        ("post_delay", pulse.post_delay),
    ):
        if not isinstance(value, float) or not isfinite(value):
            raise ValueError(f"{field}.{knob} must be a finite scalar")
    length = length_of(pulse)
    if length is None:
        return None
    if not isinstance(length, float) or not isfinite(length) or length <= 0:
        raise ValueError(f"{field}.waveform.length must be a finite positive scalar")
    return length


class CZGateCfg(CZGatePlaybackFields[PulseCfg], AbsModuleCfg):
    """Materialized CZ gate with resolved PulseCfgs and matching carrier and timing.

    Both pulse frequencies, gains, phases and delays must start as finite scalars.
    Frequency, positive envelope length and pre-delay must match; post-delays may differ.
    """

    def model_post_init(self, context: object) -> None:
        """Validate scalar playback knobs and compare resolved pulse lengths."""
        del context
        self.validate_pair(lambda pulse: pulse.waveform.length)


type ModuleSpec = Annotated[
    PulseSpec | ReadoutSpec | ResetWithHeraldSpec | CZGateSpec,
    Field(discriminator="type"),
]
type ModuleCfg = Annotated[
    PulseCfg | ReadoutCfg | ResetWithHeraldCfg | CZGateCfg, Field(discriminator="type")
]
