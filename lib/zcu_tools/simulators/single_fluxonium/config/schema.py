"""Immutable single-qubit physical settings, units and wiring constraints.

These values describe one fluxonium, not a generic topology. Basis size and
solver accuracy are user choices; successful validation does not certify
convergence or the physical validity of a dispersive/Markov approximation.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

from zcu_tools.resources.simulation_schema import (
    ComplexCoefficient,
    Finite,
    Fluxonium,
    Index,
    Name,
    Nonnegative,
    Positive,
    Receiver,
    RoundPacing,
    Solver,
    Values,
)
from zcu_tools.simulators.telemetry import SummaryTelemetry, TelemetrySettings


class Chip(Values):
    """qubit: one fluxonium's energies/loss parameters; temperature_k: common K >=0.

    The qubit's full charge operator defines both microwave and resonator
    couplings. No coupler, second qubit or inter-qubit coupling is supported.
    """

    qubit: Fluxonium
    temperature_k: Nonnegative


class DCSource(Values):
    """One startup/live DC source; name is the nonempty registered device name.

    unit: A or V, fixed for its lifetime. limits: increasing inclusive bounds
    in that unit; initial: startup value within limits. ramp_step: positive
    increment in the same unit. flux_per_unit: signed finite Phi0/A or Phi0/V,
    matching unit. The instantaneous contribution is live value * flux_per_unit.
    """

    name: Name
    unit: Literal["A", "V"]
    limits: tuple[Finite, Finite]
    initial: Finite
    ramp_step: Positive
    flux_per_unit: Finite

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.limits[0] >= self.limits[1]:
            raise ValueError("limits: must be increasing")
        if not self.limits[0] <= self.initial <= self.limits[1]:
            raise ValueError("initial: must lie within limits")
        return self


class DCBias(Values):
    """offset_phi0: finite reduced-flux offset; source: the single DC device.

    DC reduced flux equals offset_phi0 + source.flux_per_unit * live value.
    Initial is applied only at startup; it is not a per-round reset.
    """

    offset_phi0: Finite
    source: DCSource


class DriveLine(Values):
    """One microwave generator with a full-charge calibration.

    name: nonempty unique source name. gen_ch: nonnegative unique generator
    index. charge_drive_ghz_per_gain: finite complex GHz/gain multiplying full n
    as Re[c * gain * envelope * exp(i carrier)] * n. No hidden n01 normalization
    or rotating-wave factor is included. Program supplies carrier and phase.
    """

    name: Name
    gen_ch: Index
    charge_drive_ghz_per_gain: ComplexCoefficient


def _freeze_drive_lines(value: Mapping[str, DriveLine]) -> Mapping[str, DriveLine]:
    return MappingProxyType(dict(value))


def _serialize_drive_lines(value: Mapping[str, DriveLine]) -> dict[str, DriveLine]:
    return dict(value)


class DistortionTerm(Values):
    """amplitude: finite signed dimensionless exponential step-response weight.

    tau_ns: strictly positive finite decay time in ns. Multiple terms add;
    neither individual amplitudes nor their sum are constrained to [0,1].
    """

    amplitude: Finite
    tau_ns: Positive


class FluxLine(Values):
    """One fast-flux generator with causal delay and exponential response.

    name: nonempty unique source name. gen_ch: nonnegative unique generator.
    flux_phi0_per_gain: signed finite reduced flux per program gain. delay_ns:
    nonnegative physical delay, default 0. tau_ns: nonnegative base response
    time, default 0 (instantaneous). distortion_terms: additional signed
    exponential weights/time constants, default empty. After the delay, the
    unit-step response is 1-(1-sum(A))*exp(-t/tau_ns)-sum(A*exp(-t/tau_k));
    tau_ns=0 means its exponential vanishes for t>=0. No shot memory or gain
    applicability range is inferred from these calibrations.
    """

    name: Name
    gen_ch: Index
    flux_phi0_per_gain: Finite
    delay_ns: Nonnegative = 0.0
    tau_ns: Nonnegative = 0.0
    distortion_terms: tuple[DistortionTerm, ...] = ()


class ReadoutSource(Values):
    """gen_ch: nonnegative generator index reserved for incident readout.

    input_per_gain: finite signed incident field sqrt(photons/ns)/gain.
    Program supplies pulse envelope, carrier and phase; no implicit readout.
    The environment planner chooses pulse or coherent mux interpretation.
    """

    gen_ch: Index
    input_per_gain: Finite


class Resonator(Values):
    """One dispersive linear readout cavity coupled to the qubit's full n.

    frequency_ghz: positive bare H/h GHz. charge_coefficient_ghz: finite signed
    coupling GHz (not g01). kappa_external_mhz: positive external linewidth
    kappa/(2*pi) MHz; kappa_internal_mhz: nonnegative internal linewidth in the
    same convention. thermal_occupation: required nullable nonnegative residual photons;
    None uses Bose(temperature_k, bare frequency), zero disables.
    mismatch_phase_rad: finite scattering phase in radians, default zero;
    rotates the scattering contribution without changing cavity dynamics.
    """

    frequency_ghz: Positive
    charge_coefficient_ghz: Finite
    kappa_external_mhz: Positive
    kappa_internal_mhz: Nonnegative
    thermal_occupation: Nonnegative | None
    mismatch_phase_rad: Finite = 0.0


class Readout(Values):
    """drive: one incident generator route; resonator: one physical cavity.

    adc: one logical receiver with gain/phase/offset and two-sided noise PSD.
    ADC and generator indices are separate namespaces; equal indices are valid.
    """

    drive: ReadoutSource
    resonator: Resonator
    adc: Receiver


class Truncation(Values):
    """native_cutoff: integer harmonic-oscillator basis dimension >=2.

    levels: retained lowest eigenstates at the DC reference flux, integer
    2..native_cutoff. This same fixed projected space is used for fast flux;
    it is an accuracy parameter, not just a display count. Increase it to check
    projection error away from DC. Neither field has an implicit default.
    """

    native_cutoff: Annotated[int, Field(ge=2, strict=True)]
    levels: Annotated[int, Field(ge=2, strict=True)]

    @model_validator(mode="after")
    def _dimensions(self) -> Self:
        if self.levels > self.native_cutoff:
            raise ValueError("levels: exceeds native_cutoff")
        return self


class Numerics(RoundPacing):
    """truncation: oscillator/retained sizes; solver: explicit numerical accuracy.

    seed: required nonnegative integer root RNG seed or None (choose once at
    startup, not per round). slow_envelope_segments_per_period: required strict
    positive integer midpoint subdivisions per carrier period.
    time_scale: finite nonnegative physical-time multiplier per binding round,
    default 1.0; zero disables pacing. These
    values do not guarantee convergence and do not specify any pulse sequence.
    """

    telemetry: SummaryTelemetry = TelemetrySettings()
    """Acquire JSONL policy; enabled by default, with an optional output directory."""

    debug_capture: bool = False
    """Record Engine inputs and routes per acquire; disabled by default."""

    truncation: Truncation
    solver: Solver
    slow_envelope_segments_per_period: Annotated[int, Field(ge=1, strict=True)]
    seed: Index | None
    projection_prune_floor: Annotated[Nonnegative, Field(lt=1)]
    """Per-point source-state probability threshold at control onset.

    A state below this floor uses an identity row for the controlled part.
    Intervals without control use exact jump transfer for every state. Zero
    disables pruning. Path total variation is at most the sum of that point's
    diagnostics.uncontinued_probability across transitions.
    """


class DriftParameter(Values):
    """sigma: stationary standard deviation in ln(loss); tau_s: correlation seconds.

    sigma is finite and nonnegative; tau_s is finite and strictly positive.
    The log mean is ln(the positive configured loss), not its linear mean.
    """

    sigma: Nonnegative
    tau_s: Positive


class CoherenceDrift(Values):
    """Independent optional log-OU processes; omitted parameters stay constant.

    q_cap/xqp/aphi select their corresponding positive chip.qubit loss value.
    Each process starts at that value on its first acquisition after startup.
    """

    q_cap: DriftParameter | None = None
    xqp: DriftParameter | None = None
    aphi: DriftParameter | None = None

    def validate_losses(self, qubit: Fluxonium) -> None:
        """Require positive configured losses for selected OU targets.

        qubit supplies dimensionless q_cap/xqp and aphi in Phi0/sqrt(Hz).
        No values are mutated or resources created. Disabled/null or zero selected losses
        raise ValueError with a drift.<parameter> diagnostic.
        """
        for name, process, value in (
            ("q_cap", self.q_cap, qubit.q_cap),
            ("xqp", self.xqp, qubit.xqp),
            ("aphi", self.aphi, qubit.aphi),
        ):
            if process is not None and (value is None or value <= 0):
                raise ValueError(f"drift.{name}: requires a positive chip.qubit.{name}")


class SingleFluxoniumSettings(Values):
    """Complete immutable single-fluxonium v1 physical/configuration snapshot.

    format: exactly 'zcu.single-fluxonium'; version: strict integer 1. chip:
    single circuit and temperature. dc_bias: one offset and live DC source.
    drive_lines: nonempty named map of microwave lines; keys label field paths,
    each line.name identifies its numeric source. Legacy drive_line input becomes
    one entry keyed by its name. Supplying both forms is rejected.
    flux_line: one large-amplitude fast-flux
    line, or None/omitted for a DC-only circuit with no pulsed flux route.
    readout: one pulse generator/cavity/ADC. numerics: explicit basis and
    solver choices, required nullable seed and optional pacing. drift: per-loss log-OU sigma
    and tau_s; None/omitted disables drift. Configured targets require positive
    losses. All sections except flux_line and drift are required.

    Unknown fields, nonfinite numbers, colliding source names or generator
    indices are rejected. Counts derive from maximum bound channel index + 1;
    index holes are not bound sources. ADC indices do not collide with DACs.
    No devices are created and no model truth is published to GUI metadata.
    """

    format: Literal["zcu.single-fluxonium"]
    version: Literal[1]
    chip: Chip
    dc_bias: DCBias
    drive_lines: Annotated[
        Mapping[Name, DriveLine],
        Field(min_length=1),
        AfterValidator(_freeze_drive_lines),
        PlainSerializer(_serialize_drive_lines),
    ]
    flux_line: FluxLine | None = None
    readout: Readout
    numerics: Numerics
    drift: CoherenceDrift | None = None

    @model_validator(mode="before")
    @classmethod
    def _legacy_drive_line(cls, value: object) -> object:
        if not isinstance(value, Mapping) or "drive_line" not in value:
            return value
        if "drive_lines" in value:
            raise ValueError("drive_lines: cannot also supply drive_line")
        document = dict(value)
        line = document.pop("drive_line")
        name = line.get("name") if isinstance(line, Mapping) else None
        document["drive_lines"] = {name if isinstance(name, str) else "legacy": line}
        return document

    @model_validator(mode="after")
    def _drift_losses(self) -> Self:
        if self.drift is not None:
            self.drift.validate_losses(self.chip.qubit)
        return self

    @field_validator("version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("must be integer 1")
        return value

    @model_validator(mode="after")
    def _wiring(self) -> Self:
        names = {self.dc_bias.source.name: "dc_bias.source.name"}
        channels = {self.readout.drive.gen_ch: "readout.drive.gen_ch"}
        for field, line in (
            *((f"drive_lines.{name}", line) for name, line in self.drive_lines.items()),
            ("flux_line", self.flux_line),
        ):
            if line is None:
                continue
            if line.name in names:
                raise ValueError(
                    f"{field}.name: duplicate source name also bound to {names[line.name]}"
                )
            if line.gen_ch in channels:
                raise ValueError(
                    f"{field}.gen_ch: channel {line.gen_ch} is also bound to "
                    f"{channels[line.gen_ch]}"
                )
            names[line.name] = f"{field}.name"
            channels[line.gen_ch] = f"{field}.gen_ch"
        return self
