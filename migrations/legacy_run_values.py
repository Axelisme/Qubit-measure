"""Project the four historical coherence Labber layouts to Native 3."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import Variable
from zcu_tools.datafile.container_models import Container

from migrations.legacy_labber import LegacyAxisSchema, LegacyVariableSchema
from migrations.native import (
    GroupedAxesSpec,
    LoadedVariableData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from migrations.run_values import encode_detune
from zcu_lab.v2.support.mux_coherence import (
    MuxCoherenceResult,
    validate_coherence_result,
)


def _tone_log(variable: str, label: str) -> LegacyVariableSchema:
    return LegacyVariableSchema(
        variable=variable,
        axes=(LegacyAxisSchema(name="Tone", unit="", dtype=np.dtype("float64")),),
        signal_name=label,
        signal_unit="Hz",
        signal_dtype=np.dtype("float64"),
    )


MUX_COHERENCE_SCHEMA = (
    LegacyVariableSchema(
        variable="signals",
        axes=(
            LegacyAxisSchema(
                name="Requested delay", unit="s", dtype=np.dtype("float64")
            ),
            LegacyAxisSchema(name="Tone", unit="", dtype=np.dtype("float64")),
        ),
        signal_name="Signal",
        signal_unit="a.u.",
        signal_dtype=np.dtype("complex128"),
    ),
    _tone_log("actual_detunes", "Actual detune"),
    _tone_log("source_frequencies", "Source frequency"),
)


def _load_tone_log(
    schema: LegacyVariableSchema, variables: Mapping[str, Variable]
) -> LoadedVariableData:
    (axis,) = schema.axes
    spec = VariableSpec(
        schema.variable,
        (
            VariableAxisSpec(
                label=axis.name,
                unit=axis.unit,
                field_name="tone_indices",
                dtype=np.int64,
            ),
        ),
        VariableZSpec(
            field_name=schema.variable,
            label=schema.signal_name,
            unit=schema.signal_unit,
            scale=1e6,
            dtype=np.float64,
        ),
    )
    return spec.loaded_from_variable(
        variables[schema.variable], context=schema.variable
    )


def project_mux_coherence[Cfg: ConfigBase](
    payload: Container, *, spec: GroupedAxesSpec[MuxCoherenceResult, Cfg]
) -> Container:
    """Project a validated historical three-log mux payload using its offline schema.

    Typed Tone positions must match in original order across the logs. Preserve
    IQ, disk coordinates and the raw Labber group without rewriting them. Carry
    the applied detune into the Native document and discard the redundant carrier
    from Native vars. Raise ValueError for unaligned or invalid source values.
    No I/O occurs.
    """
    signals = payload.vars["signals"]
    signal_spec = next(
        item for item in spec.variables if item.data_variable == "signals"
    )
    iq = signal_spec.loaded_from_variable(signals, context="signals")
    tone_indices = iq.axes[1]
    _, detune_log, carrier_log = MUX_COHERENCE_SCHEMA
    detunes = _load_tone_log(detune_log, payload.vars)
    carrier = _load_tone_log(carrier_log, payload.vars)
    for log in (detunes, carrier):
        if not np.array_equal(log.axes[0], tone_indices):
            raise ValueError(
                f"{log.variable}/Tone: must match signals/Tone in saved order"
            )
    if not np.isfinite(carrier.z).all():
        raise ValueError("source_frequencies: historical carrier log must be finite")
    result = MuxCoherenceResult(tone_indices, iq.axes[0], iq.z, detunes.z)
    validate_coherence_result(result)
    variables = {"signals": signals}
    run_values = encode_detune(variables, spec.run_values, result.actual_detunes)
    return replace(
        payload, vars=variables, docs={**payload.docs, "run_values": run_values}
    )


def project_unknown_detune[Result, Cfg: ConfigBase](
    payload: Container, *, spec: GroupedAxesSpec[Result, Cfg]
) -> Container:
    """Encode the absent detune for a historical single-qubit coherence log.

    payload supplies historical data/Time and the opaque Labber group. The
    historical Echo or Ramsey spec declares a nullable scalar detune, which is
    written as unknown. Preserve all payload data and documents without I/O.
    """
    run_values = encode_detune(payload.vars, spec.run_values, None)
    return replace(payload, docs={**payload.docs, "run_values": run_values})
