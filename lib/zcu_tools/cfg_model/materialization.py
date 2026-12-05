"""Pure Spec validation and dependency-injected materialization entry points."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Literal

from pydantic import TypeAdapter, ValidationError

from .base import ConfigBase
from .classifier import Centroid3Classifier, CircleClassifier, LinearClassifier
from .dependencies import CfgValidationContext
from .inputs import CfgInputMap
from .module import (
    BathResetSpec,
    CZGateSpec,
    HeraldResetSpec,
    ModuleCfg,
    ModuleSpec,
    MuxHeraldResetSpec,
    MuxReadoutSpec,
    MuxReadoutTone,
    PulseCfg,
    PulseReadoutSpec,
    PulseResetSpec,
    PulseSpec,
    TwoPulseResetSpec,
)
from .waveform import (
    ArbWaveformCfg,
    ConstWaveformCfg,
    CosineWaveformCfg,
    DragWaveformCfg,
    FlatTopWaveformSpec,
    GaussWaveformCfg,
    RaiseWaveformCfg,
    WaveformCfg,
    WaveformSpec,
)


def _isolated_raw(value: object) -> object:
    """Copy input fields, stripping prior validation and private dependency bindings."""
    if isinstance(value, ConfigBase):
        return _isolated_raw(dict(value))
    if isinstance(value, Mapping):
        return {key: _isolated_raw(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_isolated_raw(child) for child in value]
    return deepcopy(value)


def _persistent_raw(value: object) -> object:
    """Reject runtime state before copying or recursively dumping Spec fields."""
    if isinstance(value, (CircleClassifier, LinearClassifier, Centroid3Classifier)):
        # These persistent models own the complex-tag encoding exception.
        return _persistent_raw(value.to_dict())
    if isinstance(value, ConfigBase):
        if not isinstance(
            value,
            (
                PulseSpec,
                PulseReadoutSpec,
                MuxReadoutSpec,
                MuxReadoutTone,
                PulseResetSpec,
                TwoPulseResetSpec,
                BathResetSpec,
                CZGateSpec,
                HeraldResetSpec,
                MuxHeraldResetSpec,
                FlatTopWaveformSpec,
                ConstWaveformCfg,
                CosineWaveformCfg,
                GaussWaveformCfg,
                DragWaveformCfg,
                ArbWaveformCfg,
            ),
        ):
            raise ValueError(f"Not a persistent Spec: {type(value).__name__}")
        if isinstance(value, ArbWaveformCfg) and value.has_asset_binding:
            raise ValueError("Not a persistent Spec: bound ArbWaveformCfg")
        # Pydantic iteration keeps child objects, unlike recursive model_dump.
        return _persistent_raw(dict(value))
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("Not a persistent value: mapping keys must be strings")
        # Module metadata validates the original JSON values and reports their paths.
        return {
            key: child if key == "metadata" else _persistent_raw(child)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_persistent_raw(child) for child in value]
    if type(value) in (type(None), bool, int, float, str):
        return value
    raise ValueError(f"Not a persistent value: {type(value).__name__}")


def _resolution_error(
    root: str, chain: tuple[str, ...], expected: str, reason: str
) -> ValueError:
    path = " -> ".join(chain) or "<inline>"
    return ValueError(f"Root {root}; chain {path}; expected {expected}: {reason}")


def _expand_waveform(
    raw: object,
    context: CfgValidationContext,
    root: str,
    chain: tuple[str, ...] = (),
    *,
    expected: Literal["waveform", "ramp"] = "waveform",
) -> WaveformCfg:
    if isinstance(raw, str):
        key = raw
        chain = (*chain, key)
        if key in chain[:-1]:
            raise _resolution_error(root, chain, expected, "Cyclic reference")
        if context.modules is None:
            raise _resolution_error(root, chain, expected, "Missing modules dependency")
        try:
            raw = context.modules.waveform_spec(key)
        except (ValueError, KeyError) as exc:
            raise _resolution_error(root, chain, expected, str(exc)) from exc

    try:
        data = TypeAdapter(dict[str, object]).validate_python(_isolated_raw(raw))
        if data.get("style") == "flat_top" and "raise_waveform" in data:
            data["raise_waveform"] = _expand_waveform(
                data["raise_waveform"], context, root, chain, expected="ramp"
            )
        if expected == "ramp":
            return TypeAdapter(RaiseWaveformCfg).validate_python(data, context=context)
        return TypeAdapter(WaveformCfg).validate_python(data, context=context)
    except ValidationError as exc:
        raise _resolution_error(root, chain, expected, str(exc)) from exc


def _expand_module(
    raw: object,
    context: CfgValidationContext,
    root: str,
    chain: tuple[str, ...] = (),
    *,
    expected: Literal["module", "pulse"] = "module",
) -> ModuleCfg:
    if isinstance(raw, str):
        key = raw
        chain = (*chain, key)
        if key in chain[:-1]:
            raise _resolution_error(root, chain, expected, "Cyclic reference")
        if context.modules is None:
            raise _resolution_error(root, chain, expected, "Missing modules dependency")
        try:
            raw = context.modules.module_spec(key)
        except (ValueError, KeyError) as exc:
            raise _resolution_error(root, chain, expected, str(exc)) from exc

    return _expand_inline_module(raw, context, root, chain, expected=expected)


def _expand_inline_module(
    raw: object,
    context: CfgValidationContext,
    root: str,
    chain: tuple[str, ...],
    *,
    expected: Literal["module", "pulse"],
) -> ModuleCfg:
    try:
        data = TypeAdapter(dict[str, object]).validate_python(_isolated_raw(raw))
        kind = data.get("type")
        if kind in ("pulse", "readout/pulse") and "waveform" in data:
            data["waveform"] = _isolated_raw(
                _expand_waveform(data["waveform"], context, root, chain)
            )
        else:
            _expand_module_children(data, context, root, chain)
        if expected == "pulse":
            return TypeAdapter(PulseCfg).validate_python(data, context=context)
        return TypeAdapter(ModuleCfg).validate_python(data, context=context)
    except ValidationError as exc:
        raise _resolution_error(root, chain, expected, str(exc)) from exc


def _direct_pulse_sources(
    kind: object,
) -> dict[str, Literal["ref_or_inline", "inline"]]:
    match kind:
        case "reset/pulse":
            return {"pulse_cfg": "ref_or_inline"}
        case "reset/two_pulse":
            return {"pulse1_cfg": "ref_or_inline", "pulse2_cfg": "ref_or_inline"}
        case "reset/bath":
            return {
                "cavity_tone_cfg": "ref_or_inline",
                "qubit_tone_cfg": "ref_or_inline",
                "pi2_cfg": "ref_or_inline",
            }
        case "gate/cz":
            return {"pulse_qubit1": "inline", "pulse_qubit2": "inline"}
        case _:
            return {}


def direct_pulse_fields(kind: object) -> tuple[str, ...]:
    """Return direct PulseSpec field names of a composite module kind, or no fields."""
    return tuple(_direct_pulse_sources(kind))


def _expand_module_children(
    data: dict[str, object],
    context: CfgValidationContext,
    root: str,
    chain: tuple[str, ...],
) -> None:
    kind = data.get("type")
    if kind in ("reset/herald", "reset/mux_herald"):
        for field in ("readout", "prepare"):
            if (child := data.get(field)) is not None:
                data[field] = _isolated_raw(_expand_module(child, context, root, chain))
        return
    for field, source in _direct_pulse_sources(kind).items():
        if field not in data:
            continue
        expand_pulse = _expand_inline_module if source == "inline" else _expand_module
        try:
            child = expand_pulse(data[field], context, root, chain, expected="pulse")
        except ValueError as exc:
            raise ValueError(f"{field}: {exc}") from exc
        data[field] = _isolated_raw(child)


def module_spec_from_raw(raw: CfgInputMap | ModuleSpec) -> ModuleSpec:
    """Validate an isolated persistent module candidate without lookups or I/O.

    Where allowed by the Spec, string children are concrete library keys and
    remain strings. CZ pulses must be inline. Invalid fields, families, or
    non-YAML runtime values raise ValueError; no cfg lowering is performed.
    """
    return TypeAdapter(ModuleSpec).validate_python(_persistent_raw(raw))


def waveform_spec_from_raw(raw: CfgInputMap | WaveformSpec) -> WaveformSpec:
    """Validate an isolated persistent waveform candidate without lookups or I/O.

    String ramp keys remain strings. Invalid fields, ramp families, or non-YAML
    runtime values raise ValueError. Arb Specs need no asset provider.
    """
    return TypeAdapter(WaveformSpec).validate_python(_persistent_raw(raw))


class ModuleCfgFactory:
    """Materialize isolated module cfgs with a single reference-chain lifetime."""

    @staticmethod
    def from_raw(
        raw: str | CfgInputMap | ModuleSpec | ModuleCfg,
        *,
        context: CfgValidationContext | None = None,
    ) -> ModuleCfg:
        """Expand raw or a concrete key to a new validated module Cfg.

        context supplies modules for string references and assets for arb.
        Missing dependencies/keys, wrong families, cycles, and invalid fields
        raise ValueError; resolution failures include root, chain and family.
        Inputs and resolver snapshots are never mutated or trusted as validated.
        """
        root = raw if isinstance(raw, str) else "<inline>"
        return _expand_module(raw, context or CfgValidationContext(), root)


class WaveformCfgFactory:
    """Materialize isolated waveform cfgs with explicit library and asset owners."""

    @staticmethod
    def from_raw(
        raw: str | CfgInputMap | WaveformSpec | WaveformCfg,
        *,
        context: CfgValidationContext | None = None,
    ) -> WaveformCfg:
        """Expand raw or a concrete key to a new validated waveform Cfg.

        context supplies modules for keys and assets for arb. Inline scalar cfgs
        need no context. Invalid fields/families, cycles or missing dependencies
        raise ValueError with root, chain and expected-family resolution evidence.
        Inputs and resolver snapshots are not mutated; runtime children revalidate.
        """
        root = raw if isinstance(raw, str) else "<inline>"
        return _expand_waveform(raw, context or CfgValidationContext(), root)
