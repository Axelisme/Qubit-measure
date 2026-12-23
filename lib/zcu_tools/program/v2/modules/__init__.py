from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, Optional, TypeAlias, Union

import qick.asm_v2 as qick_asm_v2
from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter

from zcu_tools import cfg_model as core_cfgs
from zcu_tools.cfg_model import CfgValidationContext
from zcu_tools.cfg_model import ModuleCfg as CoreModuleCfg

if TYPE_CHECKING:
    from zcu_tools.resources.context import LibrarySnapshot

from ..utils import param2str
from .base import AbsModuleCfg, Module, resolve_module_ref
from .computed_pulse import ComputedPulse
from .delay import Delay, DelayAuto, SoftDelay
from .dmem import LoadValue
from .gate import CZGate, CZGateCfg
from .herald import HeraldReset, HeraldResetCfg, MuxHeraldResetCfg, ResetWithHeraldCfg
from .pulse import Pulse, PulseCfg, PulseOverrides
from .readout import (
    AbsReadout,
    AbsReadoutCfg,
    MuxReadout,
    MuxReadoutCfg,
    PulseReadout,
    PulseReadoutCfg,
    PulseReadoutOverrides,
    Readout,
    ReadoutCfg,
)
from .reset import (
    AbsReset,
    AbsResetCfg,
    BathReset,
    BathResetCfg,
    BathResetOverrides,
    PulseReset,
    PulseResetCfg,
    PulseResetOverrides,
    Reset,
    ResetCfg,
    ResetOverrides,
    TwoPulseReset,
    TwoPulseResetCfg,
    TwoPulseResetOverrides,
)
from .util import round_timestamp
from .waveform import (
    AbsWaveform,
    AbsWaveformCfg,
    ArbWaveform,
    ArbWaveformCfg,
    ConstWaveform,
    ConstWaveformCfg,
    CosineWaveform,
    CosineWaveformCfg,
    DragWaveform,
    DragWaveformCfg,
    FlatTopWaveform,
    FlatTopWaveformCfg,
    GaussWaveform,
    GaussWaveformCfg,
    InMemoryArbWaveformCfg,
    WaveformCfg,
    WaveformCfgFactory,
)

# QickParam lacks readable formatting in supported QICK versions; patch repr/str
# so diagnostics and warnings show sweep expressions.


ModuleCfg: TypeAlias = Annotated[
    ResetWithHeraldCfg | ReadoutCfg | PulseCfg | CZGateCfg,
    BeforeValidator(resolve_module_ref),
    Field(discriminator="type"),
]


class ModuleCfgFactory:
    """Convert between configured modules and their native program representation."""

    @staticmethod
    def to_spec(
        module: AbsModuleCfg,
        *,
        field_updates: Sequence[tuple[str, float]] = (),
    ) -> core_cfgs.ModuleSpec:
        """Project a native module to an inline library Spec without reading assets.

        Keep each file-backed arb's logical data key, not its playback path.
        Apply ordered (dotted field path, scalar value) updates before Spec
        validation so fitted values can replace sweeps. Leave module unchanged.
        Missing parent sections raise KeyError. Nonpersistent values such as
        remaining sweeps or in-memory arb samples raise ValueError.
        """
        fields = module.model_dump(
            mode="python", exclude_none=True, exclude=_arb_path_exclusions(module)
        )
        for path, value in field_updates:
            *sections, leaf = path.split(".")
            node = fields
            for section in sections:
                node = node[section]
            node[leaf] = value
        return core_cfgs.module_spec_from_raw(fields)

    @staticmethod
    def from_core(
        core_cfg: CoreModuleCfg,
        *,
        context: CfgValidationContext | None,
    ) -> ModuleCfg:
        """Convert a materialized core module tree to native runtime cfg.

        Resolve every nested arb through the supplied capture-bound
        context.assets.path_for, including pulses/readouts/resets/gates and flat-top
        raise envelopes. Missing context/assets raises ValueError at arb use;
        key/missing-file/I/O failures propagate from the asset owner. No input
        is mutated and no provider/library/context is retained in native cfg.
        Non-arb trees permit context=None. Formula semantics are not interpreted.
        """
        if isinstance(core_cfg, core_cfgs.PulseCfg):
            return _pulse_from_core(core_cfg, context=context)
        if isinstance(core_cfg, core_cfgs.PulseReadoutCfg):
            fields = core_cfg.model_dump(mode="python", exclude={"waveform", "weights"})
            return PulseReadoutCfg.model_validate(
                {
                    **fields,
                    "waveform": WaveformCfgFactory.from_core(
                        core_cfg.waveform, context=context
                    ),
                    "weights": None
                    if core_cfg.weights is None
                    else WaveformCfgFactory.from_core(
                        core_cfg.weights, context=context
                    ),
                }
            )
        if isinstance(core_cfg, core_cfgs.PulseResetCfg):
            return PulseResetCfg(
                metadata=core_cfg.metadata,
                pulse_cfg=_pulse_from_core(core_cfg.pulse_cfg, context=context),
            )
        if isinstance(core_cfg, core_cfgs.TwoPulseResetCfg):
            return TwoPulseResetCfg(
                metadata=core_cfg.metadata,
                pulse1_cfg=_pulse_from_core(core_cfg.pulse1_cfg, context=context),
                pulse2_cfg=_pulse_from_core(core_cfg.pulse2_cfg, context=context),
            )
        if isinstance(core_cfg, core_cfgs.BathResetCfg):
            return BathResetCfg(
                metadata=core_cfg.metadata,
                cavity_tone_cfg=_pulse_from_core(
                    core_cfg.cavity_tone_cfg, context=context
                ),
                qubit_tone_cfg=_pulse_from_core(
                    core_cfg.qubit_tone_cfg, context=context
                ),
                pi2_cfg=_pulse_from_core(core_cfg.pi2_cfg, context=context),
            )
        fields = core_cfg.to_dict()
        if isinstance(core_cfg, core_cfgs.CZGateCfg):
            fields["pulse_qubit1"] = _pulse_from_core(
                core_cfg.pulse_qubit1, context=context
            )
            fields["pulse_qubit2"] = _pulse_from_core(
                core_cfg.pulse_qubit2, context=context
            )
        elif isinstance(
            core_cfg, (core_cfgs.HeraldResetCfg, core_cfgs.MuxHeraldResetCfg)
        ):
            fields["readout"] = ModuleCfgFactory.from_core(
                core_cfg.readout, context=context
            )
            if core_cfg.prepare is not None:
                fields["prepare"] = ModuleCfgFactory.from_core(
                    core_cfg.prepare, context=context
                )
        return TypeAdapter(ModuleCfg).validate_python(fields)

    @classmethod
    def from_raw(
        cls,
        raw: str | dict[str, Any] | AbsModuleCfg,
        *,
        ml: LibrarySnapshot | None = None,
    ) -> ModuleCfg:
        if isinstance(raw, str):
            if ml is None:
                raise ValueError(
                    f"Got module name '{raw}' but ModuleLibrary is not provided"
                )
            resolved_raw = ml.get_module(raw)
        else:
            resolved_raw = raw
        return TypeAdapter(ModuleCfg).validate_python(resolved_raw, context=dict(ml=ml))


def _arb_path_exclusions(cfg: BaseModel) -> dict[str, Any]:
    if isinstance(cfg, ArbWaveformCfg):
        return {"path": True}
    exclusions: dict[str, Any] = {}
    for name, value in cfg:
        if isinstance(value, BaseModel) and (nested := _arb_path_exclusions(value)):
            exclusions[name] = nested
    return exclusions


def _pulse_from_core(
    core_cfg: core_cfgs.PulseCfg,
    *,
    context: CfgValidationContext | None,
) -> PulseCfg:
    """Translate pulse scalars and delegate envelope conversion to its owner."""
    fields = core_cfg.model_dump(mode="python", exclude={"waveform"}, exclude_none=True)
    return PulseCfg.model_validate(
        {
            **fields,
            "waveform": WaveformCfgFactory.from_core(
                core_cfg.waveform, context=context
            ),
        }
    )


def param_repr(self) -> str:
    return f"QickParam({param2str(self)})"


def param_str(self) -> str:
    return param2str(self)


qick_asm_v2.QickParam.__repr__ = param_repr
qick_asm_v2.QickParam.__str__ = param_str
