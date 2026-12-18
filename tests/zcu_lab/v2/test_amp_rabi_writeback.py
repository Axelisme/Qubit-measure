"""Amplitude Rabi writeback contracts at the Lab adapter boundary."""

from collections.abc import Sequence

import numpy as np
import pytest
from zcu_tools.analysis.fitting import FitQuality
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.cfg_model import MuxReadoutTone
from zcu_tools.core.element import ElementIdentity
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    ModuleWriteback,
    ParameterWriteback,
    SessionEnv,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.program.v2.modules import MuxReadoutCfg, PulseCfg, PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.sweep import RangeCfg, SweepCfg
from zcu_tools.resources.context.library import LibrarySnapshot, ModuleLibraryDocument
from zcu_tools.resources.entry.schema import (
    ComponentSchema,
    ParameterDocument,
    ParameterGeneral,
)

from zcu_lab.components.mux import MuxGroupSchema, MuxWiringSchema
from zcu_lab.components.qubit import QubitBaseSchema
from zcu_lab.components.resonator import ResonatorSchema
from zcu_lab.v2.chain.amp_rabi.core import (
    ReadoutChainAmpRabiAnalysis,
    ReadoutChainAmpRabiCfg,
    ReadoutChainAmpRabiResult,
)
from zcu_lab.v2.chain.amp_rabi.gui import DEFINITION as CHAIN
from zcu_lab.v2.mux.amp_rabi.core import MuxAmpRabiCfg, MuxAmpRabiFit, MuxAmpRabiToneCfg
from zcu_lab.v2.mux.amp_rabi.gui import DEFINITION as MUX
from zcu_lab.v2.mux.amp_rabi.gui import MuxAmpRabiAnalyzeResult
from zcu_lab.v2.support.mux import MuxRabiResult
from zcu_lab.v2.support.readout_chain_report import (
    FDetectionReport,
    FittedValueReport,
    ReadoutReport,
    ReadoutTransitions,
)
from zcu_lab.v2.twotone.rabi.amp_rabi.core import (
    AmpRabiAnalysis,
    AmpRabiCfg,
    AmpRabiResult,
)
from zcu_lab.v2.twotone.rabi.amp_rabi.gui import DEFINITION as TWOTONE

_CASES = [
    pytest.param(1.4, 0.7, {"pulses.pi2_amp", "module.x90"}, True, id="pi-too-high"),
    pytest.param(2.4, 1.2, set(), True, id="both-too-high"),
    pytest.param(
        1.0,
        0.5,
        {"pulses.pi_amp", "module.x180", "pulses.pi2_amp", "module.x90"},
        False,
        id="at-full-scale",
    ),
    pytest.param(0.8, 1.2, {"pulses.pi_amp", "module.x180"}, False, id="pi2-too-high"),
]


def _pulse(ch: int = 1) -> PulseCfg:
    return PulseCfg(
        ch=ch, nqz=1, freq=5000.0, gain=0.1, waveform=ConstWaveformCfg(length=0.2)
    )


def _readout() -> PulseReadoutCfg:
    return PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=7000.0,
        gain=0.1,
        waveform=ConstWaveformCfg(length=1.0),
        ro_length=0.5,
    )


def _env(components: dict[str, ComponentSchema], aliases: dict[str, str]) -> SessionEnv:
    capture = DocumentSetCapture(
        point=ParameterDocument(
            format="zcu.parameter-container",
            format_version="2.0",
            schema_version=1,
            general=ParameterGeneral(created_at="2026-10-08T00:00:00Z"),
        ).model_copy(update={"components": components}),
        library=LibrarySnapshot(
            ModuleLibraryDocument(format="zcu.module-library", format_version="2.0")
        ),
        target=None,
    ).bind_aliases(aliases)
    return SessionEnv(parameters=capture, soc=None, soccfg=None)


@pytest.fixture
def single_env() -> SessionEnv:
    return _env({"Q1": QubitBaseSchema(kind="qubit/fluxonium")}, {"qubit": "Q1"})


def _check_items(
    items: Sequence[WritebackItem],
    qubit: str,
    pulse_targets: set[str],
    *,
    product: float,
    pi_over_scale: bool,
) -> dict[str, WritebackItem]:
    by_suffix = {item.target_name.split(".", 1)[1]: item for item in items}
    assert len(items) == len(by_suffix)
    assert all(item.target_name.startswith(f"{qubit}.") for item in items)
    assert by_suffix.keys() == pulse_targets | {"ext.pi_product"}
    pi_product = by_suffix["ext.pi_product"]
    assert isinstance(pi_product, ParameterWriteback)
    assert pi_product.proposed_value == pytest.approx(product)
    assert ("Pi gain exceeds full scale" in (pi_product.note or "")) is pi_over_scale
    for pulse, slot in (("pi_amp", "x180"), ("pi2_amp", "x90")):
        if f"pulses.{pulse}" in pulse_targets:
            assert isinstance(by_suffix[f"pulses.{pulse}"], ModuleWriteback)
            slot_item = by_suffix[f"module.{slot}"]
            assert isinstance(slot_item, ParameterWriteback)
            target = "Q1" if qubit == "$qubit" else qubit
            assert slot_item.proposed_value == f"{target}.pulses.{pulse}"
    return by_suffix


@pytest.mark.parametrize(("pi", "pi2", "pulse_targets", "pi_over_scale"), _CASES)
def test_twotone_omits_only_pulses_above_full_scale(
    single_env: SessionEnv,
    pi: float,
    pi2: float,
    pulse_targets: set[str],
    pi_over_scale: bool,
) -> None:
    source = RunRecord(
        cfg=AmpRabiCfg(
            qub_pulse=_pulse(),
            readout=_readout(),
            gain=SweepCfg(start=0.0, stop=1.0, expts=2, step=1.0),
            reps=1,
            relax_delay=1.0,
        ),
        result=AmpRabiResult(np.array([0.0, 1.0]), np.array([0j, 1j])),
    )
    items = TWOTONE.get_writeback_items(
        WritebackRequest(source, AmpRabiAnalysis(pi, 0.1, pi2, 0.05), single_env)
    )
    _check_items(
        items, "$qubit", pulse_targets, product=pi * 0.2, pi_over_scale=pi_over_scale
    )


@pytest.mark.parametrize(("pi", "pi2", "pulse_targets", "pi_over_scale"), _CASES)
def test_chain_omits_only_pulses_above_full_scale(
    single_env: SessionEnv,
    pi: float,
    pi2: float,
    pulse_targets: set[str],
    pi_over_scale: bool,
) -> None:
    source = RunRecord(
        cfg=ReadoutChainAmpRabiCfg(
            qub_pulse=_pulse(),
            readout=_readout(),
            gain=SweepCfg(start=0.0, stop=1.0, expts=2, step=1.0),
            reps=1,
        ),
        result=ReadoutChainAmpRabiResult(
            np.array([0.0, 1.0]),
            np.zeros((2, 49)),
            np.ones(2, dtype=np.int64),
            np.ones(2, dtype=np.int64),
        ),
    )
    fit = ReadoutChainAmpRabiAnalysis(
        pi_gain=FittedValueReport(estimate=pi, stderr=3.0),
        pi2_gain=FittedValueReport(estimate=pi2, stderr=0.1),
        readout=ReadoutReport(
            centers_iq={"g": (-1.0, 0.0), "e": (1.0, 0.0)},
            noise_sigma=0.2,
            transitions=ReadoutTransitions(
                during_readout={"ge": 0.0, "eg": 0.0},
                after_readout={"ge": 0.0, "eg": 0.0},
            ),
        ),
        status=ReadoutChainStatus.TWO_STATE,
        converged=False,
        j_per_dof=0.0,
        f_visibility=None,
        f_detection=FDetectionReport(j=0.0, line=1.0),
        elapsed_s=0.0,
    )
    items = CHAIN.get_writeback_items(WritebackRequest(source, fit, single_env))
    by_suffix = _check_items(
        items, "$qubit", pulse_targets, product=pi * 0.2, pi_over_scale=pi_over_scale
    )
    for target, item in by_suffix.items():
        assert isinstance(item, (ModuleWriteback, ParameterWriteback))
        assert fit.status_text in (item.note or "")
        if target in {"pulses.pi2_amp", "module.x90"}:
            assert item.selected and item.stderr == pytest.approx(0.1)
        else:
            assert not item.selected
            assert "standard error exceeds gain" in (item.note or "")
            assert item.stderr == pytest.approx(
                0.6 if target == "ext.pi_product" else 3.0
            )


@pytest.fixture
def mux_env() -> SessionEnv:
    return _env(
        {
            "Q1": QubitBaseSchema(kind="qubit/fluxonium", resonator="R1"),
            "Q2": QubitBaseSchema(kind="qubit/fluxonium", resonator="R2"),
            "R1": ResonatorSchema(kind="resonator"),
            "R2": ResonatorSchema(kind="resonator"),
            "Group": MuxGroupSchema(
                kind="group/mux",
                wiring=MuxWiringSchema(),
                resonators=["R1", "R2"],
                qubits=["Q1", "Q2"],
            ),
        },
        {"mux": "Group"},
    )


@pytest.fixture
def mux_source() -> RunRecord[MuxAmpRabiCfg, MuxRabiResult]:
    cfg = MuxAmpRabiCfg(
        readout=MuxReadoutCfg(
            gen_ch=0,
            nqz=1,
            mixer_freq=7100.0,
            length=1.0,
            ro_length=0.5,
            tones=[
                MuxReadoutTone(ro_ch=0, freq=7000.0, gain=0.1),
                MuxReadoutTone(ro_ch=1, freq=7200.0, gain=0.1),
            ],
        ),
        tones=[
            MuxAmpRabiToneCfg(
                name=f"Q{ch}", drive=_pulse(ch), gain=RangeCfg(start=0.0, stop=1.0)
            )
            for ch in (1, 2)
        ],
        expts=2,
        participants=[1, 0],
        reps=1,
        relax_delay=1.0,
    )
    result = MuxRabiResult(
        np.array([1, 0]),
        np.array([[0.0, 1.0], [0.0, 1.0]]),
        np.ones((2, 2), dtype=np.complex128),
    )
    return RunRecord(cfg=cfg, result=result)


@pytest.mark.parametrize(("pi", "pi2", "pulse_targets", "pi_over_scale"), _CASES)
def test_mux_omits_only_pulses_above_full_scale_per_qubit(
    mux_env: SessionEnv,
    mux_source: RunRecord[MuxAmpRabiCfg, MuxRabiResult],
    pi: float,
    pi2: float,
    pulse_targets: set[str],
    pi_over_scale: bool,
) -> None:
    quality = FitQuality(1.0, 0.0, {}, ())
    fit = MuxAmpRabiAnalyzeResult(
        (
            MuxAmpRabiFit(1, pi, 0.1, pi2, 0.05, quality),
            MuxAmpRabiFit(0, 0.8, 0.1, 0.4, 0.05, quality),
        ),
        ("Q1", "Q2"),
    )
    items = MUX.get_writeback_items(WritebackRequest(mux_source, fit, mux_env))
    for item in items:
        assert item.element == (
            ElementIdentity(index=0, name="Q1")
            if item.target_name.startswith("Q1.")
            else ElementIdentity(index=1, name="Q2")
        )
    _check_items(
        [item for item in items if item.target_name.startswith("Q1.")],
        "Q1",
        {"pulses.pi_amp", "module.x180", "pulses.pi2_amp", "module.x90"},
        product=0.16,
        pi_over_scale=False,
    )
    _check_items(
        [item for item in items if item.target_name.startswith("Q2.")],
        "Q2",
        pulse_targets,
        product=pi * 0.2,
        pi_over_scale=pi_over_scale,
    )
