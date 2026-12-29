"""Fixed native declarations for offline migration, never a runtime registry."""

from functools import partial

import numpy as np
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult

from migrations import iq_native, mux_native
from migrations.amp_rabi_native import AMP_RABI_V3
from migrations.counts_native import AC_STARK, PAIR_EXPERIMENTS, SINGLESHOT_COUNTS
from migrations.experiment_declaration import MigrationExperiment
from migrations.experiment_declaration import (
    declare_migration_experiment as _declaration,
)
from migrations.grouped_native import CPMG, JPA_AUTO, POWER_QND
from migrations.legacy_labber import LegacyAxisSchema, LegacyVariableSchema
from migrations.legacy_run_values import (
    MUX_COHERENCE_SCHEMA,
    project_mux_coherence,
    project_unknown_detune,
)
from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from migrations.onetone_mean import MEAN_SPEC, SUMS_SPEC, reject_mean_projection
from zcu_lab.v2.fastflux.distortion.acc_phase import (
    core as fastflux_distortion_acc_phase,
)
from zcu_lab.v2.fastflux.distortion.freq import core as fastflux_distortion_freq
from zcu_lab.v2.fastflux.distortion.phase import core as fastflux_distortion_phase
from zcu_lab.v2.fastflux.mist import core as fastflux_mist
from zcu_lab.v2.fastflux.t1 import core as fastflux_t1
from zcu_lab.v2.fastflux.twotone import core as fastflux_twotone
from zcu_lab.v2.jpa.check import core as jpa_check
from zcu_lab.v2.jpa.flux import core as jpa_flux
from zcu_lab.v2.jpa.flux_onetone import core as jpa_flux_onetone
from zcu_lab.v2.jpa.freq import core as jpa_freq
from zcu_lab.v2.jpa.power import core as jpa_power
from zcu_lab.v2.lookback import core as lookback
from zcu_lab.v2.mist.flux_dep import core as mist_flux_dep
from zcu_lab.v2.mist.power_dep.drive_freq import core as mist_power_dep_drive_freq
from zcu_lab.v2.mux.onetone import core as mux_onetone
from zcu_lab.v2.mux.singleshot_ge import core as mux_singleshot_ge
from zcu_lab.v2.onetone.flux_dep import core as onetone_flux_dep
from zcu_lab.v2.onetone.power_dep import core as onetone_power_dep
from zcu_lab.v2.singleshot.amp_rabi import core as singleshot_amp_rabi
from zcu_lab.v2.singleshot.check import core as singleshot_check
from zcu_lab.v2.singleshot.ge import core as singleshot_ge
from zcu_lab.v2.singleshot.len_rabi import core as singleshot_len_rabi
from zcu_lab.v2.twotone.ac_stark import core as twotone_ac_stark
from zcu_lab.v2.twotone.ac_stark_ramsey import core as twotone_ac_stark_ramsey
from zcu_lab.v2.twotone.ckp import core as twotone_ckp
from zcu_lab.v2.twotone.dispersive import core as twotone_dispersive
from zcu_lab.v2.twotone.flux_dep import core as twotone_fluxdep
from zcu_lab.v2.twotone.freq import core as twotone_freq
from zcu_lab.v2.twotone.power_dep import core as twotone_power_dep
from zcu_lab.v2.twotone.reset.bath.freq_gain import core as twotone_reset_bath_freq_gain
from zcu_lab.v2.twotone.reset.dual_tone.freq import core as twotone_reset_dual_tone_freq
from zcu_lab.v2.twotone.reset.dual_tone.power import (
    core as twotone_reset_dual_tone_power,
)
from zcu_lab.v2.twotone.reset.single_tone.freq import (
    core as twotone_reset_single_tone_freq,
)
from zcu_lab.v2.twotone.ro_optimize.freq import core as twotone_ro_optimize_freq
from zcu_lab.v2.twotone.ro_optimize.freq_gain import (
    core as twotone_ro_optimize_freq_gain,
)
from zcu_lab.v2.twotone.ro_optimize.length import core as twotone_ro_optimize_length
from zcu_lab.v2.twotone.time_domain.t1 import core as twotone_time_domain_t1
from zcu_lab.v2.twotone.time_domain.t1 import (
    scan_t1_with_tone as twotone_time_domain_scan_t1_with_tone,
)
from zcu_lab.v2.twotone.time_domain.t1 import (
    t1_with_tone as twotone_time_domain_t1_with_tone,
)


def _mean_log(label: str, unit: str) -> LegacyVariableSchema:
    # These Labber logs predate shot moments and fixed run values.
    return LegacyVariableSchema(
        variable="data",
        axes=(LegacyAxisSchema(name=label, unit=unit, dtype=np.dtype("float64")),),
        signal_name="Signal",
        signal_unit="a.u.",
        signal_dtype=np.dtype("complex128"),
    )


def _single[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    *axes: VariableAxisSpec,
    z: VariableZSpec | None = None,
    source_tag: str | None = None,
) -> MigrationExperiment:
    """Bind a single historical log in inner-first disk order."""
    channel = (
        VariableZSpec("signals", "Signal", "a.u.", dtype=np.complex128)
        if z is None
        else z
    )

    def restore(data: GroupedLoadData[C]) -> R:
        saved = data.variable("data")
        fields = {
            axis.field_name: values
            for axis, values in zip(axes, saved.axes, strict=True)
            if axis.field_name is not None
        }
        fields[channel.field_name] = saved.z
        return result_type(**fields)

    return _declaration(
        GroupedAxesSpec(
            variables=(VariableSpec("data", axes, channel),),
            result_builder=restore,
            result_validator=result_type.validate,
            result_type=result_type,
            cfg_type=cfg_type,
            cfg_schema_version=version,
            tag=tag,
        ),
        source_tag=source_tag,
    )


# Explicit core declarations, including notebook-only experiments. No discovery,
# import of GUI definitions, mutable registry or kind registration occurs here.
# Changes to this declaration surface also bump the concrete mapping revisions.
MIGRATION_EXPERIMENTS = (
    _single(
        "fastflux/distortion/acc_phase",
        fastflux_distortion_acc_phase.AccPhaseCfg,
        "3.0",
        fastflux_distortion_acc_phase.AccPhaseResult,
        VariableAxisSpec("Phase", "deg", field_name="phases"),
        VariableAxisSpec("Wait Time", "s", field_name="lengths", scale=1e-6),
    ),
    _single(
        "fastflux/distortion/freq",
        fastflux_distortion_freq.FreqCfg,
        "3.0",
        fastflux_distortion_freq.FreqResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Wait Time", "s", field_name="lengths", scale=1e-6),
    ),
    _single(
        "fastflux/distortion/phase",
        fastflux_distortion_phase.PhaseCfg,
        "3.0",
        fastflux_distortion_phase.PhaseResult,
        VariableAxisSpec("Phase", "deg", field_name="phases"),
        VariableAxisSpec("Wait Time", "s", field_name="lengths", scale=1e-6),
    ),
    _single(
        "fastflux/mist",
        fastflux_mist.MistCfg,
        "3.0",
        fastflux_mist.MistResult,
        VariableAxisSpec("Mist Pulse Gain", "a.u.", field_name="mist_gains"),
        VariableAxisSpec("Flux Pulse Gain", "a.u.", field_name="flux_gains"),
    ),
    _single(
        "fastflux/t1",
        fastflux_t1.T1Cfg,
        "3.0",
        fastflux_t1.T1Result,
        VariableAxisSpec("Time", "s", field_name="lengths", scale=1e-6),
        VariableAxisSpec("Flux Pulse Gain", "a.u.", field_name="gains"),
    ),
    _single(
        "fastflux/twotone",
        fastflux_twotone.TwotoneCfg,
        "3.0",
        fastflux_twotone.TwoToneResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Flux Pulse Gain", "a.u.", field_name="gains"),
    ),
    *PAIR_EXPERIMENTS,
    _declaration(JPA_AUTO),
    _single(
        "jpa/check",
        jpa_check.CheckCfg,
        "3.0",
        jpa_check.CheckResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("JPA Output", "a.u.", field_name="outputs", dtype=np.int_),
    ),
    _single(
        "jpa/flux",
        jpa_flux.FluxCfg,
        "3.0",
        jpa_flux.FluxResult,
        VariableAxisSpec("JPA Flux value", "a.u.", field_name="fluxes"),
        z=VariableZSpec("signals", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "jpa/flux_onetone",
        jpa_flux_onetone.OneToneFluxCfg,
        "3.0",
        jpa_flux_onetone.OneToneFluxResult,
        VariableAxisSpec("Readout frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("JPA Flux value", "a.u.", field_name="fluxes"),
    ),
    _single(
        "jpa/freq",
        jpa_freq.FreqCfg,
        "3.0",
        jpa_freq.FreqResult,
        VariableAxisSpec("JPA Frequency", "Hz", field_name="freqs", scale=1e6),
        z=VariableZSpec("signals", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "jpa/power",
        jpa_power.PowerCfg,
        "3.0",
        jpa_power.PowerResult,
        VariableAxisSpec("JPA Power", "dBm", field_name="powers"),
        z=VariableZSpec("signals", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "lookback",
        lookback.LookbackCfg,
        "4.0",
        lookback.LookbackResult,
        VariableAxisSpec("Time", "s", field_name="times", scale=1e-6),
    ),
    _single(
        "mist/flux_dep",
        mist_flux_dep.FluxDepCfg,
        "3.0",
        mist_flux_dep.FluxDepResult,
        VariableAxisSpec("Power", "a.u.", field_name="gains"),
        VariableAxisSpec("Flux value", "a.u.", field_name="values"),
    ),
    _single(
        "mist/",
        mist_power_dep_drive_freq.DriveFreqCfg,
        "3.0",
        mist_power_dep_drive_freq.DriveFreqResult,
        VariableAxisSpec("Pulse gain", "a.u.", field_name="gains"),
        VariableAxisSpec("Pulse frequency", "Hz", field_name="freqs", scale=1e6),
    ),
    _declaration(
        iq_native.MIST_GAIN,
        schemas=(_mean_log("Drive Power", "a.u."),),
    ),
    _declaration(mux_native.AMP_RABI),
    _declaration(mux_native.SPECTRUM, source_tag="mux/freq"),
    _declaration(mux_native.LEN_RABI),
    _single(
        "mux/onetone",
        mux_onetone.MuxOnetoneCfg,
        "4.0",
        mux_onetone.MuxOnetoneResult,
        VariableAxisSpec("Tone", "", field_name="tone_indices", dtype=np.int64),
        VariableAxisSpec("Frequency offset", "Hz", field_name="dfs", scale=1e6),
    ),
    _single(
        "mux/singleshot/ge",
        mux_singleshot_ge.MuxGECfg,
        "4.0",
        mux_singleshot_ge.MuxGEResult,
        VariableAxisSpec("Shot Index", "", field_name="shot_indices", dtype=np.int64),
        VariableAxisSpec(values=(0, 1), label="Probe On", unit="", dtype=np.int64),
        VariableAxisSpec("Tone", "", field_name="tone_indices", dtype=np.int64),
    ),
    _declaration(mux_native.T1),
    _declaration(
        mux_native.ECHO,
        source_tag="mux/time_domain/t2echo",
        schemas=MUX_COHERENCE_SCHEMA,
        project_payload=partial(project_mux_coherence, spec=mux_native.ECHO),
    ),
    _declaration(
        mux_native.RAMSEY,
        source_tag="mux/time_domain/t2ramsey",
        schemas=MUX_COHERENCE_SCHEMA,
        project_payload=partial(project_mux_coherence, spec=mux_native.RAMSEY),
    ),
    _single(
        "onetone/flux_dep",
        onetone_flux_dep.FluxDepCfg,
        "3.0",
        onetone_flux_dep.FluxDepResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Flux device value", "a.u.", field_name="values"),
    ),
    _declaration(
        SUMS_SPEC,
        schemas=_declaration(MEAN_SPEC).schemas,
        project_payload=reject_mean_projection,
    ),
    _single(
        "onetone/power_dep",
        onetone_power_dep.PowerDepCfg,
        "3.0",
        onetone_power_dep.PowerDepResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Power", "a.u.", field_name="gains"),
    ),
    AC_STARK,
    _single(
        "singleshot/amp_rabi",
        singleshot_amp_rabi.AmpRabiCfg,
        "3.0",
        singleshot_amp_rabi.AmpRabiResult,
        VariableAxisSpec(
            "Shot Index", "None", field_name="shot_indices", dtype=np.int64
        ),
        VariableAxisSpec("Gain", "a.u.", field_name="gains"),
    ),
    _single(
        "singleshot/check",
        singleshot_check.CheckCfg,
        "4.0",
        singleshot_check.CheckResult,
        VariableAxisSpec("shot", "point", field_name="shots", dtype=np.int64),
    ),
    _single(
        "singleshot/ge",
        singleshot_ge.GE_Cfg,
        "4.0",
        singleshot_ge.GE_Result,
        VariableAxisSpec(
            "Shot Index", "None", field_name="shot_indices", dtype=np.int64
        ),
        VariableAxisSpec(
            values=(0, 1), label="Prepared State", unit="None", dtype=np.int64
        ),
    ),
    _single(
        "singleshot/len_rabi",
        singleshot_len_rabi.LenRabiCfg,
        "4.0",
        singleshot_len_rabi.LenRabiResult,
        VariableAxisSpec(
            "Shot Index", "None", field_name="shot_indices", dtype=np.int64
        ),
        VariableAxisSpec("Length", "s", field_name="lengths", scale=1e-6),
    ),
    *SINGLESHOT_COUNTS,
    _single(
        "twotone/ge/ac_stark",
        twotone_ac_stark.AcStarkCfg,
        "4.0",
        twotone_ac_stark.AcStarkResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Stark Pulse Gain", "a.u.", field_name="gains"),
    ),
    _single(
        "twotone/ge/ac_stark_ramsey",
        twotone_ac_stark_ramsey.AcStarkRamseyCfg,
        "4.0",
        twotone_ac_stark_ramsey.AcStarkRamseyResult,
        VariableAxisSpec("Time", "s", field_name="lengths", scale=1e-6),
        VariableAxisSpec("Stark Pulse Gain", "a.u.", field_name="gains"),
    ),
    _declaration(iq_native.ALLXY),
    _single(
        "twotone/ge/ckp",
        twotone_ckp.CKP_Cfg,
        "3.0",
        twotone_ckp.CKP_Result,
        VariableAxisSpec("Qubit Frequency", "Hz", field_name="qub_freqs", scale=1e6),
        VariableAxisSpec(
            "Resonator Frequency", "Hz", field_name="res_freqs", scale=1e6
        ),
        VariableAxisSpec(
            values=(0, 1), label="Initial State", unit="None", dtype=np.int64
        ),
    ),
    _single(
        "twotone/ge/dispersive",
        twotone_dispersive.DispersiveCfg,
        "3.0",
        twotone_dispersive.DispersiveResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec(values=(0, 1), label="Amplitude", unit="None", dtype=np.int64),
    ),
    _single(
        "twotone/flux_dep/freq",
        twotone_fluxdep.FreqFluxCfg,
        "3.1",
        twotone_fluxdep.FreqFluxResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Flux device value", "a.u.", field_name="values"),
    ),
    # This historical disk axis used MHz, not Hz.
    _single(
        "twotone/freq",
        twotone_freq.FreqCfg,
        "3.0",
        twotone_freq.FreqResult,
        VariableAxisSpec("Frequency", "MHz", field_name="freqs"),
    ),
    _single(
        "twotone/power_dep",
        twotone_power_dep.PowerCfg,
        "3.0",
        twotone_power_dep.PowerResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Power", "a.u.", field_name="gains"),
    ),
    _declaration(AMP_RABI_V3),
    _declaration(iq_native.LEN_RABI),
    _single(
        "twotone/reset/bath/freq_gain",
        twotone_reset_bath_freq_gain.FreqGainCfg,
        "3.0",
        twotone_reset_bath_freq_gain.FreqGainResult,
        VariableAxisSpec("Cavity Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Cavity drive Gain", "a.u.", field_name="gains"),
        VariableAxisSpec(
            values=(0.0, 90.0, 180.0, 270.0), label="Pi2 Phase", unit="deg"
        ),
    ),
    _declaration(iq_native.BATH_LENGTH),
    _declaration(iq_native.BATH_PHASE),
    _single(
        "twotone/reset/dual_tone/freq",
        twotone_reset_dual_tone_freq.FreqCfg,
        "3.0",
        twotone_reset_dual_tone_freq.FreqResult,
        VariableAxisSpec("Frequency2", "Hz", field_name="freqs2", scale=1e6),
        VariableAxisSpec("Frequency1", "Hz", field_name="freqs1", scale=1e6),
    ),
    _declaration(iq_native.DUAL_TONE_LENGTH),
    _single(
        "twotone/reset/dual_tone/power",
        twotone_reset_dual_tone_power.PowerCfg,
        "3.0",
        twotone_reset_dual_tone_power.PowerResult,
        VariableAxisSpec("Power2", "a.u.", field_name="gains2"),
        VariableAxisSpec("Power1", "a.u.", field_name="gains1"),
    ),
    _declaration(iq_native.RABI_CHECK),
    _single(
        "twotone/reset/single_tone/freq",
        twotone_reset_single_tone_freq.FreqCfg,
        "3.0",
        twotone_reset_single_tone_freq.FreqResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
    ),
    _declaration(iq_native.SINGLE_TONE_LENGTH),
    _single(
        "twotone/ge/ro_optimize/freq",
        twotone_ro_optimize_freq.FreqCfg,
        "3.0",
        twotone_ro_optimize_freq.FreqResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        z=VariableZSpec("saved_scores", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "twotone/ge/ro_optimize/freq_gain",
        twotone_ro_optimize_freq_gain.FreqGainCfg,
        "3.0",
        twotone_ro_optimize_freq_gain.FreqGainResult,
        VariableAxisSpec("Gain", "a.u.", field_name="gains"),
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        z=VariableZSpec("saved_scores", "Signal", "a.u.", dtype=np.float64),
        source_tag="twotone/ge/ro_optimize/freq",
    ),
    _single(
        "twotone/ge/ro_optimize/length",
        twotone_ro_optimize_length.LengthCfg,
        "3.1",
        twotone_ro_optimize_length.LengthResult,
        VariableAxisSpec("Readout Length", "s", field_name="lengths", scale=1e-6),
        z=VariableZSpec("saved_scores", "Signal", "a.u.", dtype=np.float64),
    ),
    _declaration(POWER_QND),
    _declaration(CPMG),
    _declaration(iq_native.T1),
    _single(
        "twotone/ge/t1_with_tone",
        twotone_time_domain_t1_with_tone.T1WithToneCfg,
        "3.0",
        twotone_time_domain_t1.T1Result,
        VariableAxisSpec("Time", "s", field_name="times", scale=1e-6),
        z=VariableZSpec("average", "Signal", "a.u.", dtype=np.complex128),
    ),
    _single(
        "twotone/ge/t1_with_tone_sweep",
        twotone_time_domain_scan_t1_with_tone.ScanT1WithToneCfg,
        "4.0",
        twotone_time_domain_scan_t1_with_tone.ScanT1WithToneResult,
        VariableAxisSpec("Time", "s", field_name="times", scale=1e-6),
        VariableAxisSpec("Readout Gain", "a.u.", field_name="values"),
    ),
    _declaration(
        iq_native.ECHO,
        source_tag="twotone/ge/t2echo",
        schemas=(_mean_log("Time", "s"),),
        project_payload=partial(project_unknown_detune, spec=iq_native.ECHO),
    ),
    _declaration(
        iq_native.RAMSEY,
        schemas=(_mean_log("Time", "s"),),
        project_payload=partial(
            project_unknown_detune,
            spec=iq_native.RAMSEY,
        ),
    ),
    _declaration(iq_native.ZIGZAG),
)
