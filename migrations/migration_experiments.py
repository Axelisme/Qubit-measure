"""Fixed native declarations for offline migration, never a runtime registry."""

from functools import partial

import numpy as np
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import AxesSpec, Axis, Experiment, GroupedAxesSpec, ZSpec

from migrations.amp_rabi_native import AMP_RABI_V3
from migrations.experiment_declaration import MigrationExperiment, historical_axes
from migrations.experiment_declaration import (
    declare_migration_experiment as _declaration,
)
from migrations.legacy_labber import LegacyAxisSchema, LegacyVariableSchema
from migrations.legacy_run_values import (
    MUX_COHERENCE_SCHEMA,
    project_mux_coherence,
    project_unknown_detune,
)
from migrations.onetone_mean import MEAN_SPEC, reject_mean_projection
from migrations.pair_native import PAIR_EXPERIMENTS
from zcu_lab.v2.fastflux.distortion.acc_phase import (
    core as fastflux_distortion_acc_phase,
)
from zcu_lab.v2.fastflux.distortion.freq import core as fastflux_distortion_freq
from zcu_lab.v2.fastflux.distortion.phase import core as fastflux_distortion_phase
from zcu_lab.v2.fastflux.mist import core as fastflux_mist
from zcu_lab.v2.fastflux.t1 import core as fastflux_t1
from zcu_lab.v2.fastflux.twotone import core as fastflux_twotone
from zcu_lab.v2.jpa.auto_optimize import core as jpa_auto_optimize
from zcu_lab.v2.jpa.check import core as jpa_check
from zcu_lab.v2.jpa.flux import core as jpa_flux
from zcu_lab.v2.jpa.flux_onetone import core as jpa_flux_onetone
from zcu_lab.v2.jpa.freq import core as jpa_freq
from zcu_lab.v2.jpa.power import core as jpa_power
from zcu_lab.v2.lookback import core as lookback
from zcu_lab.v2.mist.flux_dep import core as mist_flux_dep
from zcu_lab.v2.mist.power_dep.drive_freq import core as mist_power_dep_drive_freq
from zcu_lab.v2.mist.power_dep.single_trace import core as mist_power_dep_single_trace
from zcu_lab.v2.mux.amp_rabi import core as mux_amp_rabi
from zcu_lab.v2.mux.len_rabi import core as mux_len_rabi
from zcu_lab.v2.mux.onetone import core as mux_onetone
from zcu_lab.v2.mux.singleshot_ge import core as mux_singleshot_ge
from zcu_lab.v2.mux.t1 import core as mux_t1
from zcu_lab.v2.mux.t2echo import core as mux_t2echo
from zcu_lab.v2.mux.t2ramsey import core as mux_t2ramsey
from zcu_lab.v2.mux.twotone_spectrum import core as mux_twotone_spectrum
from zcu_lab.v2.onetone.flux_dep import core as onetone_flux_dep
from zcu_lab.v2.onetone.freq import core as onetone_freq
from zcu_lab.v2.onetone.power_dep import core as onetone_power_dep
from zcu_lab.v2.singleshot.ac_stark import core as singleshot_ac_stark
from zcu_lab.v2.singleshot.amp_rabi import core as singleshot_amp_rabi
from zcu_lab.v2.singleshot.check import core as singleshot_check
from zcu_lab.v2.singleshot.ge import core as singleshot_ge
from zcu_lab.v2.singleshot.len_rabi import core as singleshot_len_rabi
from zcu_lab.v2.singleshot.mist.freq import core as singleshot_mist_freq
from zcu_lab.v2.singleshot.mist.power import core as singleshot_mist_power
from zcu_lab.v2.singleshot.mist.power_freq import core as singleshot_mist_power_freq
from zcu_lab.v2.singleshot.mist.pre_freq import core as singleshot_mist_pre_freq
from zcu_lab.v2.singleshot.reset_check import core as singleshot_reset_check
from zcu_lab.v2.singleshot.t1 import core as singleshot_t1
from zcu_lab.v2.singleshot.t1_tone import core as singleshot_t1_tone
from zcu_lab.v2.twotone.ac_stark import core as twotone_ac_stark
from zcu_lab.v2.twotone.ac_stark_ramsey import core as twotone_ac_stark_ramsey
from zcu_lab.v2.twotone.allxy import core as twotone_allxy
from zcu_lab.v2.twotone.ckp import core as twotone_ckp
from zcu_lab.v2.twotone.dispersive import core as twotone_dispersive
from zcu_lab.v2.twotone.flux_dep import core as twotone_fluxdep
from zcu_lab.v2.twotone.freq import core as twotone_freq
from zcu_lab.v2.twotone.power_dep import core as twotone_power_dep
from zcu_lab.v2.twotone.rabi.len_rabi import core as twotone_rabi_len_rabi
from zcu_lab.v2.twotone.reset.bath.freq_gain import core as twotone_reset_bath_freq_gain
from zcu_lab.v2.twotone.reset.bath.length import core as twotone_reset_bath_length
from zcu_lab.v2.twotone.reset.bath.phase import core as twotone_reset_bath_phase
from zcu_lab.v2.twotone.reset.dual_tone.freq import core as twotone_reset_dual_tone_freq
from zcu_lab.v2.twotone.reset.dual_tone.length import (
    core as twotone_reset_dual_tone_length,
)
from zcu_lab.v2.twotone.reset.dual_tone.power import (
    core as twotone_reset_dual_tone_power,
)
from zcu_lab.v2.twotone.reset.rabi_check import core as twotone_reset_rabi_check
from zcu_lab.v2.twotone.reset.single_tone.freq import (
    core as twotone_reset_single_tone_freq,
)
from zcu_lab.v2.twotone.reset.single_tone.length import (
    core as twotone_reset_single_tone_length,
)
from zcu_lab.v2.twotone.ro_optimize.freq import core as twotone_ro_optimize_freq
from zcu_lab.v2.twotone.ro_optimize.freq_gain import (
    core as twotone_ro_optimize_freq_gain,
)
from zcu_lab.v2.twotone.ro_optimize.length import core as twotone_ro_optimize_length
from zcu_lab.v2.twotone.ro_optimize.power import core as twotone_ro_optimize_power
from zcu_lab.v2.twotone.time_domain.cpmg import core as twotone_time_domain_cpmg
from zcu_lab.v2.twotone.time_domain.t1 import core as twotone_time_domain_t1
from zcu_lab.v2.twotone.time_domain.t1 import (
    scan_t1_with_tone as twotone_time_domain_scan_t1_with_tone,
)
from zcu_lab.v2.twotone.time_domain.t1 import (
    t1_with_tone as twotone_time_domain_t1_with_tone,
)
from zcu_lab.v2.twotone.time_domain.t2echo import core as twotone_time_domain_t2echo
from zcu_lab.v2.twotone.time_domain.t2ramsey import core as twotone_time_domain_t2ramsey
from zcu_lab.v2.twotone.zigzag import core as twotone_zigzag

# Historical disk schemas precede shot moments and run values. Neither the
# current native variables nor the Labber export projection defines these logs.
_SINGLE_COHERENCE_SCHEMA = (
    LegacyVariableSchema(
        variable="data",
        axes=(LegacyAxisSchema(name="Time", unit="s", dtype=np.dtype("float64")),),
        signal_name="Signal",
        signal_unit="a.u.",
        signal_dtype=np.dtype("complex128"),
    ),
)

_MIST_GAIN_SCHEMA = (
    LegacyVariableSchema(
        variable="data",
        axes=(
            LegacyAxisSchema(
                name="Drive Power", unit="a.u.", dtype=np.dtype("float64")
            ),
        ),
        signal_name="Signal",
        signal_unit="a.u.",
        signal_dtype=np.dtype("complex128"),
    ),
)


def _single[R, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    *axes: Axis,
    z: ZSpec | None = None,
    source_tag: str | None = None,
) -> MigrationExperiment:
    """Bind a single historical log in inner-first disk order."""
    return _declaration(
        AxesSpec(
            axes=axes,
            z=ZSpec("signals", "Signal", "a.u.") if z is None else z,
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
def _grouped[R, C: ConfigBase](core: type[Experiment[R, C]]) -> GroupedAxesSpec[R, C]:
    axes = historical_axes(core)
    if not isinstance(axes, GroupedAxesSpec):
        raise ValueError(f"{core.__name__} requires grouped historical variables")
    return axes


MIGRATION_EXPERIMENTS = (
    _single(
        "fastflux/distortion/acc_phase",
        fastflux_distortion_acc_phase.AccPhaseCfg,
        "3.0",
        fastflux_distortion_acc_phase.AccPhaseResult,
        Axis("phases", "Phase", "deg"),
        Axis("lengths", "Wait Time", "s", scale=1e-6),
    ),
    _single(
        "fastflux/distortion/freq",
        fastflux_distortion_freq.FreqCfg,
        "3.0",
        fastflux_distortion_freq.FreqResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("lengths", "Wait Time", "s", scale=1e-6),
    ),
    _single(
        "fastflux/distortion/phase",
        fastflux_distortion_phase.PhaseCfg,
        "3.0",
        fastflux_distortion_phase.PhaseResult,
        Axis("phases", "Phase", "deg"),
        Axis("lengths", "Wait Time", "s", scale=1e-6),
    ),
    _single(
        "fastflux/mist",
        fastflux_mist.MistCfg,
        "3.0",
        fastflux_mist.MistResult,
        Axis("mist_gains", "Mist Pulse Gain", "a.u."),
        Axis("flux_gains", "Flux Pulse Gain", "a.u."),
    ),
    _single(
        "fastflux/t1",
        fastflux_t1.T1Cfg,
        "3.0",
        fastflux_t1.T1Result,
        Axis("lengths", "Time", "s", scale=1e-6),
        Axis("gains", "Flux Pulse Gain", "a.u."),
    ),
    _single(
        "fastflux/twotone",
        fastflux_twotone.TwotoneCfg,
        "3.0",
        fastflux_twotone.TwoToneResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("gains", "Flux Pulse Gain", "a.u."),
    ),
    *PAIR_EXPERIMENTS,
    _declaration(jpa_auto_optimize.AutoOptimizeExp),
    _single(
        "jpa/check",
        jpa_check.CheckCfg,
        "3.0",
        jpa_check.CheckResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("outputs", "JPA Output", "a.u.", dtype=np.int_),
    ),
    _single(
        "jpa/flux",
        jpa_flux.FluxCfg,
        "3.0",
        jpa_flux.FluxResult,
        Axis("fluxes", "JPA Flux value", "a.u."),
        z=ZSpec("signals", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "jpa/flux_onetone",
        jpa_flux_onetone.OneToneFluxCfg,
        "3.0",
        jpa_flux_onetone.OneToneFluxResult,
        Axis("freqs", "Readout frequency", "Hz", scale=1e6),
        Axis("fluxes", "JPA Flux value", "a.u."),
    ),
    _single(
        "jpa/freq",
        jpa_freq.FreqCfg,
        "3.0",
        jpa_freq.FreqResult,
        Axis("freqs", "JPA Frequency", "Hz", scale=1e6),
        z=ZSpec("signals", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "jpa/power",
        jpa_power.PowerCfg,
        "3.0",
        jpa_power.PowerResult,
        Axis("powers", "JPA Power", "dBm"),
        z=ZSpec("signals", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "lookback",
        lookback.LookbackCfg,
        "4.0",
        lookback.LookbackResult,
        Axis("times", "Time", "s", scale=1e-6),
    ),
    _single(
        "mist/flux_dep",
        mist_flux_dep.FluxDepCfg,
        "3.0",
        mist_flux_dep.FluxDepResult,
        Axis("gains", "Power", "a.u."),
        Axis("values", "Flux value", "a.u."),
    ),
    _single(
        "mist/",
        mist_power_dep_drive_freq.DriveFreqCfg,
        "3.0",
        mist_power_dep_drive_freq.DriveFreqResult,
        Axis("gains", "Pulse gain", "a.u."),
        Axis("freqs", "Pulse frequency", "Hz", scale=1e6),
    ),
    _declaration(
        mist_power_dep_single_trace.PowerDepExp,
        schemas=_MIST_GAIN_SCHEMA,
    ),
    _declaration(mux_amp_rabi.MuxAmpRabiExp),
    _declaration(mux_twotone_spectrum.MuxFreqExp, source_tag="mux/freq"),
    _declaration(mux_len_rabi.MuxLenRabiExp),
    _single(
        "mux/onetone",
        mux_onetone.MuxOnetoneCfg,
        "4.0",
        mux_onetone.MuxOnetoneResult,
        Axis("tone_indices", "Tone", "", dtype=np.int64),
        Axis("dfs", "Frequency offset", "Hz", scale=1e6),
    ),
    _single(
        "mux/singleshot/ge",
        mux_singleshot_ge.MuxGECfg,
        "4.0",
        mux_singleshot_ge.MuxGEResult,
        Axis("shot_indices", "Shot Index", "", dtype=np.int64),
        Axis(values=(0, 1), label="Probe On", unit="", dtype=np.int64),
        Axis("tone_indices", "Tone", "", dtype=np.int64),
    ),
    _declaration(mux_t1.MuxT1Exp),
    _declaration(
        mux_t2echo.MuxT2EchoExp,
        source_tag="mux/time_domain/t2echo",
        schemas=MUX_COHERENCE_SCHEMA,
        project_payload=partial(
            project_mux_coherence, spec=_grouped(mux_t2echo.MuxT2EchoExp)
        ),
    ),
    _declaration(
        mux_t2ramsey.MuxT2RamseyExp,
        source_tag="mux/time_domain/t2ramsey",
        schemas=MUX_COHERENCE_SCHEMA,
        project_payload=partial(
            project_mux_coherence, spec=_grouped(mux_t2ramsey.MuxT2RamseyExp)
        ),
    ),
    _single(
        "onetone/flux_dep",
        onetone_flux_dep.FluxDepCfg,
        "3.0",
        onetone_flux_dep.FluxDepResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("values", "Flux device value", "a.u."),
    ),
    _declaration(
        onetone_freq.FreqExp,
        schemas=_declaration(MEAN_SPEC).schemas,
        project_payload=reject_mean_projection,
    ),
    _single(
        "onetone/power_dep",
        onetone_power_dep.PowerDepCfg,
        "3.0",
        onetone_power_dep.PowerDepResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("gains", "Power", "a.u."),
    ),
    _declaration(singleshot_ac_stark.AcStarkExp),
    _single(
        "singleshot/amp_rabi",
        singleshot_amp_rabi.AmpRabiCfg,
        "3.0",
        singleshot_amp_rabi.AmpRabiResult,
        Axis("shot_indices", "Shot Index", "None", dtype=np.int64),
        Axis("gains", "Gain", "a.u."),
    ),
    _single(
        "singleshot/check",
        singleshot_check.CheckCfg,
        "4.0",
        singleshot_check.CheckResult,
        Axis("shots", "shot", "point", dtype=np.int64),
    ),
    _single(
        "singleshot/ge",
        singleshot_ge.GE_Cfg,
        "4.0",
        singleshot_ge.GE_Result,
        Axis("shot_indices", "Shot Index", "None", dtype=np.int64),
        Axis(values=(0, 1), label="Prepared State", unit="None", dtype=np.int64),
    ),
    _single(
        "singleshot/len_rabi",
        singleshot_len_rabi.LenRabiCfg,
        "4.0",
        singleshot_len_rabi.LenRabiResult,
        Axis("shot_indices", "Shot Index", "None", dtype=np.int64),
        Axis("lengths", "Length", "s", scale=1e-6),
    ),
    _declaration(singleshot_mist_freq.FreqDepExp),
    _declaration(singleshot_mist_power.PowerExp),
    _declaration(singleshot_mist_power_freq.FreqPowerExp),
    _declaration(singleshot_mist_pre_freq.PreFreqExp),
    _declaration(singleshot_reset_check.ResetCheckExp),
    _declaration(singleshot_t1.T1Exp),
    _declaration(singleshot_t1_tone.T1WithToneExp),
    _single(
        "twotone/ge/ac_stark",
        twotone_ac_stark.AcStarkCfg,
        "4.0",
        twotone_ac_stark.AcStarkResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("gains", "Stark Pulse Gain", "a.u."),
    ),
    _single(
        "twotone/ge/ac_stark_ramsey",
        twotone_ac_stark_ramsey.AcStarkRamseyCfg,
        "4.0",
        twotone_ac_stark_ramsey.AcStarkRamseyResult,
        Axis("lengths", "Time", "s", scale=1e-6),
        Axis("gains", "Stark Pulse Gain", "a.u."),
    ),
    _declaration(twotone_allxy.AllXY_Exp),
    _single(
        "twotone/ge/ckp",
        twotone_ckp.CKP_Cfg,
        "3.0",
        twotone_ckp.CKP_Result,
        Axis("qub_freqs", "Qubit Frequency", "Hz", scale=1e6),
        Axis("res_freqs", "Resonator Frequency", "Hz", scale=1e6),
        Axis(values=(0, 1), label="Initial State", unit="None", dtype=np.int64),
    ),
    _single(
        "twotone/ge/dispersive",
        twotone_dispersive.DispersiveCfg,
        "3.0",
        twotone_dispersive.DispersiveResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis(values=(0, 1), label="Amplitude", unit="None", dtype=np.int64),
    ),
    _single(
        "twotone/flux_dep/freq",
        twotone_fluxdep.FreqFluxCfg,
        "3.1",
        twotone_fluxdep.FreqFluxResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("values", "Flux device value", "a.u."),
    ),
    # This historical disk axis used MHz, not Hz.
    _single(
        "twotone/freq",
        twotone_freq.FreqCfg,
        "3.0",
        twotone_freq.FreqResult,
        Axis("freqs", "Frequency", "MHz"),
    ),
    _single(
        "twotone/power_dep",
        twotone_power_dep.PowerCfg,
        "3.0",
        twotone_power_dep.PowerResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        Axis("gains", "Power", "a.u."),
    ),
    _declaration(AMP_RABI_V3),
    _declaration(twotone_rabi_len_rabi.LenRabiExp),
    _single(
        "twotone/reset/bath/freq_gain",
        twotone_reset_bath_freq_gain.FreqGainCfg,
        "3.0",
        twotone_reset_bath_freq_gain.FreqGainResult,
        Axis("freqs", "Cavity Frequency", "Hz", scale=1e6),
        Axis("gains", "Cavity drive Gain", "a.u."),
        Axis(values=(0.0, 90.0, 180.0, 270.0), label="Pi2 Phase", unit="deg"),
    ),
    _declaration(twotone_reset_bath_length.LengthExp),
    _declaration(twotone_reset_bath_phase.PhaseExp),
    _single(
        "twotone/reset/dual_tone/freq",
        twotone_reset_dual_tone_freq.FreqCfg,
        "3.0",
        twotone_reset_dual_tone_freq.FreqResult,
        Axis("freqs2", "Frequency2", "Hz", scale=1e6),
        Axis("freqs1", "Frequency1", "Hz", scale=1e6),
    ),
    _declaration(twotone_reset_dual_tone_length.LengthExp),
    _single(
        "twotone/reset/dual_tone/power",
        twotone_reset_dual_tone_power.PowerCfg,
        "3.0",
        twotone_reset_dual_tone_power.PowerResult,
        Axis("gains2", "Power2", "a.u."),
        Axis("gains1", "Power1", "a.u."),
    ),
    _declaration(twotone_reset_rabi_check.RabiCheckExp),
    _single(
        "twotone/reset/single_tone/freq",
        twotone_reset_single_tone_freq.FreqCfg,
        "3.0",
        twotone_reset_single_tone_freq.FreqResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
    ),
    _declaration(twotone_reset_single_tone_length.LengthExp),
    _single(
        "twotone/ge/ro_optimize/freq",
        twotone_ro_optimize_freq.FreqCfg,
        "3.0",
        twotone_ro_optimize_freq.FreqResult,
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        z=ZSpec("saved_scores", "Signal", "a.u.", dtype=np.float64),
    ),
    _single(
        "twotone/ge/ro_optimize/freq_gain",
        twotone_ro_optimize_freq_gain.FreqGainCfg,
        "3.0",
        twotone_ro_optimize_freq_gain.FreqGainResult,
        Axis("gains", "Gain", "a.u."),
        Axis("freqs", "Frequency", "Hz", scale=1e6),
        z=ZSpec("saved_scores", "Signal", "a.u.", dtype=np.float64),
        source_tag="twotone/ge/ro_optimize/freq",
    ),
    _single(
        "twotone/ge/ro_optimize/length",
        twotone_ro_optimize_length.LengthCfg,
        "3.1",
        twotone_ro_optimize_length.LengthResult,
        Axis("lengths", "Readout Length", "s", scale=1e-6),
        z=ZSpec("saved_scores", "Signal", "a.u.", dtype=np.float64),
    ),
    _declaration(twotone_ro_optimize_power.PowerExp),
    _declaration(twotone_time_domain_cpmg.CPMG_Exp),
    _declaration(twotone_time_domain_t1.T1Exp),
    _single(
        "twotone/ge/t1_with_tone",
        twotone_time_domain_t1_with_tone.T1WithToneCfg,
        "3.0",
        twotone_time_domain_t1.T1Result,
        Axis("times", "Time", "s", scale=1e-6),
        z=ZSpec("average", "Signal", "a.u."),
    ),
    _single(
        "twotone/ge/t1_with_tone_sweep",
        twotone_time_domain_scan_t1_with_tone.ScanT1WithToneCfg,
        "4.0",
        twotone_time_domain_scan_t1_with_tone.ScanT1WithToneResult,
        Axis("times", "Time", "s", scale=1e-6),
        Axis("values", "Readout Gain", "a.u."),
    ),
    _declaration(
        twotone_time_domain_t2echo.T2EchoExp,
        source_tag="twotone/ge/t2echo",
        schemas=_SINGLE_COHERENCE_SCHEMA,
        project_payload=partial(
            project_unknown_detune, spec=_grouped(twotone_time_domain_t2echo.T2EchoExp)
        ),
    ),
    _declaration(
        twotone_time_domain_t2ramsey.T2RamseyExp,
        schemas=_SINGLE_COHERENCE_SCHEMA,
        project_payload=partial(
            project_unknown_detune,
            spec=_grouped(twotone_time_domain_t2ramsey.T2RamseyExp),
        ),
    ),
    _declaration(twotone_zigzag.ZigZagExp),
)
