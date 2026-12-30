"""Native major 3 declarations, one per experiment tag."""

import numpy as np
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult

from migrations import iq_native, mux_native
from migrations.amp_rabi_native import AMP_RABI_V3
from migrations.chain_native import CHAIN_SWEEPS, READOUT_SEARCHES
from migrations.counts_native import (
    AC_STARK,
    FLUX_AND_HERALDED_PAIRS,
    PAIR_EXPERIMENTS,
    RAMAN_GF,
    SINGLESHOT_COUNTS,
    STIRAP,
    T1_TONE_SWEEPS,
)
from migrations.grouped_native import CPMG, JPA_AUTO, POWER_QND
from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from migrations.onetone_native import ONETONE_FREQ
from zcu_lab.v2.chain.ro_optimize.freq import core as chain_freq
from zcu_lab.v2.chain.ro_optimize.freq_gain import core as chain_freq_gain
from zcu_lab.v2.chain.ro_optimize.length import core as chain_length
from zcu_lab.v2.chain.ro_optimize.power import core as chain_power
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
from zcu_lab.v2.onetone.range_find import core as onetone_range_find
from zcu_lab.v2.singleshot.amp_rabi import core as singleshot_amp_rabi
from zcu_lab.v2.singleshot.check import core as singleshot_check
from zcu_lab.v2.singleshot.ge import core as singleshot_ge
from zcu_lab.v2.singleshot.len_rabi import core as singleshot_len_rabi
from zcu_lab.v2.singleshot.qutrit_population import core as singleshot_qutrit
from zcu_lab.v2.two_qubit.singleshot_ge import core as two_qubit_singleshot_ge
from zcu_lab.v2.twotone.ac_stark import core as twotone_ac_stark
from zcu_lab.v2.twotone.ac_stark_ramsey import core as twotone_ac_stark_ramsey
from zcu_lab.v2.twotone.ckp import core as twotone_ckp
from zcu_lab.v2.twotone.dispersive import core as twotone_dispersive
from zcu_lab.v2.twotone.flux_dep import core as twotone_fluxdep
from zcu_lab.v2.twotone.freq import core as twotone_freq
from zcu_lab.v2.twotone.power_dep import core as twotone_power_dep
from zcu_lab.v2.twotone.rb import core as twotone_rb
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
from zcu_lab.v2.twotone.ro_optimize.weights import core as twotone_weights
from zcu_lab.v2.twotone.time_domain.t1 import core as twotone_time_domain_t1
from zcu_lab.v2.twotone.time_domain.t1 import (
    scan_t1_with_tone as twotone_time_domain_scan_t1_with_tone,
)
from zcu_lab.v2.twotone.time_domain.t1 import (
    t1_with_tone as twotone_time_domain_t1_with_tone,
)
from zcu_lab.v2.twotone.zigzag_scan import freq as zigzag_scan_freq
from zcu_lab.v2.twotone.zigzag_scan import gain as zigzag_scan_gain


def _single[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    *axes: VariableAxisSpec,
    z: VariableZSpec | None = None,
    variable: str = "data",
) -> GroupedAxesSpec[R, C]:
    """Declare a run stored as one named variable, with inner-first axes."""
    channel = (
        VariableZSpec("signals", "Signal", "a.u.", dtype=np.complex128)
        if z is None
        else z
    )

    def restore(data: GroupedLoadData[C]) -> R:
        saved = data.variable(variable)
        fields = {
            axis.field_name: values
            for axis, values in zip(axes, saved.axes, strict=True)
            if axis.field_name is not None
        }
        fields[channel.field_name] = saved.z
        return result_type(**fields)

    return GroupedAxesSpec(
        variables=(VariableSpec(variable, axes, channel),),
        result_builder=restore,
        result_validator=result_type.validate,
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version=version,
        tag=tag,
    )


def _readout_tune[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    *axes: VariableAxisSpec,
) -> GroupedAxesSpec[R, C]:
    return _single(
        tag,
        cfg_type,
        version,
        result_type,
        VariableAxisSpec("Statistic", "", values=tuple(range(56))),
        *axes,
        z=VariableZSpec("sums", "Five-read sums", ""),
        variable="sums",
    )


NATIVE_3_SPECS = (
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
    JPA_AUTO,
    _single(
        "jpa/check",
        jpa_check.CheckCfg,
        "3.0",
        jpa_check.CheckResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec.generated_arange(label="JPA Output", unit="a.u."),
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
    iq_native.MIST_GAIN,
    mux_native.AMP_RABI,
    mux_native.SPECTRUM,
    mux_native.LEN_RABI,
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
        VariableAxisSpec.generated_arange(label="Shot Index", unit=""),
        VariableAxisSpec(values=(0, 1), label="Probe On", unit="", dtype=np.int64),
        VariableAxisSpec("Tone", "", field_name="tone_indices", dtype=np.int64),
    ),
    mux_native.T1,
    mux_native.ECHO,
    mux_native.RAMSEY,
    _single(
        "onetone/flux_dep",
        onetone_flux_dep.FluxDepCfg,
        "3.0",
        onetone_flux_dep.FluxDepResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
        VariableAxisSpec("Flux device value", "a.u.", field_name="values"),
    ),
    ONETONE_FREQ,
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
        VariableAxisSpec.generated_arange(label="Shot Index", unit="None"),
        VariableAxisSpec("Gain", "a.u.", field_name="gains"),
    ),
    _single(
        "singleshot/check",
        singleshot_check.CheckCfg,
        "4.0",
        singleshot_check.CheckResult,
        VariableAxisSpec.generated_arange(label="shot", unit="point"),
    ),
    _single(
        "singleshot/ge",
        singleshot_ge.GE_Cfg,
        "4.0",
        singleshot_ge.GE_Result,
        VariableAxisSpec.generated_arange(label="Shot Index", unit="None"),
        VariableAxisSpec(
            values=(0, 1), label="Prepared State", unit="None", dtype=np.int64
        ),
    ),
    _single(
        "singleshot/len_rabi",
        singleshot_len_rabi.LenRabiCfg,
        "4.0",
        singleshot_len_rabi.LenRabiResult,
        VariableAxisSpec.generated_arange(label="Shot Index", unit="None"),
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
    iq_native.ALLXY,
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
    AMP_RABI_V3,
    iq_native.LEN_RABI,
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
    iq_native.BATH_LENGTH,
    iq_native.BATH_PHASE,
    _single(
        "twotone/reset/dual_tone/freq",
        twotone_reset_dual_tone_freq.FreqCfg,
        "3.0",
        twotone_reset_dual_tone_freq.FreqResult,
        VariableAxisSpec("Frequency2", "Hz", field_name="freqs2", scale=1e6),
        VariableAxisSpec("Frequency1", "Hz", field_name="freqs1", scale=1e6),
    ),
    iq_native.DUAL_TONE_LENGTH,
    _single(
        "twotone/reset/dual_tone/power",
        twotone_reset_dual_tone_power.PowerCfg,
        "3.0",
        twotone_reset_dual_tone_power.PowerResult,
        VariableAxisSpec("Power2", "a.u.", field_name="gains2"),
        VariableAxisSpec("Power1", "a.u.", field_name="gains1"),
    ),
    iq_native.RABI_CHECK,
    _single(
        "twotone/reset/single_tone/freq",
        twotone_reset_single_tone_freq.FreqCfg,
        "3.0",
        twotone_reset_single_tone_freq.FreqResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
    ),
    iq_native.SINGLE_TONE_LENGTH,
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
    ),
    _single(
        "twotone/ge/ro_optimize/length",
        twotone_ro_optimize_length.LengthCfg,
        "3.1",
        twotone_ro_optimize_length.LengthResult,
        VariableAxisSpec("Readout Length", "s", field_name="lengths", scale=1e-6),
        z=VariableZSpec("saved_scores", "Signal", "a.u.", dtype=np.float64),
    ),
    POWER_QND,
    CPMG,
    iq_native.T1,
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
    iq_native.ECHO,
    iq_native.RAMSEY,
    iq_native.ZIGZAG,
    *CHAIN_SWEEPS,
    *READOUT_SEARCHES,
    _readout_tune(
        "readout_tune_freq",
        chain_freq.ReadoutTuneFreqCfg,
        "4.0",
        chain_freq.ReadoutTuneFreqResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
    ),
    _readout_tune(
        "readout_tune_freq_gain",
        chain_freq_gain.ReadoutTuneFreqGainCfg,
        "3.1",
        chain_freq_gain.ReadoutTuneFreqGainResult,
        VariableAxisSpec("Gain", "a.u.", field_name="gains"),
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
    ),
    _readout_tune(
        "readout_tune_length",
        chain_length.ReadoutTuneLengthCfg,
        "4.1",
        chain_length.ReadoutTuneLengthResult,
        VariableAxisSpec("Length", "µs", field_name="lengths"),
    ),
    _readout_tune(
        "readout_tune_power",
        chain_power.ReadoutTunePowerCfg,
        "4.1",
        chain_power.ReadoutTunePowerResult,
        VariableAxisSpec("Gain", "a.u.", field_name="gains"),
    ),
    *mux_native.FLUX_MAPS,
    _single(
        "onetone/range_find",
        onetone_range_find.RangeFindCfg,
        "3.0",
        onetone_range_find.RangeFindResult,
        VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),
    ),
    _single(
        "singleshot/qutrit_population",
        singleshot_qutrit.QutritPopulationCfg,
        "4.0",
        singleshot_qutrit.QutritPopulationResult,
        VariableAxisSpec.generated_arange(label="Shot Index", unit="None"),
        VariableAxisSpec("Prepared State", "None", values=(0, 1, 2), dtype=np.int64),
    ),
    *T1_TONE_SWEEPS,
    *FLUX_AND_HERALDED_PAIRS,
    _single(
        "two_qubit/singleshot_ge",
        two_qubit_singleshot_ge.SingleshotGECfg,
        "1.0",
        two_qubit_singleshot_ge.SingleshotGEResult,
        VariableAxisSpec.generated_arange(label="Shot Index", unit=""),
        VariableAxisSpec(
            "Preparation (0=gg, 1=ge, 2=eg, 3=ee)",
            "",
            values=(0, 1, 2, 3),
            dtype=np.int64,
        ),
        VariableAxisSpec("Qubit", "", values=(1, 2), dtype=np.int64),
    ),
    _single(
        "twotone/ge/rb",
        twotone_rb.RBCfg,
        "5.0",
        twotone_rb.RB_Result,
        VariableAxisSpec("Depth", "a.u.", field_name="depths", dtype=np.int64),
        VariableAxisSpec(
            "Arm (0=reference, 1=interleaved)", "", field_name="arms", dtype=np.int64
        ),
        VariableAxisSpec("Seed", "", field_name="sub_seeds", dtype=np.int64),
    ),
    _single(
        "twotone/ge/ro_optimize/weights",
        twotone_weights.GELookbackCfg,
        "3.0",
        twotone_weights.GELookbackResult,
        VariableAxisSpec("Time", "s", field_name="times", scale=1e-6),
        VariableAxisSpec("Prepared State", "", values=(0, 1), dtype=np.int64),
    ),
    RAMAN_GF,
    iq_native.FLUX_GAIN,
    iq_native.FLUX_LENGTH,
    *STIRAP,
    _single(
        "twotone/zigzag_scan/freq",
        zigzag_scan_freq.ZigZagScanFreqCfg,
        "4.0",
        zigzag_scan_freq.ZigZagScanFreqResult,
        VariableAxisSpec("Sweep value", "Hz", field_name="values", scale=1e6),
        VariableAxisSpec("Times", "a.u.", field_name="times", dtype=np.int64),
    ),
    _single(
        "twotone/zigzag_scan/gain",
        zigzag_scan_gain.ZigZagScanGainCfg,
        "4.0",
        zigzag_scan_gain.ZigZagScanGainResult,
        VariableAxisSpec("Sweep value", "a.u.", field_name="values"),
        VariableAxisSpec("Times", "a.u.", field_name="times", dtype=np.int64),
    ),
)
