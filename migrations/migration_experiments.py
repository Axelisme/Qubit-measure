"""Fixed native declarations for offline migration, never a runtime registry."""

from functools import partial

import numpy as np
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import Experiment, GroupedAxesSpec

from migrations.amp_rabi_native import AMP_RABI_V3
from migrations.experiment_declaration import (
    declare_migration_experiment as _declaration,
)
from migrations.experiment_declaration import historical_axes
from migrations.legacy_labber import LegacyAxisSchema, LegacyVariableSchema
from migrations.legacy_run_values import (
    MUX_COHERENCE_SCHEMA,
    project_mux_coherence,
    project_unknown_detune,
)
from migrations.onetone_mean import MEAN_SPEC, reject_mean_projection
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
from zcu_lab.v2.two_qubit.chevron import core as ftf_chevron
from zcu_lab.v2.two_qubit.conditional_phase import core as ftf_conditional_phase
from zcu_lab.v2.two_qubit.conditional_spectroscopy import (
    core as ftf_conditional_spectroscopy,
)
from zcu_lab.v2.two_qubit.constructive_phase import core as ftf_constructive_phase
from zcu_lab.v2.two_qubit.cz_amplitude import core as ftf_cz_amplitude
from zcu_lab.v2.two_qubit.idle_zz import core as ftf_idle_zz
from zcu_lab.v2.two_qubit.local_z import core as ftf_local_z
from zcu_lab.v2.two_qubit.rb import core as ftf_rb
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


# Explicit core declarations, including notebook-only experiments. No discovery,
# import of GUI definitions, mutable registry or kind registration occurs here.
# Changes to this declaration surface also bump the concrete mapping revisions.
def _grouped[R, C: ConfigBase](core: type[Experiment[R, C]]) -> GroupedAxesSpec[R, C]:
    axes = historical_axes(core)
    if not isinstance(axes, GroupedAxesSpec):
        raise ValueError(f"{core.__name__} requires grouped historical variables")
    return axes


MIGRATION_EXPERIMENTS = (
    _declaration(fastflux_distortion_acc_phase.AccPhaseExp),
    _declaration(fastflux_distortion_freq.FreqExp),
    _declaration(fastflux_distortion_phase.PhaseExp),
    _declaration(fastflux_mist.MistExp),
    _declaration(fastflux_t1.T1Exp),
    _declaration(fastflux_twotone.TwoToneExp),
    _declaration(ftf_chevron.ChevronExp),
    _declaration(ftf_conditional_phase.ConditionalPhaseExp),
    _declaration(ftf_conditional_spectroscopy.SpectroscopyExp),
    _declaration(ftf_constructive_phase.ConstructivePhaseExp),
    _declaration(ftf_cz_amplitude.CZAmplitudeExp),
    _declaration(ftf_idle_zz.IdleZZExp),
    _declaration(ftf_local_z.LocalZExp),
    _declaration(ftf_rb.RBExp),
    _declaration(jpa_auto_optimize.AutoOptimizeExp),
    _declaration(jpa_check.CheckExp),
    _declaration(jpa_flux.FluxExp),
    _declaration(jpa_flux_onetone.OneToneFluxExp),
    _declaration(jpa_freq.FreqExp),
    _declaration(jpa_power.PowerExp),
    _declaration(lookback.LookbackExp),
    _declaration(mist_flux_dep.FluxDepExp),
    _declaration(mist_power_dep_drive_freq.DriveFreqExp),
    _declaration(
        mist_power_dep_single_trace.PowerDepExp,
        schemas=_MIST_GAIN_SCHEMA,
    ),
    _declaration(mux_amp_rabi.MuxAmpRabiExp),
    _declaration(mux_twotone_spectrum.MuxFreqExp, source_tag="mux/freq"),
    _declaration(mux_len_rabi.MuxLenRabiExp),
    _declaration(mux_onetone.MuxOnetoneExp, source_tag="mux/onetone"),
    _declaration(mux_singleshot_ge.MuxGEExp),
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
    _declaration(onetone_flux_dep.FluxDepExp),
    _declaration(
        onetone_freq.FreqExp,
        schemas=_declaration(MEAN_SPEC).schemas,
        project_payload=reject_mean_projection,
    ),
    _declaration(onetone_power_dep.PowerDepExp),
    _declaration(singleshot_ac_stark.AcStarkExp),
    _declaration(singleshot_amp_rabi.AmpRabiExp),
    _declaration(singleshot_check.CheckExp),
    _declaration(singleshot_ge.GE_Exp),
    _declaration(singleshot_len_rabi.LenRabiExp),
    _declaration(singleshot_mist_freq.FreqDepExp),
    _declaration(singleshot_mist_power.PowerExp),
    _declaration(singleshot_mist_power_freq.FreqPowerExp),
    _declaration(singleshot_mist_pre_freq.PreFreqExp),
    _declaration(singleshot_reset_check.ResetCheckExp),
    _declaration(singleshot_t1.T1Exp),
    _declaration(singleshot_t1_tone.T1WithToneExp),
    _declaration(twotone_ac_stark.AcStarkExp),
    _declaration(twotone_ac_stark_ramsey.AcStarkRamseyExp),
    _declaration(twotone_allxy.AllXY_Exp),
    _declaration(twotone_ckp.CKP_Exp),
    _declaration(twotone_dispersive.DispersiveExp),
    _declaration(twotone_fluxdep.FreqFluxExp),
    _declaration(twotone_freq.FreqExp),
    _declaration(twotone_power_dep.PowerExp),
    _declaration(AMP_RABI_V3),
    _declaration(twotone_rabi_len_rabi.LenRabiExp),
    _declaration(twotone_reset_bath_freq_gain.FreqGainExp),
    _declaration(twotone_reset_bath_length.LengthExp),
    _declaration(twotone_reset_bath_phase.PhaseExp),
    _declaration(twotone_reset_dual_tone_freq.FreqExp),
    _declaration(twotone_reset_dual_tone_length.LengthExp),
    _declaration(twotone_reset_dual_tone_power.PowerExp),
    _declaration(twotone_reset_rabi_check.RabiCheckExp),
    _declaration(twotone_reset_single_tone_freq.FreqExp),
    _declaration(twotone_reset_single_tone_length.LengthExp),
    _declaration(twotone_ro_optimize_freq.FreqExp),
    _declaration(
        twotone_ro_optimize_freq_gain.FreqGainExp,
        source_tag="twotone/ge/ro_optimize/freq",
    ),
    _declaration(twotone_ro_optimize_length.LengthExp),
    _declaration(twotone_ro_optimize_power.PowerExp),
    _declaration(twotone_time_domain_cpmg.CPMG_Exp),
    _declaration(twotone_time_domain_t1.T1Exp),
    _declaration(twotone_time_domain_t1_with_tone.T1WithToneExp),
    _declaration(twotone_time_domain_scan_t1_with_tone.ScanT1WithToneExp),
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
