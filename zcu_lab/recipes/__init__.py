"""Explicit user recipe declarations supplied only by composition roots."""

from .amplitude_rabi import DEFINITION as AMPLITUDE_RABI
from .cpmg import DEFINITION as CPMG
from .heralded_conditional_phase import (
    DEFINITION as TWO_QUBIT_CONDITIONAL_PHASE_HERALDED,
)
from .heralded_rb import DEFINITION as TWO_QUBIT_RB_HERALDED
from .lookback import DEFINITION as LOOKBACK
from .mist_drive_frequency import DEFINITION as MIST_DRIVE_FREQUENCY
from .mist_flux_dep import DEFINITION as MIST_FLUX_DEP
from .mist_power_trace import DEFINITION as MIST_POWER_TRACE
from .mux_amp_rabi import DEFINITION as MUX_AMP_RABI
from .mux_len_rabi import DEFINITION as MUX_LEN_RABI
from .mux_onetone import DEFINITION as MUX_ONETONE
from .mux_onetone_flux_global import DEFINITION as MUX_ONETONE_FLUX_GLOBAL
from .mux_onetone_flux_local import DEFINITION as MUX_ONETONE_FLUX_LOCAL
from .mux_singleshot_ge import DEFINITION as MUX_SINGLESHOT_GE
from .mux_t1 import DEFINITION as MUX_T1
from .mux_t2echo import DEFINITION as MUX_T2ECHO
from .mux_t2ramsey import DEFINITION as MUX_T2RAMSEY
from .mux_twotone_flux_global import DEFINITION as MUX_TWOTONE_FLUX_GLOBAL
from .mux_twotone_flux_local import DEFINITION as MUX_TWOTONE_FLUX_LOCAL
from .mux_twotone_spectrum import DEFINITION as MUX_TWOTONE_SPECTRUM
from .onetone_range_find import DEFINITION as ONETONE_RANGE_FIND
from .onetone_spectrum import DEFINITION as ONETONE_SPECTRUM
from .onetone_spectrum_over_flux import DEFINITION as ONETONE_FLUX
from .onetone_spectrum_over_power import DEFINITION as ONETONE_POWER
from .raman_gf import DEFINITION as RAMAN_GF
from .readout_chain_amp_rabi import DEFINITION as READOUT_CHAIN_AMP_RABI
from .readout_chain_len_rabi import DEFINITION as READOUT_CHAIN_LEN_RABI
from .readout_chain_t1 import DEFINITION as READOUT_CHAIN_T1
from .readout_chain_t2echo import DEFINITION as READOUT_CHAIN_T2ECHO
from .readout_chain_t2ramsey import DEFINITION as READOUT_CHAIN_T2RAMSEY
from .readout_chain_x180_t1 import DEFINITION as READOUT_CHAIN_X180_T1
from .readout_tune_auto import DEFINITION as READOUT_TUNE_AUTO
from .readout_tune_freq import DEFINITION as READOUT_TUNE_FREQ
from .readout_tune_freq_gain import DEFINITION as READOUT_TUNE_FREQ_GAIN
from .readout_tune_length import DEFINITION as READOUT_TUNE_LENGTH
from .readout_tune_power import DEFINITION as READOUT_TUNE_POWER
from .singleshot_ge import DEFINITION as SINGLESHOT_GE
from .stirap_amplitude import DEFINITION as STIRAP_AMPLITUDE
from .stirap_delay import DEFINITION as STIRAP_DELAY
from .stirap_detuning import DEFINITION as STIRAP_DETUNING
from .t1 import DEFINITION as T1
from .t1_cov import DEFINITION as T1_COV
from .t2echo import DEFINITION as T2ECHO
from .t2ramsey import DEFINITION as T2RAMSEY
from .time_rabi import DEFINITION as TIME_RABI
from .two_qubit_conditional_phase import DEFINITION as TWO_QUBIT_CONDITIONAL_PHASE
from .two_qubit_constructive_phase import DEFINITION as TWO_QUBIT_CONSTRUCTIVE_PHASE
from .two_qubit_cz_amplitude import DEFINITION as TWO_QUBIT_CZ_AMPLITUDE
from .two_qubit_local_z import DEFINITION as TWO_QUBIT_LOCAL_Z
from .two_qubit_rb import DEFINITION as TWO_QUBIT_RB
from .twotone_flux_dep import DEFINITION as TWOTONE_FLUX_DEP
from .twotone_spectrum import DEFINITION as TWOTONE_SPECTRUM

RECIPES = (
    LOOKBACK,
    MIST_POWER_TRACE,
    MIST_DRIVE_FREQUENCY,
    ONETONE_SPECTRUM,
    ONETONE_FLUX,
    ONETONE_POWER,
    SINGLESHOT_GE,
    T2RAMSEY,
    T2ECHO,
    CPMG,
    T1,
    T1_COV,
    READOUT_CHAIN_AMP_RABI,
    READOUT_CHAIN_LEN_RABI,
    READOUT_CHAIN_T2RAMSEY,
    READOUT_CHAIN_T2ECHO,
    READOUT_CHAIN_X180_T1,
    READOUT_CHAIN_T1,
    READOUT_TUNE_POWER,
    READOUT_TUNE_LENGTH,
    READOUT_TUNE_FREQ,
    READOUT_TUNE_FREQ_GAIN,
    READOUT_TUNE_AUTO,
    AMPLITUDE_RABI,
    TIME_RABI,
    TWOTONE_SPECTRUM,
    MIST_FLUX_DEP,
    MUX_ONETONE,
    ONETONE_RANGE_FIND,
    TWOTONE_FLUX_DEP,
    MUX_TWOTONE_SPECTRUM,
    MUX_AMP_RABI,
    MUX_LEN_RABI,
    MUX_T1,
    MUX_T2RAMSEY,
    MUX_T2ECHO,
    MUX_SINGLESHOT_GE,
    MUX_ONETONE_FLUX_GLOBAL,
    MUX_ONETONE_FLUX_LOCAL,
    MUX_TWOTONE_FLUX_GLOBAL,
    MUX_TWOTONE_FLUX_LOCAL,
    STIRAP_AMPLITUDE,
    STIRAP_DELAY,
    STIRAP_DETUNING,
    RAMAN_GF,
    TWO_QUBIT_CZ_AMPLITUDE,
    TWO_QUBIT_LOCAL_Z,
    TWO_QUBIT_CONSTRUCTIVE_PHASE,
    TWO_QUBIT_CONDITIONAL_PHASE,
    TWO_QUBIT_CONDITIONAL_PHASE_HERALDED,
    TWO_QUBIT_RB,
    TWO_QUBIT_RB_HERALDED,
)
