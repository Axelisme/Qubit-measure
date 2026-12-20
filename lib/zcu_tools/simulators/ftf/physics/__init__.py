"""Fixed-coordinate joint FTF circuits, multilevel baths and parent readout.

Pure numeric GHz/ns/K inputs only. Environment owns YAML/device/channel mapping;
Evolution owns propagation and ADC owns the shared-line conditional field solve.
"""

from zcu_tools.simulators.ftf.physics._photon_storage import (
    PhotonPointKey,
    photon_point_key,
)
from zcu_tools.simulators.ftf.physics.cavity import CavityDrive, CavityResponse
from zcu_tools.simulators.ftf.physics.flux import (
    FluxTrack,
    flux_waveform,
    plateau_boundaries,
    schedule,
)
from zcu_tools.simulators.ftf.physics.model import (
    FluxDynamics,
    JointModel,
    flux_expansion,
    model_source,
    readout_model,
    secular_model,
)
from zcu_tools.simulators.ftf.physics.parameters import (
    FluxoniumCircuit,
    JointParameters,
    Resonator,
    SquidCircuit,
)
from zcu_tools.simulators.ftf.physics.photon_transitions import (
    PHOTON_CEILINGS,
    PHOTON_LIMIT,
    PhotonNumericsMismatch,
    PhotonTransitions,
    transfer_from_rates,
)
