"""Loss-dependent physical model of one single-fluxonium DC point."""

from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import DriveSource
from zcu_tools.simulate.fluxonium import FluxoniumNoise, SingleFluxoniumModel
from zcu_tools.simulators.single_fluxonium.config.schema import SingleFluxoniumSettings
from zcu_tools.simulators.single_fluxonium.environment.numeric import (
    SingleFluxoniumFacts,
)
from zcu_tools.simulators.single_fluxonium.environment.readout import (
    dispersive_resonator,
    readout_model,
)


def build_facts(
    settings: SingleFluxoniumSettings,
    model: SingleFluxoniumModel,
    history: routing.RoutingHistory | None,
) -> SingleFluxoniumFacts:
    """Attach settings' drives, losses and cavity to one fixed-DC structure.

    model must come from build_structure for the same settings, but its losses
    (q_cap, q_ind, xqp, aphi) may differ. history is borrowed by the ModelSource;
    None gives it its own. Numeric failures propagate after closing the partial
    source. The caller closes the returned facts' source.
    """
    qubit = settings.chip.qubit
    charge = model.charge_operator()
    drives = tuple(
        DriveSource(
            line.name,
            line.charge_drive_ghz_per_gain.real * charge,
            -line.charge_drive_ghz_per_gain.imag * charge,
        )
        for line in settings.drive_lines.values()
    )
    noise = FluxoniumNoise(qubit.q_cap, qubit.q_ind, qubit.xqp, qubit.aphi)
    resonator = dispersive_resonator(settings)
    source = model.model_source(
        drives,
        noise=noise,
        resonator=resonator,
        slow_envelope_segments_per_period=settings.numerics.slow_envelope_segments_per_period,
        history=history,
    )
    try:
        return SingleFluxoniumFacts(
            model, source, readout_model(settings, model, source), noise, resonator
        )
    except Exception:
        source.close()
        raise
