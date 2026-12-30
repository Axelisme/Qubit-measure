from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from zcu_tools.analysis.fitting.singleshot_rabi import RabiJointFitSummary
from zcu_tools.cfg_model import CircleClassifier
from zcu_tools.gui.app.measure.adapter import WritebackItem
from zcu_tools.gui.app.measure.writeback import (
    calibrated_module_writeback,
    require_run_settings,
)
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg, ReadoutCfg


def rabi_calibration_writeback(
    fit: RabiJointFitSummary,
    readout: ReadoutCfg | None,
    parameters: DocumentSetCapture | None,
) -> Sequence[WritebackItem]:
    """Propose the readout the Run used, with the complete fitted circle.

    The target is the resonator readout slot bound in parameters. Fit
    centers/radius are raw ADC divided by readout length, without offset.
    Invalid/nonfinite fits yield no items. With a valid fit, a missing readout
    or capture, or an unbound slot, raises WritebackUnavailableError; more than
    one Mux tone raises ValueError.
    """
    calibration_is_finite = (
        fit.backend.valid
        and np.isfinite([fit.g_center.real, fit.g_center.imag]).all()
        and np.isfinite([fit.e_center.real, fit.e_center.imag]).all()
        and np.isfinite(fit.radius)
        and np.isfinite(fit.confusion_matrix).all()
    )
    if not calibration_is_finite:
        return []
    readout, parameters = require_run_settings(readout, parameters)
    if isinstance(readout, PulseReadoutCfg):
        path = "classifier"
    else:
        if len(readout.tones) != 1:
            raise ValueError("Rabi writeback requires exactly one readout ADC")
        path = "tones.0.classifier"
    return [
        calibrated_module_writeback(
            parameters,
            readout,
            target="$resonator.module.readout",
            description="Rabi fitted centers, radius and prepared-to-measured confusion",
            field_updates={
                path: CircleClassifier(
                    g_center=fit.g_center,
                    e_center=fit.e_center,
                    radius=fit.radius,
                    confusion_matrix=fit.confusion_matrix.tolist(),
                )
            },
        )
    ]
