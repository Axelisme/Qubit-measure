"""Lab period calibration policy injected into the standalone fluxdep app."""

from math import copysign

from zcu_tools.analysis.fluxdep.models import (
    SpectrumResult,
    spectrum_device_value_at_flux,
)
from zcu_tools.cfg_model import validate_device_name
from zcu_tools.gui.app.fluxdep.core import (
    ComponentExportPlan,
    FluxWritebackReceipt,
)
from zcu_tools.resources.entry.schema import ComponentSchema

from zcu_lab.components.fluxonium import QubitSchema
from zcu_lab.components.qubit import QubitFluxCalibration


# ADR-0082: standalone export updates the selected device span, not component offset.
def plan_fluxdep_export(
    component: ComponentSchema, spectrum: SpectrumResult
) -> ComponentExportPlan:
    """Update the default flux device's signed period, never its component offset.

    component is a detached lab fluxonium projection. spectrum supplies the
    fitted affine calibration. Preserve the stored period direction,
    initially positive, and update its magnitude. Other device periods and the
    current offset are unchanged: dataset alignment can predate a flux jump.
    The exporter separately writes declared EJ/EC/EL fields.

    Missing flux_dev returns a skipped receipt with the next operator action.
    Wrong component types, invalid names, nonfinite points or zero fitted span
    raise ValueError before export. No snapshot, device catalog or I/O is used.
    """
    if not isinstance(component, QubitSchema):
        raise ValueError("fluxdep export requires a lab fluxonium component")
    source = component.flux_dev
    if source is None:
        return ComponentExportPlan(
            {},
            FluxWritebackReceipt(
                "skipped",
                None,
                "flux_dev is not configured. Set the swept device name before exporting its period.",
            ),
        )
    validate_device_name(source)
    fitted = QubitFluxCalibration(
        half=spectrum_device_value_at_flux(spectrum, flux=0.5),
        integer=spectrum_device_value_at_flux(spectrum, flux=0.0),
        period=spectrum["period"],
    )
    period = copysign(abs(fitted.period), component.flux.period.get(source, 1.0))
    return ComponentExportPlan(
        {f"flux.period.{source}": period},
        FluxWritebackReceipt("written", source, None),
    )
