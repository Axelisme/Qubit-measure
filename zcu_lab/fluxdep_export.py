"""Lab period fields written by the standalone fluxdep app."""

from zcu_tools.analysis.fluxdep.flux_frame import (
    DerivedFluxFrame,
    plan_period_writeback,
)
from zcu_tools.gui.app.fluxdep.core import ComponentExportPlan
from zcu_tools.resources.entry.schema import ComponentSchema

from zcu_lab.components.fluxonium import QubitSchema


# ADR-0082: lab maps the planned periods to its schema, never the dataset offset.
def plan_fluxdep_export(
    component: ComponentSchema, derived: DerivedFluxFrame
) -> ComponentExportPlan:
    """Plan only flux.period fields for a detached lab fluxonium component.

    derived supplies the dataset frame and the evidence for relative directions.
    The numerical rule compares it with stored signed periods, not with flux_dev,
    offset, or units. Return period paths and warnings without modifying either
    input or touching files. A different schema raises ValueError.
    """
    if not isinstance(component, QubitSchema):
        raise ValueError("Fluxdep export requires a lab fluxonium component.")
    plan = plan_period_writeback(component.flux.period, derived)
    return ComponentExportPlan(
        {f"flux.period.{device}": period for device, period in plan.periods.items()},
        plan.warnings,
    )
