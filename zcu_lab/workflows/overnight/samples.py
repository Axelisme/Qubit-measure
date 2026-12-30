"""Fixed-flux monitoring rows, shared by live append and manual re-export."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from zcu_tools.datafile import JsonObject

from zcu_lab.v2.support.flux import record_flux_frame
from zcu_lab.workflows.common.samples import (
    SampleRow,
    append_sample,
    lifetime_diagnostics,
    lifetime_values,
    native_devices,
    sample_row,
)

if TYPE_CHECKING:
    from zcu_lab.workflows.overnight.workflow import OvernightPlan, OvernightPoint
    from zcu_lab.workflows.overnight_mux.workflow import OvernightMuxQubit


def pair_fields(point: OvernightPoint | OvernightMuxQubit) -> JsonObject:
    """Project a monitoring pair's accepted us values, statuses and both models."""
    encoded = point.model_dump(mode="json")
    return {
        **lifetime_values("t1", point.t1_status, point.t1_us, point.t1_error_us),
        "t1": lifetime_diagnostics(
            point.t1_status, point.t1_reason, encoded["t1_models"]
        ),
        **lifetime_values("t2e", point.t2_status, point.t2_us, point.t2_error_us),
        "t2echo": lifetime_diagnostics(
            point.t2_status, point.t2_reason, encoded["t2_models"], detune_mhz=0.0
        ),
    }


def point_sample(
    run_id: str, plan: OvernightPlan, point: OvernightPoint, directory: Path
) -> SampleRow:
    """Build one row per round, preserving fixed pulse/readout settings and UTC times.

    Devices come from the final saved T1/Echo acquisition, or null if neither
    completed. flux_setpoint is the commanded value. Primary rejected values stay null.
    Missing device values contribute zero. Present invalid values raise
    ValueError naming the device before any row is appended.
    """
    devices = native_devices(
        directory, tuple(f for f in (point.t1_file, point.t2_file) if f)
    )
    fields = pair_fields(point)
    fields.update(
        {
            "round_index": point.round_index,
            "status": point.status,
            "scheduled_start": point.scheduled_start.isoformat(),
            "actual_start": point.actual_start.isoformat()
            if point.actual_start
            else None,
            "flux_setpoint": {
                "device": plan.flux_dev,
                "value": point.flux,
                "unit": plan.flux_unit,
            },
            "flux_frame": record_flux_frame(plan.flux_frame, devices),
            "devices": None
            if devices is None
            else {name: dict(info) for name, info in devices.items()},
            "t1_file": point.t1_file,
            "t2echo_file": point.t2_file,
            "echo_relax_delay_us": point.echo_relax_delay_us,
            "echo_t1_source": point.echo_t1_source,
            "settings": {
                "qub_pulse": plan.qub_pulse.model_dump(mode="json"),
                "readout": plan.readout.model_dump(mode="json"),
            },
        }
    )
    return sample_row(f"{run_id}/round/{point.round_index}", fields)


def append_point_sample(
    run_id: str, plan: OvernightPlan, point: OvernightPoint, directory: Path
) -> None:
    """Append after commit to the captured entry, or skip when result_path is None.

    I/O errors propagate after commit; manual --result can replay the stable key.
    """
    if plan.result_path is None:
        return
    qubit = plan.snapshot.roles["qubit"]
    if not isinstance(qubit, str):
        raise ValueError("Sample export requires one qubit name")
    append_sample(
        plan.result_path,
        qubit,
        run_id,
        plan.snapshot.point,
        point_sample(run_id, plan, point, directory),
    )
