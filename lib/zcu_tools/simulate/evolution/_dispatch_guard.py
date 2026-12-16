"""Guard outcomes and shared preparation work for one dispatch scope."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._carrier_plan import ramp_families_for_rows
from ._planning import Geometry
from ._prepare_keys import KeyGroups
from .kernel import (
    GuardPreparation,
    GuardResult,
    Kernel,
    KernelContext,
    Prepared,
    SegmentTable,
)
from .kernels.common_frame_kernel import CommonFrameKernel
from .kernels.multitone_gate import MultitoneGateKernel
from .kernels.slow_envelope import low_carrier

FULL_LOSS_PRECONDITIONS = {
    "full_loss": "collapse operators require CPU dop853",
    "full_loss_flux": "collapse operators require fixed flux and no supplied flux waveform",
}


def domains(geometry: Geometry) -> dict[str, NDArray[np.bool_]]:
    """Partition structural row domains before costs and numerical guards.

    Each domain's classifier owns its named candidate choices.
    """
    table = geometry.table
    secular_only = ~table.has_collapse_operators
    flux = geometry.flux_drive & (table.tones > 0) & secular_only
    ordinary = ~flux & secular_only
    constant = table.constant_envelopes(np.arange(len(table.timeline), dtype=np.int64))
    single = ordinary & (table.tones == 1)
    slow = single & constant
    if table.tone_frequency_ghz.shape[1]:
        slow &= low_carrier(table.tone_frequency_ghz[:, 0])
    adiabatic = geometry.flux_drive & (table.tones == 0) & secular_only
    return {
        "idle": (table.tones == 0) & ~adiabatic & secular_only,
        "adiabatic": adiabatic,
        "flux": flux,
        "slow": slow,
        "plateau": single & constant & ~slow,
        "shaped": single & ~constant,
        "two": ordinary & (table.tones == 2) & constant,
        "multiple": ordinary & (((table.tones == 2) & ~constant) | (table.tones >= 3)),
    }


def explicit_preconditions(
    geometry: Geometry,
    family: str,
    rows: NDArray[np.int64],
    two_tone: NDArray[np.bool_],
) -> dict[int, str]:
    """Find pinned rows rejected before key construction and their first reason.

    rows indexes geometry.table. two_tone is the complete geometry's fixed-flux
    constant-pair domain. Other structural checks stay with the chosen kernel.
    """
    table = geometry.table
    failures = [
        (
            geometry.reject_jump_flux[rows],
            FULL_LOSS_PRECONDITIONS["full_loss_flux"],
        )
    ]
    if family != "dop853":
        failures.append(
            (table.has_collapse_operators[rows], FULL_LOSS_PRECONDITIONS["full_loss"])
        )
    if family not in ("adiabatic_map", "flux_dop853"):
        failures.append((geometry.flux_drive[rows], "cannot represent a flux drive"))
    if family == "shaped_sambe":
        failures.append(
            (
                (table.tones[rows] != 1) | table.constant_envelopes(rows),
                "requires one shaped tone",
            )
        )
    if family == "floquet":
        failures.append((~two_tone[rows], "requires two constant tones"))
    reasons = {}
    for failed, reason in failures:
        for row in rows[failed]:
            reasons.setdefault(int(row), reason)
    return reasons


@dataclass(frozen=True)
class Guarded:
    rows: NDArray[np.int64]
    result: GuardResult
    preparations: tuple[GuardPreparation, ...]

    @property
    def accepted(self) -> NDArray[np.int64]:
        return self.rows[self.result.accepted]

    @property
    def rejected(self) -> NDArray[np.int64]:
        return self.rows[~self.result.accepted]


def prepare(
    kernel: Kernel,
    keys: NDArray[np.void],
    table: SegmentTable,
    rows: NDArray[np.int64],
    context: KernelContext,
) -> Prepared:
    """Prepare aligned key representatives and record the work in routing telemetry.

    Keys, representatives, budget and failure semantics follow Kernel.prepare.
    """
    routing = context.work_plan.routing
    # The multitone gate counts only the producer of each evolve-local key.
    if not isinstance(kernel, MultitoneGateKernel):
        routing.prepared_keys(kernel.name, len(keys))
    with routing.measure(kernel.name, "prepare"):
        return kernel.prepare(keys, table, rows, context)


def guard_key(
    kernel: Kernel,
    table: SegmentTable,
    context: KernelContext,
    rows: NDArray[np.int64],
    handoff: GuardPreparation | None = None,
) -> Guarded:
    """Return the evaluated rows and products for accepted or executable work.

    A common-frame handoff can cover new row admissions without another build.
    """
    routing = context.work_plan.routing
    with routing.measure(kernel.name, "prepare"):
        if handoff is None:
            result = kernel.guard_prepared(table, rows, context)
        elif isinstance(kernel, CommonFrameKernel):
            result = kernel.admit_prepared(handoff.prepared, table, rows, context)
        else:
            raise TypeError("only common frame accepts a coefficient handoff")
    if result is None:
        raise RuntimeError(
            f"kernel {kernel.name} declares guard_builds without a handoff"
        )
    if routing.enabled and handoff is None:
        routing.prepared_keys(
            kernel.name, sum(len(p.keys) for p in result.preparations)
        )
    preparations = result.preparations
    if (
        handoff is not None
        and len(preparations) == 1
        and preparations[0].prepared is handoff.prepared
    ):
        preparations = (handoff,)
    return Guarded(rows, result, preparations)


def pending_state_rows(
    kernel: Kernel,
    table: SegmentTable,
    groups: KeyGroups,
    local: NDArray[np.bool_],
    context: KernelContext,
) -> list[int]:
    """Find local keys whose inspection must wait for actual row inputs."""
    rows_needing_state = []
    for index, rows in groups.selections():
        if not local[index] or all(
            context.timeline_input(table, int(row)) is not None for row in rows
        ):
            continue
        pending = guard_key(kernel, table, context, rows).result.needs_state
        if pending is not None:
            rows_needing_state.extend(map(int, rows[pending]))
    return rows_needing_state


def eager_sambe_keys(
    groups: KeyGroups,
    table: SegmentTable,
    context: KernelContext,
    seeded: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Expand eager local keys to their timeline-local spectral groups."""
    eager = seeded & ~groups.shared
    if not np.any(eager):
        return eager

    # The original worker call shared spectral work across duration keys. Do
    # not leave some of the same timeline's spectral group in that worker.
    timelines = table.timeline[groups.representative]
    local = np.flatnonzero(~groups.shared & np.isin(timelines, timelines[eager]))
    families = ramp_families_for_rows(table, groups.representative[local], context)
    # Use the identity of the immutable WorkPlan records, not their row lists.
    buckets = [
        (timeline, id(family))
        for timeline, family in zip(timelines[local], families, strict=True)
    ]
    advanced = {
        bucket
        for bucket, selected in zip(buckets, eager[local], strict=True)
        if selected
    }
    eager[local] = [bucket in advanced for bucket in buckets]
    return eager


def unshared_driven_input(table: SegmentTable) -> NDArray[np.bool_]:
    """Mark rows after a drive without a shared prefix input certificate.

    Rows are timeline-major and chronological. A preceding drive in another
    timeline does not change the source input. Certificates retain Dyson's
    shared input contraction; no-drive histories retain its cheap source path.
    """
    index = np.arange(len(table.timeline))
    first = np.searchsorted(table.timeline, table.timeline, side="left")
    last_drive = np.maximum.accumulate(np.where(table.tones > 0, index, -1))
    previous_drive = np.r_[-1, last_drive[:-1]]
    shared = (
        np.fromiter(
            (group is not None for group in table.prefix_group),
            dtype=bool,
            count=len(index),
        )
        if table.prefix_group is not None
        else np.zeros(len(index), dtype=bool)
    )
    return (previous_drive >= first) & ~shared
