"""Prepare and playback prices for calibrated single-tone plateaus."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._dispatch_guard import unshared_driven_input
from ._gain_plan import build_plan, period_builder
from ._prepare_keys import group_keys
from .kernel import KernelContext, SegmentTable
from .kernels.dyson import DysonKernel
from .kernels.floquet_period import FloquetPeriodKernel

if TYPE_CHECKING:
    from ._dispatch import Classifier


def classify_plateaus(router: "Classifier", rows: NDArray[np.int64]) -> None:
    """Try the estimated order for calibrated rows and legacy order elsewhere.

    rows are in-scope plateau rows after explicit segment instructions. The
    price uses the full default plateau inventory rather than a worker subset.
    """
    if not len(rows):
        return
    table = router.table
    rwa = ("single_tone_rwa",) if "single_tone_rwa" in router.kernels else ()
    optimized = ("dyson", *rwa, "floquet_period")
    if len(router.candidate_order(optimized, ())) > 1:
        inventory = np.flatnonzero(router.domains["plateau"])
        if router.geometry.routes:
            inventory = inventory[~np.isin(inventory, tuple(router.geometry.routes))]
        priced, order = _preference(table, inventory, router.context)
        in_scope = router.scope[priced]
        priced, order = priced[in_scope], order[in_scope]
        for candidates in np.unique(order, axis=0):
            selected = priced[np.all(order == candidates, axis=1)]
            ordered = tuple(str(name) for name in candidates if name in optimized)
            router.accept("plateau", selected, (*ordered, "t6"))
        rows = rows[~np.isin(rows, priced)]
    if not len(rows):
        return
    distinct = unshared_driven_input(table)[rows] & (table.duration_ns[rows] <= 10000)
    router.accept("plateau", rows[distinct], (*rwa, "floquet_period", "dyson", "t6"))
    router.accept("plateau", rows[~distinct], ("dyson", *rwa, "floquet_period", "t6"))


def _period_build_work(table: SegmentTable, row: int, context: KernelContext) -> float:
    model = table.model(context.source, row)
    port = int(table.tone_port[row, 0])
    frequency = float(table.tone_frequency_ghz[row, 0])
    gain = float(table.tone_amplitude[row, 0])
    planned = build_plan(context, model, port, frequency, gain)
    builder = (
        period_builder(model, port, frequency, gain) if planned is None else planned[1]
    )
    # Charge the selected builder, not a pilot. Continuations still have to
    # build and certify their own grid, so quote the independent work ceiling.
    return 0.3 * 234 if builder.kind == "sambe" else builder.work_limit


def _preference(
    table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
) -> tuple[NDArray[np.int64], NDArray[np.str_]]:
    """Return calibrated rows and their guard trial order, excluding terminal T6.

    rows is the structurally eligible default plateau inventory. In the
    measured sub-GHz range, charge model/key construction once and compare
    playback per row. Quotes approximate warm CPU work, not admission or
    scheduler cost. Keep the legacy order outside the calibration envelope.
    """
    carrier = np.abs(table.tone_frequency_ghz[rows, 0])
    duration = table.duration_ns[rows]
    rows = rows[(carrier >= 0.5) & (carrier < 1) & (duration >= 8) & (duration <= 1000)]
    if not len(rows):
        return rows, np.empty((0, 3), dtype=str)
    models = group_keys(DysonKernel(), table, rows, context)
    sizes = np.array(
        [
            len(table.model(context.source, row).energies_ghz)
            for row in models.representative
        ]
    )[models.inverse]
    calibrated = (sizes >= 16) & (sizes <= 32)
    rows = rows[calibrated]
    if not len(rows):
        return rows, np.empty((0, 3), dtype=str)
    relative_size = sizes[calibrated] / 21
    models = group_keys(DysonKernel(), table, rows, context)
    periods = group_keys(FloquetPeriodKernel(), table, rows, context)
    work = np.array(
        [_period_build_work(table, int(row), context) for row in periods.representative]
    )
    strength = np.empty(len(periods.keys))
    transfer = np.empty(len(periods.keys), dtype=bool)
    for index, row in enumerate(periods.representative):
        model = table.model(context.source, row)
        drive = model.drives[table.tone_port[row, 0]]
        strength[index] = abs(table.tone_amplitude[row, 0]) * (
            np.max(np.abs(drive.in_phase_ghz)) + np.max(np.abs(drive.quadrature_ghz))
        )
        transfer[index] = bool(model.coherence_groups)
    duration = table.duration_ns[rows]
    turns = duration * np.abs(table.tone_frequency_ghz[rows, 0])

    # The nested period build scales as Hilbert-space work. Scalar phase
    # translation and bath stepping still cost work on every playback.
    period = (
        0.0004
        * work[periods.inverse]
        / periods.counts[periods.inverse]
        * (relative_size * 21 / 32) ** 3
    )
    period += (
        (0.00015 + 0.00003 * turns)
        * relative_size**3
        * np.where(transfer[periods.inverse], 1.5, 1.0)
    )

    # RWA prepares dense real generators. Duration joins the exact period key
    # to guarantee equal retention without running the retention selector.
    _, inverse, counts = np.unique(
        np.rec.fromarrays([periods.inverse, duration]),
        return_inverse=True,
        return_counts=True,
    )
    action = strength[periods.inverse] * duration
    rwa = 0.00085 * relative_size**6 / counts[inverse]
    rwa += (0.00065 + 0.00018 * np.minimum(5, action / 0.1)) * relative_size**3

    # Count common-input contractions by model and port. A row after a drive
    # without a prefix certificate must also pay to contract its own paths.
    unshared = unshared_driven_input(table)[rows]
    input_groups = np.zeros(len(rows), dtype=np.int64)
    if table.prefix_group is not None:
        input_groups = np.array(
            [
                0 if (group := table.prefix_group[row]) is None else group + 1
                for row in rows
            ]
        )
    input_groups[unshared] = -1 - rows[unshared]
    if context.initial_densities is not None:
        input_groups = -1 - rows
    _, inverse, counts = np.unique(
        np.rec.fromarrays([models.inverse, table.tone_port[rows, 0], input_groups]),
        return_inverse=True,
        return_counts=True,
    )
    dyson = 0.1 * relative_size**4 / models.counts[models.inverse]
    dyson += 0.3 * relative_size**4 / counts[inverse] + 0.0005 * relative_size**2
    estimates = np.column_stack((dyson, rwa, period))
    return rows, np.array(("dyson", "single_tone_rwa", "floquet_period"))[
        np.argsort(estimates, axis=1, stable=True)
    ]
