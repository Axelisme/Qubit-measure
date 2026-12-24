"""Prepare and playback prices for calibrated single-tone plateaus."""

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ._dispatch_guard import unshared_driven_input
from ._gain_plan import SAMBE_BUILD_WORK, build_plan, period_builder
from ._prepare_keys import bindable_input, binding_density, group_keys
from ._quote_scope import quote_rows
from .kernel import KernelContext, SegmentTable
from .kernels._rwa_fourier import EDGE_GHZ
from .kernels.dyson import DysonKernel, has_input_coherence
from .kernels.floquet_period import FloquetPeriodKernel
from .workplan import FactKey

_ALTERNATIVES = ("single_tone_rwa", "floquet_period", "t6")


class _Prices(NamedTuple):
    """Schedule-wide prices and sharing groups, aligned to calibrated rows."""

    rows: NDArray[np.int64]
    alternative_ms: NDArray[np.float64]
    model: NDArray[np.int64]
    contraction: NDArray[np.int64]
    relative_24: NDArray[np.float64]
    build_ms: NDArray[np.float64]


if TYPE_CHECKING:
    from ._dispatch import Classifier


def classify_plateaus(router: "Classifier", rows: NDArray[np.int64]) -> None:
    """Try the estimated order for calibrated rows and legacy order elsewhere.

    rows are in-scope plateau rows after explicit segment instructions. The
    price uses the Schedule's independent executions, not a worker subset.
    """
    if not len(rows):
        return
    table = router.table
    rwa = ("single_tone_rwa",) if "single_tone_rwa" in router.kernels else ()
    if router.context.families is None:
        prices = _quoted_order(router)
        if prices is not None:
            _try_priced(router, prices)
            rows = rows[~np.isin(rows, prices.rows)]
    if not len(rows):
        return
    distinct = unshared_driven_input(table)[rows] & (table.duration_ns[rows] <= 10000)
    router.accept("plateau", rows[distinct], (*rwa, "floquet_period", "dyson", "t6"))
    router.accept("plateau", rows[~distinct], ("dyson", *rwa, "floquet_period", "t6"))


def _dyson_ms(prices: _Prices, users: NDArray[np.int64]) -> NDArray[np.float64]:
    """Charge only users still able to share preparation and contraction."""
    models = prices.model[users]
    bindings = prices.contraction[users]
    size = prices.relative_24[users]
    prepare = 40 / np.bincount(models)[models]
    paths = prices.build_ms[users] / np.bincount(bindings)[bindings]
    return (prepare + paths) * size**4 + 0.25 * size**2


def _try_priced(router: "Classifier", prices: _Prices) -> None:
    """Reprice when users leave, never treating a rejected offer as a winner."""
    costs = prices.alternative_ms.copy()
    if "single_tone_rwa" not in router.kernels:
        costs[:, 0] = np.inf
    pending = np.flatnonzero(router.scope[prices.rows])
    checked = False
    while len(pending):
        rows = prices.rows[pending]
        dyson = np.full(len(pending), np.inf)
        eligible = (
            router.names[rows] == "dyson" if checked else np.ones(len(rows), dtype=bool)
        )
        dyson[eligible] = _dyson_ms(prices, pending[eligible])
        best = costs[pending].argmin(axis=1)
        cheaper = costs[pending, best] < dyson
        if np.any(cheaper):
            for column, family in enumerate(_ALTERNATIVES):
                offered = pending[cheaper & (best == column)]
                if not len(offered):
                    continue
                selected = prices.rows[offered]
                router.try_kernel(router.require(family, selected), selected)
                costs[offered, column] = np.inf
            # A rejected cheaper guard leaves an accepted Dyson offer intact.
            pending = pending[np.isin(router.names[rows], ("", "dyson"))]
        elif not checked:
            router.try_kernel(router.require("dyson", rows), rows)
            checked = True
        else:
            exhausted = rows[~eligible]
            if len(exhausted):
                router.finish_candidates(
                    "plateau", exhausted, (*_ALTERNATIVES, "dyson")
                )
            break
    if router.trace is not None or router.capture is not None:
        for column, family in enumerate(_ALTERNATIVES):
            if family in router.kernels:
                untested = router.scope[prices.rows] & np.isfinite(costs[:, column])
                router.observe(
                    router.kernels[family],
                    prices.rows[untested],
                    "untested_after_short_circuit",
                )


def _quoted_order(router: "Classifier") -> _Prices | None:
    """Keep the caller's calibrated inventory for deferred guards."""
    context = router.context

    def build() -> tuple[_Prices | None]:
        inventory = np.flatnonzero(
            router.domains["plateau"] & quote_rows(router.geometry, context)
        )
        if router.geometry.routes:
            inventory = inventory[~np.isin(inventory, tuple(router.geometry.routes))]
        return (_preference(router.table, inventory, context),)

    return context.work_plan.fact(
        FactKey(
            ("plateau-order", context.complete_row_offset, len(router.table.timeline)),
            tuple,
        ),
        build,
    )[0]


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
    return 0.3 * SAMBE_BUILD_WORK if builder.kind == "sambe" else builder.work_limit


def _binding_costs(
    table: SegmentTable,
    rows: NDArray[np.int64],
    model_ids: NDArray[np.int64],
    context: KernelContext,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    # Match Schedule's model/port/input grouping without computing any state.
    bindings = np.arange(len(rows))
    build_ms = np.full(len(rows), 350.0)
    if context.initial_densities is None:
        grouped: dict[tuple[int, int, int | None], list[int]] = {}
        for index, (row, model) in enumerate(zip(rows, model_ids, strict=True)):
            shared = bindable_input(table, int(row), table.prefix_inputs)
            if shared is not None:
                grouped.setdefault((int(model), *shared), []).append(index)
        for (_, _, prefix), members in grouped.items():
            bindings[members] = members[0]
            density = binding_density(
                table, int(rows[members[0]]), prefix, context.source
            )
            if has_input_coherence(density):
                build_ms[members] = 3050.0
    return bindings, build_ms


def _preference(
    table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
) -> _Prices | None:
    """Rank calibrated plateaus by estimated warm CPU milliseconds per row."""
    duration = table.duration_ns[rows]
    rows = rows[(duration >= 8) & (duration <= 1000)]
    if not len(rows):
        return None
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
        return None
    return _prices(table, rows, context, sizes[calibrated])


def _prices(
    table: SegmentTable,
    rows: NDArray[np.int64],
    context: KernelContext,
    dimensions: NDArray[np.int64],
) -> _Prices:
    relative_size = dimensions / 21
    models = group_keys(DysonKernel(), table, rows, context)
    periods = group_keys(FloquetPeriodKernel(), table, rows, context)
    work = np.array(
        [_period_build_work(table, int(row), context) for row in periods.representative]
    )
    near = np.zeros(len(periods.keys), dtype=bool)
    strength = np.empty(len(periods.keys))
    transfer = np.empty(len(periods.keys), dtype=bool)
    for index, row in enumerate(periods.representative):
        model = table.model(context.source, row)
        drive = model.drives[table.tone_port[row, 0]]
        strength[index] = abs(table.tone_amplitude[row, 0]) * (
            np.max(np.abs(drive.in_phase_ghz)) + np.max(np.abs(drive.quadrature_ghz))
        )
        transfer[index] = bool(model.coherence_groups)
        if transfer[index]:
            energies = model.energies_ghz
            gaps = np.abs(energies[:, None] - energies)
            carrier = abs(table.tone_frequency_ghz[row, 0])
            near[index] = np.min(np.abs(gaps - carrier)) < EDGE_GHZ
    duration = table.duration_ns[rows]
    turns = duration * np.abs(table.tone_frequency_ghz[rows, 0])

    # The nested period build scales as Hilbert-space work. Scalar phase
    # translation and bath stepping still cost work on every playback.
    period = (
        0.0004
        * work[periods.inverse]
        / periods.counts[periods.inverse]
        * (dimensions / 32) ** 3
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

    bindings, build_ms = _binding_costs(table, rows, models.inverse, context)
    contractions = np.bincount(bindings)[bindings]
    # Common-bath sectors add a setup cost per port and more work when
    # transitions fall inside the initial rotating-frame window.
    size = dimensions / 24
    grouped = transfer[periods.inverse]
    resonant = near[periods.inverse]
    setup = (5 + 3 * resonant) / contractions
    grouped_rwa = setup + (1 + 1.6 * resonant) / counts[inverse] + 0.3
    rwa_ms = np.where(grouped, grouped_rwa * size**3, 1000 * rwa)

    # A zero work limit denotes direct integration of one carrier period.
    carrier_ghz = np.abs(table.tone_frequency_ghz[rows, 0])
    effort = work[periods.inverse]
    build = np.where(
        effort > 0,
        0.082 * effort,
        2 + 13 / carrier_ghz,
    )
    model_uses = models.counts[models.inverse]
    grouped_period = build / periods.counts[periods.inverse] + 1.7 / model_uses
    grouped_period += 0.25 + 0.006 * turns
    scalar_ms = 1000 * period + np.where(
        effort == 0, build * size**3 / periods.counts[periods.inverse], 0.0
    )
    period_ms = np.where(grouped, grouped_period * size**3, scalar_ms)
    direct_ms = (2 + 0.36 * duration + 0.023 * turns) * size**3
    alternatives = np.column_stack((rwa_ms, period_ms, direct_ms))
    return _Prices(rows, alternatives, models.inverse, bindings, size, build_ms)
