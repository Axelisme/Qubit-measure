"""Calibrated constant two-tone costs and the conditional Floquet state offer."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._dispatch_guard import domains
from ._planning import Geometry
from ._prepare_keys import group_keys
from .kernel import Kernel, KernelContext, RowPlan, SegmentTable
from .kernels._floquet_plan import FloquetPlan
from .kernels._floquet_policy import (
    MAX_PHASE_SAMPLES,
    phase_sample_count,
    probe_bin_index,
)
from .kernels.dop853 import DOP853Kernel
from .kernels.floquet import FloquetKernel
from .workplan import FactKey

if TYPE_CHECKING:
    from ._dispatch_plan import Selection


# (Prepare key, frame users, distinct checked probe bins), in key order.
type FloquetColdUsage = tuple[tuple[bytes, int, int], ...]


@dataclass(frozen=True)
class TwoTonePrices:
    """Acquire-wide CPU-second quotes indexed by row, before either guard.

    direct and floquet are the original complete-family costs. floquet_cold_offer
    uses only potential consumers and adds a preparation margin for the default
    initial comparison only.
    state_setup is one frame's kick and action preparation; state_row is the
    added cost of one state-bound evaluation. Unquoted rows are zero and must
    not be used.
    """

    direct: NDArray[np.float64]
    floquet: NDArray[np.float64]
    floquet_cold_offer: NDArray[np.float64]
    state_setup: NDArray[np.float64]
    state_row: NDArray[np.float64]


def price_state_bound(
    prices: TwoTonePrices,
    table: SegmentTable,
    context: KernelContext,
    rows: NDArray[np.int64],
    *,
    kick_committed: bool,
) -> NDArray[np.int64]:
    """Return the same-frame rows worth checking after both guards refuse.

    Rows are the actual state-bound consumers still offered both Floquet and
    direct. Split a cold kick only among rows that can afford their share.
    A guaranteed consumer has already committed the setup. Keep row order and
    record a revised estimate only for the selected state checks.
    """
    if not len(rows):
        return rows
    floquet = prices.floquet[rows] + prices.state_row[rows]
    headroom = prices.direct[rows] - floquet
    setup = 0.0 if kick_committed else float(prices.state_setup[rows[0]])
    counts = np.arange(1, len(rows) + 1)
    feasible = counts[np.sort(headroom)[::-1] > setup / counts]
    if not len(feasible):
        return rows[:0]
    share = setup / feasible[-1]
    eligible = headroom > share
    selected = rows[eligible]
    context.work_plan.routing.expect(
        "floquet", table, selected, floquet[eligible] + share
    )
    return selected


def with_state_pricing(
    context: KernelContext, table: SegmentTable, prices: TwoTonePrices | None
) -> KernelContext:
    """Offer the conditional price comparison when both families remain."""
    if prices is None:
        return context
    return replace(
        context, price_floquet_state=partial(price_state_bound, prices, table, context)
    )


def floquet_plan(
    table: SegmentTable, guarded: Iterable[RowPlan], selection: Selection | None
) -> FloquetPlan | None:
    """Merge worker guard plans with the caller's decisions for that timeline.

    Reselection covers only the refused row, without including its neighbors.
    """
    plans = list(guarded)
    if selection is not None and selection.remaining is None:
        previous = selection.plans.get("floquet")
        if previous is not None:
            if not isinstance(previous, FloquetPlan):
                raise TypeError("Floquet requires its own row plan")
            timeline = table.timeline[selection.rows[0]]
            first, stop = np.searchsorted(table.timeline, [timeline, timeline + 1])
            plans.append(
                FloquetPlan(
                    {
                        row: previous.admissions[row]
                        for row in range(int(first), int(stop))
                        if row in previous.admissions
                    }
                )
            )
    return FloquetPlan.merge(plans) if plans else None


def use_cold_floquet_offer(
    kernels: Mapping[str, Kernel], context: KernelContext
) -> bool:
    """Use cold comparison only in unrestricted dispatch with production direct."""
    return context.families is None and isinstance(kernels.get("dop853"), DOP853Kernel)


def populate_prefix_floquet_usage(
    geometry: Geometry,
    prefix_rows: NDArray[np.bool_],
    suffix_rows: NDArray[np.bool_],
    kernels: Mapping[str, Kernel],
    context: KernelContext,
) -> None:
    """Publish possible Floquet users across all actual prefix and suffix executions.

    The masks use complete row IDs and do not count adopters as executions.
    With no Floquet user in a prefix, the main dispatch prices its own scope.
    Do not run guards to predict the automatic routes in other dispatch scopes.
    """
    if not use_cold_floquet_offer(kernels, context) or not np.any(
        prefix_rows & (geometry.table.tones == 2)
    ):
        return
    rows = np.flatnonzero((prefix_rows | suffix_rows) & domains(geometry)["two"])
    rows = rows[
        np.fromiter(
            (
                (use := geometry.routes.get(int(row))) is None
                or use.family == "floquet"
                for row in rows
            ),
            dtype=bool,
            count=len(rows),
        )
    ]
    if np.any(prefix_rows[rows]):
        floquet_cold_usage(geometry.table, rows, context)


def _probe_bins(
    table: SegmentTable, rows: NDArray[np.int64], probe: NDArray[np.int64]
) -> NDArray[np.void]:
    bins = np.empty(len(rows), dtype=[("port", "i8"), ("bin", "f8")])
    bins["port"] = table.tone_port[rows, probe]
    bins["bin"] = probe_bin_index(table.tone_frequency_ghz[rows, probe])
    return bins


def floquet_cold_usage(
    table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
) -> FloquetColdUsage:
    """Count actual potential frame users and only their checked probe bins.

    The first caller supplies one row per independent execution that can offer
    Floquet, including pins. Publish before slicing any prefix; later scopes
    borrow the same WorkPlan fact. Unchecked pins need a frame, not a certificate.
    """
    plan = context.work_plan
    complete = plan.complete_table

    def build() -> FloquetColdUsage:
        if not len(rows):
            return ()
        groups = group_keys(FloquetKernel(), table, rows, context)
        usage = []
        unchecked = tuple(plan.unchecked_rows)
        for index, members in groups.selections():
            checked = members[
                ~np.isin(members + context.complete_row_offset, unchecked)
            ]
            probe = 1 - np.argmax(np.abs(table.tone_amplitude[checked, :2]), axis=1)
            bins = len(np.unique(_probe_bins(table, checked, probe)))
            usage.append((groups.keys[index].tobytes(), len(members), bins))
        return tuple(sorted(usage))

    key = ("floquet-cold-usage", id(complete if complete is not None else table))
    return plan.fact(FactKey(key, tuple), build)


def _offer_usage(
    inventory: FloquetColdUsage, key: bytes, users: int, bins: int
) -> tuple[int, int]:
    index = bisect_left(inventory, key, key=lambda entry: entry[0])
    if index < len(inventory) and inventory[index][0] == key:
        _, users, bins = inventory[index]
    return users, bins


def quote_two_tone(
    table: SegmentTable,
    rows: NDArray[np.int64],
    context: KernelContext,
    *,
    cold_usage: FloquetColdUsage = (),
) -> TwoTonePrices:
    """Return initial quotes and conditional surcharges for the complete table.

    This calibrated cost model uses duration, dimension, spectral width, carrier
    and gain-weighted drive norms to estimate DOP853 steps. Floquet charges a
    modal apply, phase-sample frame work and complete 2 MHz probe-bin certificates,
    amortized over *all* rows sharing its canonical frame key. Certificate work
    ramps with drive action. When supplied, cold_usage prices the default offer
    from the complete execution inventory rather than the reported quote's rows.
    This offer includes a margin on the amortized preparation only. A separate
    state-bound quote records model setup and per-row evaluation without affecting
    the initial comparison. Local
    ODE work scales with budget**(-1/8). No guard, trial integration, cache
    inspection or timing occurs here.

    The 2026-11-15 calibration uses the committed FTF_MODEL in
    tools/family_pareto_settings.py with 16 retained levels: ten interleaved
    three-pair controls, 32--2000 ns, 1--11-point duration and detuning
    inventories, Stark gains .2--.5 with a 1e-4 probe, and balanced distinct-port
    gains .1--.2.
    Frame/bin charges fit log CPU on the eight admitted controls; modal apply
    uses 8 ms/row (observed 2--11 ms). DOP853's coefficient fits all ten controls;
    the dimension exponent retains the earlier 8--20-level fluxonium fit.
    These are cost estimates, not universal timing or admission predictions.
    Cold distinct-port balanced drives were also calibrated
    on the 16-level half-flux mux model: 128--512 ns, gains .1--.2, carriers
    .295/.597 GHz, eleven probe points spanning 2 MHz. At 512 ns and gain .2,
    measured frame/certificate work was 4.32/8.60 CPU-s versus 1.4/2.1 estimated.
    Their multipliers ramp to 3.1/4.1 with both drive actions and balance; this
    charges construction, not a prediction that a strong probe must be rejected.
    Every candidate still needs its own guard;
    rejection tries the other family. Input rows include the original quote's
    table-local candidate set, never a worker subset.
    """
    source, budget = context.source, context.budget
    width = len(table.timeline)
    quotes = TwoTonePrices(
        np.zeros(width),
        np.zeros(width),
        np.zeros(width),
        np.zeros(width),
        np.zeros(width),
    )
    if not len(rows):
        return quotes
    keys = FloquetKernel().prepare_keys(table, rows, context)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    for group, key in enumerate(unique_keys):
        positions = np.flatnonzero(inverse == group)
        selected = rows[positions]
        row = selected[0]
        model = table.model(source, row)
        scale = len(model.energies_ghz) / 16
        width = float(np.ptp(model.energies_ghz))
        norms = np.array(
            [
                np.linalg.norm(d.in_phase_ghz, 2) + np.linalg.norm(d.quadrature_ghz, 2)
                for d in model.drives
            ]
        )
        gains = np.abs(table.tone_amplitude[selected, :2])
        ports = table.tone_port[selected, :2]
        drive_strength = gains * norms[ports]
        strength = np.sum(drive_strength, axis=1)
        stark = np.argmax(gains, axis=1)
        frequency = table.tone_frequency_ghz[selected, :2]
        stark_frequency = np.abs(frequency[np.arange(len(selected)), stark])
        duration = table.duration_ns[selected]
        tolerance_work = (1e-3 / budget) ** 0.125
        # 2026-11-15: the ten tool-owned controls above need 1.633 times the
        # earlier single-fluxonium CPU estimate (geometric mean). Keep its
        # 0.324 dimension power: bandwidth already grows with dimension.
        direct = (
            5.67e-5
            * duration
            * (width + np.max(np.abs(frequency), axis=1) + 2 * strength)
            * (1 + 4 * np.sqrt(strength) + 4 * strength)
            * scale**0.324
            * tolerance_work
        )
        bin_count = len(np.unique(_probe_bins(table, selected, 1 - stark)))
        # Smooth expected certificate charge, without predicting guard acceptance.
        certificate_fraction = np.minimum(1, duration * strength / 0.15)
        safe_frequency = np.maximum(stark_frequency, 1e-12)
        samples = np.minimum(
            MAX_PHASE_SAMPLES,
            phase_sample_count(width + 2 * strength, safe_frequency),
        )
        # A weak probe does not pay the dual-strong cold surcharge. Balance is
        # gain-weighted operator strength, not raw DAC gain or port independence.
        weakest = np.min(drive_strength, axis=1)
        strongest = np.max(drive_strength, axis=1)
        balance = np.divide(
            weakest, strongest, out=np.zeros_like(weakest), where=strongest > 0
        )
        dual_work = (
            (ports[:, 0] != ports[:, 1])
            * np.minimum(1, 4 * balance)
            * np.minimum(1, duration * weakest / 0.15)
        )
        # Log-CPU fit: 4.181 s per 512 frame samples, 0.274 s per probe bin.
        # The fit moves shared work out of the old 1.05 s/bin certificate charge.
        frame = 4.18 * samples / 512 * scale**5 * (1 + 2.1 * dual_work)
        certificates = (
            0.274 * bin_count * scale**6 * certificate_fraction * (1 + 3.1 * dual_work)
        )
        cold_share = (frame + certificates) / len(selected)
        modal = 0.008 * scale**6
        floquet = modal + cold_share
        # ADR-0078: use the same-key execution inventory only for the first offer.
        # Keep the margin out of reported costs and the conditional kick quote.
        users, checked_bins = _offer_usage(
            cold_usage, key.tobytes(), len(selected), bin_count
        )
        if (users, checked_bins) != (len(selected), bin_count):
            cold_share = (frame + certificates * (checked_bins / bin_count)) / users
        quotes.floquet_cold_offer[selected] = modal + cold_share + 0.1 * cold_share
        # Dense Liouville products and SVDs dominate the kick setup. The
        # modal path also applies Hilbert-size matrix SVDs.
        quotes.state_setup[selected] = 5.2 * scale**6 + 0.8 * scale**4
        quotes.state_row[selected] = 0.009 * scale**6
        quotes.direct[selected] = direct
        quotes.floquet[selected] = floquet
        context.work_plan.routing.expect("dop853", table, selected, direct)
        context.work_plan.routing.expect("floquet", table, selected, floquet)
    for array in (
        quotes.direct,
        quotes.floquet,
        quotes.floquet_cold_offer,
        quotes.state_setup,
        quotes.state_row,
    ):
        array.setflags(write=False)
    return quotes
