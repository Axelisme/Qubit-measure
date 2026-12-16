"""Amortized shaped preparation work, separate from numerical validity guards."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._carrier_plan import plan_ramp_families, ramp_families_for_rows
from ._prepare_keys import group_keys
from .kernel import Kernel, KernelContext, SegmentTable
from .kernels._rwa_gate import canonical_keys, gate_segments
from .kernels._rwa_numeric import retained_edges
from .kernels._shaped import row_drive_bounds
from .kernels._workload_facts import envelope_bounds, fixed_flux
from .kernels.period_table import PeriodTableKernel
from .kernels.single_tone_gate import SingleToneGateKernel
from .secular import ModelSource
from .workplan import FactKey, WorkPlan


def _usage(
    kernel: Kernel, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
) -> NDArray[np.int64]:
    _, inverse, counts = np.unique(
        kernel.prepare_keys(table, rows, context),
        return_inverse=True,
        return_counts=True,
    )
    return counts[inverse]


def preference(
    table: SegmentTable,
    rows: NDArray[np.int64],
    kernels: Mapping[str, Kernel],
    context: KernelContext,
    first_offers: NDArray[np.int64],
    sambe_rows: NDArray[np.int64],
) -> NDArray[np.str_]:
    """Return (len(rows), 3) ordered shaped candidates after the gate offer.

    first_offers can still promote a table; sambe_rows includes possible Sambe
    consumers in the same Schedule, even when they cannot promote a table.
    Outside calibrated period/Sambe pricing, keep Sambe first and order
    period_table and dop853 by their legacy amortized work estimate (period
    table first on ties). Missing required kernels still fail with the ordinary
    segment-specific error. Prices never replace a numerical guard.
    """
    period = kernels.get("period_table", PeriodTableKernel())
    frequency = np.abs(table.tone_frequency_ghz[rows, 0])
    duration = table.duration_ns[rows]
    # Budget-scaled controls reduce high-carrier work. Preserve the
    # low-carrier frequency term, where lab-frame stability limits integration.
    carrier_work = 1 + 0.3 * frequency - 0.07 * np.maximum(0, frequency - 1)
    direct = 0.8 * duration * carrier_work
    safe_frequency = np.where(frequency > 0, frequency, 1)
    cycles = duration * frequency
    tail = np.maximum(0, duration - np.floor(cycles + 1e-10) / safe_frequency)
    complex_envelopes = ~envelope_bounds(table, context.work_plan).real
    complex_rows = complex_envelopes[table.tone_envelope[rows, 0]]
    period_work = (
        (150 + 550 / safe_frequency) / _usage(period, table, rows, context)
        + np.where(complex_rows, 0.064, 0.008) * cycles
        + 4 * tail * (1 + 0.3 * frequency)
    )
    period_work[frequency == 0] = np.inf  # Direct DC has no table benefit.
    costs = {"period_table": period_work, "dop853": direct}
    names = np.array(tuple(costs))
    fallback = names[
        np.argsort(np.column_stack(tuple(costs.values())), axis=1, kind="stable")
    ]
    order = np.column_stack((np.full(len(rows), "shaped_sambe"), fallback))
    if context.families is None and {"period_table", "shaped_sambe"} <= kernels.keys():
        candidates = rows[
            (fallback[:, 0] == "period_table") & np.isin(rows, first_offers)
        ]
        cheaper = _cheaper_period_rows(table, candidates, sambe_rows, period, context)
        order[np.isin(rows, cheaper), :2] = ("period_table", "shaped_sambe")
    return order


def _cheaper_period_rows(
    table: SegmentTable,
    candidates: NDArray[np.int64],
    sambe_rows: NDArray[np.int64],
    period: Kernel,
    context: KernelContext,
) -> NDArray[np.int64]:
    """Quote one full band build against the Sambe work it can displace."""
    frequency = np.abs(table.tone_frequency_ghz[candidates, 0])
    duration = table.duration_ns[candidates]
    envelope = table.tone_envelope[candidates, 0]
    bounds = envelope_bounds(table, context.work_plan)
    rows = candidates[
        table.complete_pulses[candidates]
        & (frequency >= 6)
        & (frequency <= 8)
        & (duration >= 12)
        & (duration <= 20)
        & bounds.real[envelope]
        & (bounds.slopes[envelope] <= 0.05 * bounds.peaks[envelope] * frequency)
    ]
    if not len(rows):
        return rows
    ramps = ramp_families_for_rows(table, rows, context)
    models = [table.model(context.source, row) for row in rows]
    supported = np.array(
        [
            ramp.subdivisions == 1
            and ramp.bound > 0
            and 16 <= len(model.energies_ghz) <= 24
            and not model.coherence_groups
            for ramp, model in zip(ramps, models, strict=True)
        ]
    )
    frequency = np.abs(table.tone_frequency_ghz[rows, 0])
    drives = row_drive_bounds(table, rows, context.source, context.work_plan)
    peak_drive = np.array(
        [ramp.bound * drive.strength for ramp, drive in zip(ramps, drives, strict=True)]
    )
    supported &= peak_drive <= 0.01 * frequency
    rows, frequency = rows[supported], frequency[supported]
    if not len(rows):
        return rows

    # WorkPlan ramp records identify the underlying spectral build. Assuming
    # maximal reuse within this Schedule gives a lower bound on avoided work:
    # if any possible user stays on Sambe, credit no build saving for its key.
    spectral = np.array([id(ramp) for ramp in ramps])[supported]
    uses = Counter(
        id(ramp) for ramp in ramp_families_for_rows(table, sambe_rows, context)
    )
    bands = group_keys(period, table, rows, context)
    cycles = table.duration_ns[rows] * frequency
    whole = np.floor(cycles + 1e-10)
    tail_ns = np.maximum(0, cycles - whole) / frequency
    # Relative CPU prices for short, smooth real pulses near 20 levels. Use
    # a higher band-build and lower spectral-build charge near crossover.
    extra_playback = 0.000010 * whole + 0.001 * tail_ns
    promote = np.zeros(len(bands.keys), dtype=bool)
    ordered = np.argsort(bands.inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(bands.counts)]
    for band in range(len(bands.keys)):
        indices = ordered[offsets[band] : offsets[band + 1]]
        displaced = sum(
            count == uses[key] for key, count in Counter(spectral[indices]).items()
        )
        build = 0.65 * (7.24 / frequency[indices[0]])
        promote[band] = build + np.sum(extra_playback[indices]) < 0.012 * displaced
    return rows[promote[bands.inverse]]


@dataclass(frozen=True)
class SingleGateChoice:
    """Lowest estimated cold plan for one physical Sambe spectral family.

    keys: canonical keys selected for covariant gates; other rows retain Sambe.
    uses: source-cumulative row count for this family's current keys.
    gate_seconds: total mixed-plan build, playback and guard/key CPU estimate.
    sambe_seconds: all-Sambe cold CPU estimate for the same complete inventory.
    preferred: at least one canonical key uses a gate in the cheaper plan.
    """

    keys: tuple[bytes, ...]
    uses: int
    gate_seconds: float
    sambe_seconds: float
    preferred: bool


@dataclass(frozen=True)
class GateCost:
    """Immutable geometry/guard pricing for one key, independent of usage."""

    key: bytes
    scale: float
    build: float
    play: float
    sambe: float

    def price(self, count: int) -> tuple[float, float]:
        return self.scale * (
            self.build + count * self.play
        ), self.scale * count * self.sambe


@dataclass(frozen=True)
class GateFamilyCost:
    """Complete spectral family's key costs and shared Sambe construction."""

    shared: float
    costs: tuple[GateCost, ...]

    def choose(self, usage: Mapping[bytes, int]) -> SingleGateChoice:
        costs = [(cost.key, *cost.price(usage[cost.key])) for cost in self.costs]
        all_sambe = self.shared + sum(sambe for _, _, sambe in costs)
        selected = {key for key, gate, sambe in costs if gate < sambe}
        mixed = sum(min(gate, sambe) for _, gate, sambe in costs)
        if any(gate >= sambe for _, gate, sambe in costs):
            mixed += self.shared
        all_gate = sum(gate for _, gate, _ in costs)
        if all_gate < mixed:
            mixed = all_gate
            selected = {key for key, _, _ in costs}
        if mixed >= all_sambe:
            mixed = all_sambe
            selected = set()
        return SingleGateChoice(
            tuple(sorted(selected)),
            sum(usage[cost.key] for cost in self.costs),
            float(mixed),
            float(all_sambe),
            bool(selected),
        )


def _cold_key_cost(
    table: SegmentTable, row: int, key: bytes, context: KernelContext, subdivisions: int
) -> GateCost:
    """Estimate cold gate build/play and Sambe variable playback for one key."""
    model = table.model(context.source, row)
    scale = (len(model.energies_ghz) / 16) ** 3
    duration = float(table.duration_ns[row])
    frequency = abs(float(table.tone_frequency_ghz[row, 0]))
    env_index = table.tone_envelope[row, 0]
    env = table.envelopes[env_index]
    peak = envelope_bounds(table, context.work_plan).peaks[env_index]
    motion = 0.0
    if len(env.samples) > 1 and peak > 0:
        motion = float(
            np.max(np.abs(np.diff(env.samples) / np.diff(env.sample_ns))) / peak
        )
    retained = retained_edges(
        model, int(table.tone_port[row, 0]), float(table.tone_frequency_ghz[row, 0])
    )
    strength = (
        abs(table.tone_amplitude[row, 0]) * peak * 2 * np.linalg.norm(retained, 2)
    )
    kernel = SingleToneGateKernel()
    with context.work_plan.routing.measure(kernel.name, "prepare"):
        admitted = kernel.guard(table, np.array([row], dtype=np.int64), context)[0]
    build, play = np.inf, 0.0
    if admitted:
        segments = gate_segments(table, row, context)
        build = 0.10 * duration / 256 * (
            1 + 4 * motion + 0.1 * 2 * np.pi * duration * strength
        ) + 0.001 * (segments - 4)
        play = 0.0000075 * segments + 0.00008
    steps = duration * frequency * subdivisions
    whole_steps = np.floor(steps + 1e-10)
    tail = (
        duration - whole_steps / (frequency * subdivisions) if frequency else duration
    )
    # Smooth real Sambe uses four amplitude coefficients, seven Fourier modes
    # and two Newton polar iterations. Phase contraction is paid per row and
    # subdivision; Clenshaw, polar and D-U-D are paid per subperiod.
    phase = 0.0000002 * 4 * 7 * subdivisions
    subperiod = 0.0000005 * 4 + 0.000004 * 2 + 0.00001
    fractional = 0.0009 * tail if frequency >= 1 else (0.00010 if tail > 1e-10 else 0)
    sambe = phase + whole_steps * subperiod + fractional + 0.00002
    return GateCost(key, scale, float(build), float(play), float(sambe))


def populate_single_gate_plan(
    table: SegmentTable, source: ModelSource, plan: WorkPlan, budget: float = 1e-3
) -> tuple[SingleGateChoice, ...]:
    """Choose cold plans using source-cumulative complete-acquire key usage.

    Each canonical gate key pays its own numerically admitted build plus n-step
    playback. The alternative pays actual Sambe subdivisions, four-coefficient/
    seven-mode phase contraction, two polar iterations, D-U-D and fractional
    tails. Peak gain and subdivision count partition shared Sambe construction,
    not an entire carrier/shape domain. Within each family, compare all Sambe,
    individually profitable gates plus residual Sambe, and all gates (which can
    avoid the shared spectral build). Unsupported keys never pay a gate build.

    The 16-level, 256 ns calibration uses a gate build coefficient per key,
    adjusted for motion, drive strength and extra restarts. Gate playback
    includes guard/key overhead. Sambe charges per subperiod, phase coefficient,
    spectral build and fractional tail. Both alternatives scale cubically with
    dimension. The coefficients estimate relative CPU work, not numerical
    accuracy or resident-cache prices.
    Source usage includes each distinct acquire content's complete row inventory
    once. Identical content repeats have zero numerical playback and contribute
    no extra amortization. Counts survive eviction; no future acquire or cache
    warmth is consulted. Prefix/worker subsets borrow the fixed decision.
    """

    def build() -> tuple[SingleGateChoice, ...]:
        inventory, families = single_gate_costs(table, source, plan, budget)
        if not inventory:
            return ()
        history = source.history
        usage = (
            history.record_gate_usage(dict(inventory), content=plan.content_key)
            if plan.history_mode == "record"
            else history.projected_gate_usage(dict(inventory), content=plan.content_key)
        )
        return tuple(family.choose(usage) for family in families)

    return plan.fact(FactKey(("single-tone-gate-mixed-cold-v3", budget), tuple), build)


def single_gate_costs(
    table: SegmentTable, source: ModelSource, plan: WorkPlan, budget: float
) -> tuple[tuple[tuple[bytes, int], ...], tuple[GateFamilyCost, ...]]:
    """Publish immutable pricing and inventory once, without counting usage."""

    def build() -> tuple[tuple[tuple[bytes, int], ...], tuple[GateFamilyCost, ...]]:
        context = KernelContext(source, budget, plan)
        families = plan.ramp_families or plan_ramp_families(table, source, plan)
        if not families:
            return (), ()
        canonical = canonical_keys(table, context)
        inventory: dict[bytes, int] = {}
        costs = []
        for family in families:
            group: dict[tuple[bytes, bool], int] = {}
            for row in family.rows:
                key = canonical[row]
                inventory[key] = inventory.get(key, 0) + 1
                if row not in plan.unchecked_rows:
                    group.setdefault((key, fixed_flux(table, row)), row)
            scale = (len(source.model(family.level).energies_ghz) / 16) ** 3
            costs.append(
                GateFamilyCost(
                    scale * 0.008,
                    tuple(
                        _cold_key_cost(table, row, key, context, family.subdivisions)
                        for (key, _fixed), row in group.items()
                    ),
                )
            )
        return tuple(inventory.items()), tuple(costs)

    return plan.fact(FactKey(("single-tone-gate-costs", budget), tuple), build)


def single_gate_preferred(
    table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
) -> NDArray[np.bool_]:
    """Borrow complete-acquire mixed cold choices before row-local guards."""
    preferred = {
        key
        for choice in populate_single_gate_plan(
            table, context.source, context.work_plan, context.budget
        )
        for key in choice.keys
    }
    if not preferred:
        return np.zeros(len(rows), dtype=bool)
    canonical = canonical_keys(table, context)
    return np.array([canonical[row] in preferred for row in rows], dtype=bool)
