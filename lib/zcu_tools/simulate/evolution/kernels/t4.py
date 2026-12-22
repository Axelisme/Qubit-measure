"""Exact static secular propagation: population semigroup and coherences."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..._expm import stable_expm
from ...compilation import warmup_njit
from ..kernel import ApplyContext, GuardResult, KernelContext, Prepared, SegmentTable
from ..secular import FluxLevel
from ._secular import (
    CoupledCoherences,
    SecularBathMap,
    cached_secular_bath,
    coherence_decay,
)


@dataclass(frozen=True)
class _Static:
    population: NDArray[np.float64]
    coherence: NDArray[np.complex128]
    coupled: tuple[CoupledCoherences | None, ...]

    @property
    def nbytes(self) -> int:
        return (
            self.population.nbytes
            + self.coherence.nbytes
            + sum(step.nbytes for step in self.coupled if step is not None)
        )


@warmup_njit(
    "(Array(float64, 3, 'C', readonly=True), Array(complex128, 3, 'C', readonly=True), "
    "int64[::1], complex128[:, :, ::1])",
    nogil=True,
)
def _apply(population, coherence, indices, states):
    for row in range(len(states)):
        key = indices[row]
        size = states.shape[1]
        diagonal = np.empty(size, dtype=np.complex128)
        for i in range(size):
            diagonal[i] = states[row, i, i]
        for i in range(size):
            for j in range(size):
                if i != j:
                    states[row, i, j] *= coherence[key, i, j]
            value = 0j
            for j in range(size):
                value += population[key, i, j] * diagonal[j]
            states[row, i, i] = value


class T4:
    """Zero-tone static Lindblad channel; keys encode level and duration in ns.

    Population propagation is exp(Q*t). Uncoupled coherences get their exact
    energy phase and decay. Connected coherences evolve together with the same
    phase and decay in each exact block unless the input-dependent transfer
    bound fits inside the omission allowance. No density is read in prepare.
    """

    name = "t4"
    guard_builds = False

    def guard(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.bool_]:
        """Accept precisely rows without playing tones."""
        source, budget = context.source, context.budget
        del source, budget
        return table.tones[rows] == 0

    def assess_guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> GuardResult:
        return GuardResult(
            self.guard(table, rows, context),
            precondition="requires an idle segment at fixed flux",
        )

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Encode flux level and duration, excluding absolute start time."""
        del context
        keys = np.empty(
            len(rows),
            dtype=[
                ("level", "<i8", table.level.shape[1]),
                ("shift", "S64"),
                ("duration", "<f8"),
            ],
        )
        keys["level"] = table.level[rows]
        keys["shift"] = table.shift_content[rows]
        keys["duration"] = table.duration_ns[rows]
        return keys

    def cost(self, table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
        """Static channel application has constant cost per row."""
        del table
        return np.ones(len(rows))

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Build immutable population and coherence maps per key."""
        source, budget = context.source, context.budget
        del table, rows, budget
        baths: dict[
            tuple[FluxLevel, bytes],
            tuple[SecularBathMap, NDArray[np.float64], NDArray[np.float64]],
        ] = {}
        populations, coherences, coupled = [], [], []
        for key in keys:
            level = tuple(int(v) for v in key["level"])
            shift = bytes(key["shift"])
            if (level, shift) not in baths:
                model = source.shifted_model(level, shift)
                energy = model.energies_ghz
                phase_rate = -2 * np.pi * (energy[:, None] - energy[None, :])
                bath = cached_secular_bath(source, level)
                decay = coherence_decay(model) if shift else bath.coherence_decay
                baths[level, shift] = bath, phase_rate, decay
            bath, phase_rate, decay = baths[level, shift]
            duration = float(key["duration"])
            populations.append(stable_expm(duration * bath.population_generator))
            factors, blocks = bath.coherence_step(duration, phase_rate, decay)
            coherences.append(factors)
            coupled.append(blocks)
        population = np.asarray(populations, dtype=np.float64)
        coherence = np.asarray(coherences, dtype=np.complex128)
        population.setflags(write=False)
        coherence.setflags(write=False)
        return _Static(population, coherence, tuple(coupled) if any(coupled) else ())

    def guard_prepared(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> None:
        """Decline guard preparation handoff; the engine calls guard normally."""
        source, budget = context.source, context.budget
        del table, rows, source, budget

    def bind_input(
        self,
        prepared: Prepared,
        key_index: int,
        table: SegmentTable,
        rows: NDArray[np.int64],
        source_initial: NDArray[np.complex128],
        context: KernelContext,
    ) -> None:
        """Decline input binding; apply uses the model-only prepared payload."""
        budget = context.budget
        del prepared, key_index, table, rows, source_initial, budget

    def apply(
        self,
        prepared: Prepared,
        key_index: NDArray[np.int64],
        table: SegmentTable,
        rows: NDArray[np.int64],
        states: NDArray[np.complex128],
        context: ApplyContext,
    ) -> NDArray[np.bool_]:
        """Advance states in place without changing the shared payload.

        Return an all-False bool mask aligned with rows; no post-apply check.
        """
        context.require_no_plan()
        del table
        if not isinstance(prepared, _Static):
            raise ValueError("T4 requires its own prepared payload")
        _apply(prepared.population, prepared.coherence, key_index, states)
        if prepared.coupled:
            for key, rho in zip(key_index, states, strict=True):
                step = prepared.coupled[key]
                if step is not None:
                    step.apply(rho, context.budget)
        return np.zeros(len(rows), dtype=np.bool_)
