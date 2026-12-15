"""Floquet-period split admission and bath playback adapters."""

from bisect import bisect_left
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..kernel import KernelContext
from ..secular import SecularModel
from ..workplan import FactKey
from ._period_channel import advance
from ._secular import (
    LabBathGenerator,
    LabBathStep,
    SecularSplitRates,
    cached_secular_bath,
    coherence_decay,
    split_lab_bath_step,
)
from ._workload_facts import quadrature_norms

MAX_SPLIT_ESTIMATE = 1.0
MAX_SUBDIVISIONS = 64


class ScalarHalfStep(NamedTuple):
    population: NDArray[np.complex128]
    coherence: NDArray[np.float64]


@dataclass(frozen=True)
class PeriodSplitBound:
    legacy_rate: float
    transfer_rates: SecularSplitRates
    drive: float
    carrier: float

    def subdivisions(self, duration: float, budget: float) -> int:
        if duration == 0:
            return 1
        count = legacy_subdivisions(duration * self.legacy_rate)
        rates = self.transfer_rates
        if not rates.transfer or count > MAX_SUBDIVISIONS:
            return count
        period = 1 / self.carrier
        derivative = 2 * np.pi * self.carrier * self.drive

        def negative_defect(m: int) -> float:
            step = min(duration, period / m)
            return (
                -duration
                * step**2
                * rates.transfer_defect(self.drive, derivative, step_ns=step)
            )

        # The total estimate decreases with m even when the finite-step cap
        # is active (its contribution then decreases as 1/m rather than 1/m²).
        if negative_defect(count) >= -budget:
            return count
        return (
            count
            + 1
            + bisect_left(
                range(count + 1, MAX_SUBDIVISIONS + 1), -budget, key=negative_defect
            )
        )


def legacy_subdivisions(estimate: float) -> int:
    return max(1, int(np.ceil(np.sqrt(estimate / MAX_SPLIT_ESTIMATE))))


def split_bound(
    model: SecularModel,
    port: int,
    frequency: float,
    gain: float,
    *,
    context: KernelContext,
) -> PeriodSplitBound:
    key = FactKey(
        ("period-split-bound", model.identity, model.level, port, frequency, gain),
        PeriodSplitBound,
    )

    def build() -> PeriodSplitBound:
        bath = cached_secular_bath(context.source, model.level)
        gamma = max(
            float(np.linalg.norm(bath.population_generator, 2)),
            float(np.max(coherence_decay(model))),
        )
        norms = quadrature_norms(model, port, context.work_plan)
        strength = 2 * np.pi * abs(gain) * (norms.in_phase + norms.quadrature)
        return PeriodSplitBound(
            float(gamma * (strength / frequency) ** 2),
            bath.split_rates(model),
            2 * strength,
            abs(frequency),
        )

    return context.work_plan.fact(key, build)


def scalar_half(bath: LabBathGenerator, ns: float) -> ScalarHalfStep:
    population, coherence = bath.scalar_maps(ns)
    return ScalarHalfStep(population.astype(complex), coherence)


def half_step(bath: LabBathGenerator, ns: float) -> ScalarHalfStep | LabBathStep:
    return bath.step(ns) if bath.has_transfer else scalar_half(bath, ns)


@njit(nogil=True, cache=True)
def advance_grouped(rho, unitaries, half, count):
    for _ in range(count):
        for unitary in unitaries:
            rho = split_lab_bath_step(rho, unitary, half)
    return rho


def advance_step(
    rho: NDArray[np.complex128],
    unitary: NDArray[np.complex128],
    half: ScalarHalfStep | LabBathStep,
    count: int,
) -> NDArray[np.complex128]:
    if isinstance(half, ScalarHalfStep):
        return advance(rho, unitary, half.population, half.coherence, count)
    return advance_grouped(rho, unitary[None, :, :], half, count)
