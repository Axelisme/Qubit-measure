"""Per-row Floquet certificates, including unfinished state checks."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..kernel import RowPlan
from . import _floquet_k0
from . import _floquet_sidebands as sb
from . import _floquet_state_bound as state_bound
from . import _floquet_state_model as state_model


@dataclass(frozen=True)
class StateCheck:
    """Model-only Floquet data needed to certify one row's actual input."""

    model: state_model.StateModel
    convergence: float

    def accepts(
        self,
        parameters: NDArray[np.float64],
        path: state_bound.InitialPath,
        strength: float,
        budget: float,
    ) -> bool:
        """Check this row's state bound and independent Dyson allowance.

        The seven float64 columns are duration (ns), Stark start and end
        phases (rad), signed probe frequency (GHz), probe gain (dimensionless),
        probe start phase (rad), and integer frame probe port. path holds the
        input and zero-order path for this row. strength is the unit-gain
        probe norm bound in GHz per gain; budget is the absolute error allowance.
        Numerical errors propagate.
        """
        duration, _, _, _, gain, _, _ = parameters
        action = 4 * np.pi * abs(gain) * strength * duration
        return (
            path.scale * _floquet_k0.dyson_remainder(action) <= budget / 3
            and state_bound.omission_bound(
                self.model, parameters, path, strength, self.convergence
            )
            <= 2 * budget / 3
        )


@dataclass(frozen=True)
class FloquetAdmission:
    """One accepted row's numerical route and optional retained-sideband plan.

    variant: modal second-order Dyson, periodic k=0, or retained sidebands.
    plan: the guard's phase/gain-specific sparse equation for sidebands only.
    state_check: unfinished modal admission to evaluate on the actual input.
    """

    variant: Literal["modal", "periodic", "sidebands"]
    plan: sb.Plan | None = None
    state_check: StateCheck | None = None


@dataclass(frozen=True)
class FloquetPlan:
    """Immutable global-row admission map from one guard call.

    admissions contains executable rows. Accuracy-refused and unchecked rows
    carry a periodic k=0 equation. Pending rows carry model-only data for their
    live modal check. The plan belongs to the same table/source/budget and
    expires with this evolve. A state-bound decision applies only to
    the density used to admit its row.
    """

    admissions: Mapping[int, FloquetAdmission]

    def __post_init__(self) -> None:
        object.__setattr__(self, "admissions", MappingProxyType(dict(self.admissions)))

    @property
    def nbytes(self) -> int:
        """Array bytes in row plans, separate from model-only frame storage."""
        return sum(
            array.nbytes
            for admission in self.admissions.values()
            if admission.plan is not None
            for array in (
                admission.plan.rows,
                admission.plan.columns,
                admission.plan.values,
                admission.plan.exponents,
            )
        )

    def for_rows(self, rows: NDArray[np.int64]) -> list[FloquetAdmission]:
        """Return decisions for these global rows or raise on missing admission."""
        decisions = []
        for row in map(int, rows):
            decision = self.admissions.get(row)
            if decision is None:
                raise RuntimeError(f"Floquet guard failed at segments {[row]}")
            decisions.append(decision)
        return decisions

    @classmethod
    def merge(cls, plans: Iterable[RowPlan]) -> "FloquetPlan":
        """Combine disjoint guard-call decisions into one family plan.

        Empty input gives an empty plan. Raises TypeError for another family's
        plan and ValueError for overlapping global rows. No numerical work is
        repeated and the sparse equations retain their immutable arrays.
        """
        admissions: dict[int, FloquetAdmission] = {}
        for plan in plans:
            if not isinstance(plan, cls):
                raise TypeError("Floquet requires its own row plan")
            if admissions.keys() & plan.admissions.keys():
                raise ValueError("Floquet guard plans must cover disjoint rows")
            admissions.update(plan.admissions)
        return cls(admissions)
