"""Compile-time pulse timestamp transfers and pointwise sweep proofs.

These summaries validate Repeat backedges only. They never update native
channel timestamps, timeline ends, reference time or generated instructions.
"""

from collections.abc import Iterable, Set
from dataclasses import dataclass

from ._timeline_axis import TimeVariable
from ._timeline_expression import (
    TimeExpression,
    add_time,
    difference_limits,
    expression_axes,
    expression_limits,
    known_time_point,
    scale_time,
    unbounded_time,
)


def _covers(end: TimeExpression, start: TimeExpression) -> bool:
    minimum, _ = difference_limits(end, start)
    # Native microseconds can carry floating-point noise at a touching edge.
    return minimum is not None and minimum >= -1e-10


def _guard_candidates(values: tuple[TimeExpression, ...]) -> tuple[TimeExpression, ...]:
    """Keep the pointwise maximum envelope without choosing crossing sweeps."""
    result: list[TimeExpression] = []
    for value in values:
        if any(_covers(old, value) for old in result):
            continue
        result = [old for old in result if not _covers(value, old)]
        result.append(value)
    return tuple(result)


def _guard_limits(values: tuple[TimeExpression, ...]) -> tuple[TimeExpression, ...]:
    negated = tuple(scale_time(value, -1) for value in values)
    return tuple(scale_time(value, -1) for value in _guard_candidates(negated))


@dataclass
class PulseGuard:
    """Validation-only timestamp transfer and managed-pulse entry limits.

    F(x) = max(x + shifts, floors). Multiple candidates retain crossing sweep
    envelopes exactly, rather than choosing one sweep endpoint for every point.
    Every limit requires the entry timestamp x <= limit. No scheduling state is
    changed here; native Pulse still owns timestamp updates.
    """

    channel: int  # Logical generator channel, used in overlap diagnostics.
    shifts: tuple[TimeExpression, ...] = (TimeVariable(),)  # Entry offsets in cycles.
    floors: tuple[TimeExpression, ...] = ()  # Entry-independent ends in cycles.
    limits: tuple[TimeExpression, ...] = ()  # Entry upper bounds in cycles.
    unbounded: bool = False  # Author-owned segment cannot supply overlap proofs.

    @classmethod
    def placed(
        cls, channel: int, start: TimeExpression, finish: TimeExpression
    ) -> "PulseGuard":
        """Use a scheduled pulse's start and physical end, both in tProc cycles.

        A legal incoming tail cannot push the pulse later. Its finish therefore
        replaces the tail instead of extending every candidate by its length.
        """
        if unbounded_time(start) or unbounded_time(finish):
            return cls(channel, unbounded=True)
        return cls(channel, shifts=(), floors=(finish,), limits=(start,))

    def require(
        self, ends: Iterable[TimeExpression], limits: Iterable[TimeExpression]
    ) -> None:
        """Raise overlap if any end exceeds a limit at any sweep point."""
        if self.unbounded:
            return
        for end in ends:
            for limit in limits:
                if not _covers(limit, end):
                    raise ValueError(
                        f"repeat: channel {self.channel} pulse overlap; cannot prove "
                        "start >= previous end at every sweep point; use timeline_inc"
                    )

    def debit(self, advance: TimeExpression, *, consumed: bool) -> None:
        """Subtract the reference advance in cycles, flooring the tail at zero.

        A fully consumed runtime pulse proves a zero tail for every entry.
        """
        shifts = () if consumed else (scale_time(advance, -1),)
        self.then(PulseGuard(self.channel, shifts=shifts, floors=(TimeVariable(),)))

    def then(self, other: "PulseGuard") -> None:
        """Compose a following transfer, pulling its guards back to our entry."""
        if self.unbounded or other.unbounded:
            self.unbounded = True
            return
        self.require(self.floors, other.limits)
        limits = self.limits + tuple(
            add_time(limit, scale_time(shift, -1))
            for limit in other.limits
            for shift in self.shifts
        )
        self.limits = _guard_limits(limits)
        self.floors = _guard_candidates(
            other.floors
            + tuple(
                add_time(end, shift) for end in self.floors for shift in other.shifts
            )
        )
        self.shifts = _guard_candidates(
            tuple(add_time(a, b) for a in self.shifts for b in other.shifts)
        )

    def repeated(self, minimum: int, maximum: int, sweeps: Set[str]) -> "PulseGuard":
        """Compose all legal counts, holding only the named outer sweeps fixed.

        F^n(x) has shifts n*a and floors b + max(0, (n-1)*a).
        Guards at entries k=0..maximum-1 need x+k*a <= limit;
        their constant floors need b+max(0, (maximum-2)*a) <= limit.
        Each expression is affine in k, so its endpoints cover all interior
        integer counts at each sweep point, even when candidate sweeps cross.
        """
        if self.unbounded:
            return PulseGuard(self.channel, unbounded=True)
        if maximum == 0:
            return PulseGuard(self.channel)

        # Only an enclosing sweep index stays fixed across the backedge.
        # A local counter or runtime write may select a different next value.
        def invariant(value: TimeExpression, *, upper: bool) -> TimeExpression:
            if (
                expression_axes(value).keys() <= sweeps
                and known_time_point(value, {}) is not None
            ):
                return value
            low, high = expression_limits(value)
            bound = high if upper else low
            if bound is None:
                raise ValueError("repeat cannot prove a finite pulse boundary")
            return TimeVariable(bound)

        shifts = tuple(invariant(v, upper=True) for v in self.shifts)
        floors = tuple(invariant(v, upper=True) for v in self.floors)
        starts = tuple(invariant(v, upper=False) for v in self.limits)
        if maximum >= 2:
            self.require(
                floors
                + tuple(
                    add_time(end, scale_time(shift, maximum - 2))
                    for end in floors
                    for shift in shifts
                ),
                starts,
            )
        limits = starts + tuple(
            add_time(limit, scale_time(shift, 1 - maximum))
            for limit in starts
            for shift in shifts
        )
        return PulseGuard(
            self.channel,
            _guard_candidates(
                tuple(scale_time(a, n) for n in (minimum, maximum) for a in shifts)
                + ((TimeVariable(),) if minimum == 0 else ())
            ),
            _guard_candidates(
                floors
                + tuple(
                    add_time(end, scale_time(shift, maximum - 1))
                    for end in floors
                    for shift in shifts
                )
            ),
            _guard_limits(limits),
        )
