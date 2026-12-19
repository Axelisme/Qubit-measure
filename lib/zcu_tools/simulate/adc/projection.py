"""Immutable outcome mixtures and Markov-chain readout populations."""

from dataclasses import dataclass, field

import numpy as np

from ._jump_transfer import then_depart
from .model import RealArray, checked_rates, readonly_array
from .populations import validate_populations


@dataclass(frozen=True)
class ProjectionChain:
    """Rank-1 projection states at an ordered sequence of read events.

    initial: finite nonnegative (*point_dims, states) first-event probabilities,
        with a positive state count and rows summing to 1 within 1e-6.
    rates_per_ns: finite nonnegative (states, states) rates in 1/ns, indexed
        [target, source], with zero diagonal. Must match the ADC model's rates.
    free_ns: one finite nonnegative (*point_dims,) duration per interval from
        the preceding event's population start to the end of its initial
        constant-rate propagation. This ends at the first control or next read
        start, unless an earlier window-tail transfer ends it. A window can
        include paths whose pulses precede the population origin. Carry uses
        the same elapsed budget from each path's own start.
    departures: one (*point_dims, states, states) table per interval from the
        end of free_ns to the next read start, indexed [source, target]. It can
        include a window-tail transfer, remaining free wait, control evolution
        or a transfer into the next read. Use identity if nothing remains.
        The finite nonnegative rows sum to 1 within 1e-6. Both tuples are empty
        for a single event.
    transitions: derived probabilities between successive read starts. Shot
        sampling carries the prior path state up to the window end or the end
        of its free-time budget, whichever comes first.

    Arrays are owned and read-only. Invalid probabilities, durations, rate
    tables or mismatched shapes raise ValueError.
    """

    initial: RealArray
    rates_per_ns: RealArray
    free_ns: tuple[RealArray, ...]
    departures: tuple[RealArray, ...]
    transitions: tuple[RealArray, ...] = field(init=False)

    def __post_init__(self) -> None:
        initial = readonly_array(
            validate_populations(self.initial), "initial populations"
        )
        rates = checked_rates(self.rates_per_ns)
        if rates.shape != (initial.shape[-1],) * 2:
            raise ValueError("directional rates must match the population state axis")
        if len(self.free_ns) != len(self.departures):
            raise ValueError("free_ns and departures must match in interval count")
        times = tuple(readonly_array(values, "free_ns") for values in self.free_ns)
        if any(
            values.shape != initial.shape[:-1] or np.any(values < 0) for values in times
        ):
            raise ValueError("free_ns must be nonnegative with shape (*points,)")
        departures = tuple(
            readonly_array(validate_populations(values), "departure populations")
            for values in self.departures
        )
        shape = (*initial.shape, initial.shape[-1])
        if any(values.shape != shape for values in departures):
            raise ValueError("departures must have shape (*points, states, states)")
        transitions = []
        for duration, departure in zip(times, departures, strict=True):
            transfer = then_depart(rates, duration, departure)
            transfer.setflags(write=False)
            transitions.append(transfer)
        object.__setattr__(self, "initial", initial)
        object.__setattr__(self, "rates_per_ns", rates)
        object.__setattr__(self, "free_ns", times)
        object.__setattr__(self, "departures", departures)
        object.__setattr__(self, "transitions", tuple(transitions))


@dataclass(frozen=True)
class ProjectionReadout:
    """Conditional initial populations for an ordered sequence of read events.

    weights: finite nonnegative (*point_dims, outcomes) probabilities, with a
        nonempty outcome axis and rows summing to one within ADC's 1e-6 tolerance.
    populations: nonempty tuple in logical event order. Each array has shape
        (*point_dims, outcomes, states), with the same positive state count,
        nonnegative finite entries and normalized rows within that tolerance.
        Each event starts an independent CTMC; transitions during a read affect
        its IQ only, not populations of later events.

    Arrays are copied read-only. Invalid shapes or probabilities raise ValueError.
    Validation never clips or renormalizes; callers explicitly prepare evolution
    populations with normalize_populations before constructing this record.
    """

    weights: RealArray
    populations: tuple[RealArray, ...]

    def __post_init__(self) -> None:
        weights = readonly_array(validate_populations(self.weights), "outcome weights")
        if not self.populations:
            raise ValueError("projection readout requires at least one event")
        populations = tuple(
            readonly_array(validate_populations(values), "event populations")
            for values in self.populations
        )
        shape = (*weights.shape, populations[0].shape[-1])
        if any(values.shape != shape for values in populations):
            raise ValueError(
                "event populations must have shape (*points, outcomes, states)"
            )
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "populations", populations)

    @classmethod
    def unprojected(cls, populations: RealArray) -> "ProjectionReadout":
        """Construct one event and one outcome from (*point_dims, states) rows.

        Preserve the caller's probabilities without normalization or extra RNG
        draws. Shape and probability errors are the same as the constructor.
        """
        values = validate_populations(populations)
        return cls(np.ones((*values.shape[:-1], 1)), (values[..., None, :],))
