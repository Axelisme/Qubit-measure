"""Acquire a built program in an active Schedule or step.

These functions connect the two sides: Schedule knows loops and stopping
but no program; a program knows acquisition but no Schedule. Every function takes
the active Schedule or step first, as owner, and retries producer errors. owner is
positional-only so that a program may accept its own option of that name. Except for
run_acquire_shots, they write converted data to the explicit out buffer or slot,
trigger live updates and can stop early on the data. A throttled last frame is
drawn when the Schedule exits without an exception. Cancellation returns partial
slot data, or None for shots; only a stopped Schedule token records a stopped
outcome. KeyboardInterrupt propagates without retry, exhausted producer errors
propagate unchanged, and conversion or update errors propagate without retry.

Other keywords go to the program unchanged. progress, round_hook and cancel_flag
are set by these functions, so passing one raises TypeError before acquisition.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import (
    Any,
    Generic,
    Protocol,
    TypeVar,
    Unpack,
    runtime_checkable,
)

import numpy as np
from numpy.typing import NDArray

from zcu_tools.experiment.v2.runtime.acquisition import (
    DEFAULT_ACQUIRE_RETRIES,
    AcquireOptions,
    AcquisitionRunner,
    SignalArray,
    StopCondition,
    SynchronousAcquireKeywords,
    default_decimated_raw2signal_fn,
    default_raw2signal_fn,
    require_positive_rounds,
)
from zcu_tools.experiment.v2.runtime.schedule import Schedule, ScheduleStep
from zcu_tools.experiment.v2.runtime.signal_buffer import SignalBuffer, SignalSlot
from zcu_tools.program.acquisition import ShotReducer, ShotResult

T_Raw = TypeVar("T_Raw")
T_Raw_co = TypeVar("T_Raw_co", covariant=True)


@dataclass(frozen=True)
class RunOptions(Generic[T_Raw]):
    """Policy for Schedule run acquisition and slot conversion.

    retry is the nonnegative number of extra attempts (default one), including
    shot overrun. Zero never retries. Exhausted producer failures propagate as
    the original exception; concurrent cancellation does not suppress them.
    Overrun restores the pre-acquire slot, and so does every failed attempt when
    accumulating. External stop and interruption never
    retry. progress=False hides native acquisition progress; the rounds bar uses
    label "rounds" and remains visible only at the
    root. stop_condition is a no-argument callback run after each completed round
    has been converted and written. True or StopDecision(met=True) stops this
    acquire, not the Schedule. Finite StopDecision values are logged on early
    completion. converter maps cumulative and final raw payloads to the
    output shape. None selects the default: integrated requires one ADC and one
    read per shot; decimated requires one ADC and retains all repetition/read/
    sample axes; reduced writes the reducer output unchanged. Ambiguous defaults raise ValueError
    requesting an explicit converter. run_acquire_shots instead returns retained
    raw shots and their unapplied mask without a slot, and rejects converter
    and stop_condition policies.
    Its rounds count must be one. Converter and live update exceptions
    propagate without retry or a failed acquisition outcome.
    on_stop optionally observes external cancellation once per cooperative return,
    after acquire scope release and progress cleanup, before returning the signal
    view or raw-shot stop result. It also runs when already stopped before
    acquisition. Pure data stop,
    producer/converter/update failures and KeyboardInterrupt do not call it.
    Observer exceptions propagate unchanged without retry or outcome changes.
    """

    retry: int = DEFAULT_ACQUIRE_RETRIES
    progress: bool = False
    stop_condition: StopCondition | None = None
    converter: Callable[[T_Raw], SignalArray] | None = None
    on_stop: Callable[[], None] | None = None


# The run functions pass these to the program themselves, so a second value would clash.
_CONTROLLED_OPTIONS = {
    "progress": "use RunOptions(progress=...)",
    "round_hook": "for live updates use SignalBuffer(on_update=...)",
    "cancel_flag": "stopping follows the Schedule; "
    "to stop on the data use RunOptions(stop_condition=...)",
}


def _adapt_run_options(
    options: RunOptions[T_Raw] | None, qick_options: dict[str, object]
) -> tuple[RunOptions[T_Raw], AcquireOptions]:
    """Reject controlled options, then select policy and consume validated rounds."""
    for name, instead in _CONTROLLED_OPTIONS.items():
        if name in qick_options:
            raise TypeError(f"{name} cannot be passed to the program here: {instead}")
    selected = RunOptions[T_Raw]() if options is None else options
    rounds = require_positive_rounds(qick_options.pop("rounds", 1))
    return (
        selected,
        AcquireOptions(
            rounds=rounds,
            retry=selected.retry,
            progress=selected.progress,
            stop_condition=selected.stop_condition,
            on_stop=selected.on_stop,
        ),
    )


@runtime_checkable
class _ShotMaskPrecheck(Protocol):
    """Reject decimated acquisition or native threshold when masks are registered.

    Treat producers without this capability as having no mask sources. A
    producer with sources raises ValueError for incompatible options at entry,
    before acquisition or any retries.
    """

    def check_shot_mask_options(
        self, *, threshold: object = None, decimated: bool = False
    ) -> None: ...


class IntegratedProgram(Protocol[T_Raw_co]):
    """Producer requiring only synchronous acquire, not other acquisition modes.

    Return cumulative raw data and call round_hook after each completed round
    with one-based round index, cumulative raw data and the supplied cancel flag.
    Check cancel_flag before another round. Cancellation retains completed data;
    before any round raise StoppedPartialAcquireError. Native keywords follow
    SynchronousAcquireKeywords. Other producer exceptions use the runner's retry
    budget, then propagate unchanged instead of returning partial data.
    """

    def acquire(
        self, soc: object, **kwargs: Unpack[SynchronousAcquireKeywords[T_Raw_co]]
    ) -> T_Raw_co: ...


class ShotProgram(Protocol):
    """Synchronous integrated producer retaining visible raw shots and a mask.

    acquire(soc, **kwargs) accepts SynchronousAcquireKeywords, returns averaged
    IQ data and follows IntegratedProgram's cancellation and failure contract.
    The runner delivers get_shot_result() unchanged after successful acquisition.
    """

    def acquire(
        self,
        soc: object,
        **kwargs: Unpack[SynchronousAcquireKeywords[list[NDArray[np.float64]]]],
    ) -> list[NDArray[np.float64]]: ...

    def get_shot_result(self) -> ShotResult | None:
        """Return visible raw shots and their mask, or None if no buffer is available."""
        ...


class DecimatedProgram(Protocol[T_Raw_co]):
    """Producer requiring only synchronous acquire_decimated.

    Raw cumulative traces and round hooks follow IntegratedProgram. Native
    keywords follow SynchronousAcquireKeywords.
    """

    def acquire_decimated(
        self,
        soc: object,
        **kwargs: Unpack[SynchronousAcquireKeywords[T_Raw_co]],
    ) -> T_Raw_co: ...


class ReducedProgram(Protocol):
    """Producer requiring only joint-ADC acquire_reduced.

    reducer receives normalized visible ADC IQ and a (points, reps) keep mask.
    Return the reducer's (*point_dims, *axes) output on the completed state,
    or None only in unsupported stepped mode. Round hooks, cancellation and
    failures follow IntegratedProgram's synchronous contract.
    """

    def acquire_reduced[State](
        self,
        soc: object,
        *,
        reducer: ShotReducer[State],
        rounds: int = 1,
        step_rounds: bool = False,
        **qick_options: object,
    ) -> NDArray[np.float64] | None: ...


def run_acquire(
    owner: Schedule[Any] | ScheduleStep[Any, Any],
    /,
    program: IntegratedProgram[list[NDArray[np.float64]]],
    soc: object,
    *,
    out: SignalBuffer | SignalSlot,
    accumulate: bool = False,
    options: RunOptions[list[NDArray[np.float64]]] | None = None,
    **qick_options: object,
) -> SignalArray:
    """Acquire IQ, write out and trigger live updates.

    Run means slot/live updates, automatic retry via options.retry, and
    data-driven stopping via options.stop_condition. Native program acquire
    only returns data; this function owns the run side effects.
    owner is an active Schedule or step. out is a SignalBuffer or indexed
    selection matching the converted shape. Overwrite by default.
    accumulate=True adds this acquisition to the previous output once, and a
    cell still NaN takes its first result directly. Accumulate only sums and
    counts: added means, such as default IQ, are not the overall mean.
    program supplies synchronous acquire; soc is its borrowed transport.
    options controls retry, native progress, stop and raw conversion. With
    no converter, require one ADC and one read per shot, otherwise raise
    ValueError requesting an explicit converter. Final-axis IQ becomes complex.
    Native qick_options are forwarded. Passing progress, round_hook or cancel_flag
    raises TypeError. rounds defaults to one and must be a positive integer
    excluding bool. Return the live slot, including partial data on
    cancellation. KeyboardInterrupt and exhausted producer errors propagate unchanged.
    Converter and update errors propagate without retry. Registered shot masks
    omit consumed reads and mask-only ADCs. Native QICK threshold projection
    with registered masks raises ValueError before acquisition.
    """
    if isinstance(program, _ShotMaskPrecheck):
        program.check_shot_mask_options(threshold=qick_options.get("threshold"))
    selected, acquire_options = _adapt_run_options(options, qick_options)
    return AcquisitionRunner(owner, soc).run(
        out=out,
        accumulate=accumulate,
        acquire=program.acquire,
        signal_fn=(
            default_raw2signal_fn if selected.converter is None else selected.converter
        ),
        options=acquire_options,
        acquire_kwargs=qick_options,
    )


def run_acquire_shots(
    owner: Schedule[Any] | ScheduleStep[Any, Any],
    /,
    program: ShotProgram,
    soc: object,
    *,
    options: RunOptions[list[NDArray[np.float64]]] | None = None,
    **qick_options: object,
) -> ShotResult | None:
    """Acquire once and return visible raw shots and their unapplied mask.

    program supplies synchronous acquire and get_shot_result(); soc is its
    borrowed transport. owner is an active Schedule or step; it needs no buffer.
    This function does not convert the shots, write a slot, or apply the mask.
    options selects retry, native progress and on_stop. qick_options are
    forwarded to acquire. Passing progress, round_hook or cancel_flag raises
    TypeError. Return None on cooperative external cancellation;
    only a stopped Schedule token records a stopped Schedule outcome.
    on_stop runs once after acquire scope release and progress cleanup.
    KeyboardInterrupt and exhausted producer errors propagate unchanged.
    Producer failures, including shot overrun, use the nonnegative retry
    budget without slot restoration. A partial-acquire error without an
    external stop propagates unchanged after retry is exhausted.
    ValueError rejects negative retry, converter or stop_condition policies,
    and rounds other than the single positive integer 1. RuntimeError means
    program.get_shot_result() provided no raw shot buffer after successful acquire.
    Progress callback errors propagate unchanged without retry or marking
    acquisition failed, after acquire scope release and progress cleanup;
    they do not call on_stop. Neither raw-buffer access failures nor on_stop
    failures are retried. Registered mask sources omit consumed reads and
    mask-only ADCs. Native QICK threshold projection cannot be combined
    with registered mask sources.
    """
    selected, acquire_options = _adapt_run_options(options, qick_options)
    if selected.converter is not None or selected.stop_condition is not None:
        raise ValueError("run_acquire_shots does not convert or apply data stop")
    if acquire_options.rounds != 1:
        raise ValueError("run_acquire_shots requires rounds=1")
    completed = AcquisitionRunner(owner, soc).run_shots(
        acquire=program.acquire,
        options=acquire_options,
        acquire_kwargs=qick_options,
    )
    if not completed:
        return None
    shots = program.get_shot_result()
    if shots is None:
        raise RuntimeError("program did not provide a raw shot buffer")
    return shots


def run_acquire_decimated(
    owner: Schedule[Any] | ScheduleStep[Any, Any],
    /,
    program: DecimatedProgram[list[NDArray[np.float64]]],
    soc: object,
    *,
    out: SignalBuffer | SignalSlot,
    accumulate: bool = False,
    options: RunOptions[list[NDArray[np.float64]]] | None = None,
    **qick_options: object,
) -> SignalArray:
    """Acquire traces, write out and trigger live updates.

    Run means slot/live updates, automatic retry via options.retry, and
    data-driven stopping via options.stop_condition. Native program acquire
    only returns data; this function owns the run side effects.
    owner is an active Schedule or step. out is a SignalBuffer or indexed
    selection matching the converted shape. Overwrite by default.
    accumulate=True adds this acquisition to the previous output once, and a
    cell still NaN takes its first result directly. Accumulate only sums and
    counts: added means, such as default IQ, are not the overall mean.
    program supplies synchronous acquire_decimated; soc is its transport.
    options controls retry, native progress, stop and raw conversion. With
    no converter, require one ADC, otherwise raise ValueError requesting an
    explicit converter. Final-axis IQ becomes complex, retaining all
    repetition, read and sample axes. Native qick_options are forwarded.
    Passing progress, round_hook or cancel_flag raises TypeError.
    rounds defaults to one and must be a positive
    integer excluding bool. Return the live slot, including partial data on
    cancellation. KeyboardInterrupt and exhausted producer errors propagate unchanged.
    Converter and update errors propagate without retry. Registered shot mask
    sources raise ValueError before acquisition because they need integrated IQ.
    """
    if isinstance(program, _ShotMaskPrecheck):
        program.check_shot_mask_options(decimated=True)
    selected, acquire_options = _adapt_run_options(options, qick_options)
    return AcquisitionRunner(owner, soc).run(
        out=out,
        accumulate=accumulate,
        acquire=program.acquire_decimated,
        signal_fn=(
            default_decimated_raw2signal_fn
            if selected.converter is None
            else selected.converter
        ),
        options=acquire_options,
        acquire_kwargs=qick_options,
    )


# tolerated: The reducer is required beside the owner, program, output and policy.
def run_acquire_reduced[State](  # noqa: PLR0913
    owner: Schedule[Any] | ScheduleStep[Any, Any],
    /,
    program: ReducedProgram,
    soc: object,
    *,
    out: SignalBuffer | SignalSlot,
    accumulate: bool = False,
    reducer: ShotReducer[State],
    options: RunOptions[NDArray[np.float64]] | None = None,
    **qick_options: object,
) -> SignalArray:
    """Reduce shot rounds, write out and trigger live updates.

    Run means slot/live updates, automatic retry via options.retry, and
    data-driven stopping via options.stop_condition. Native program acquire
    only returns data; this function owns the run side effects.
    owner is an active Schedule or step. out is a SignalBuffer or indexed
    selection matching the converted shape. Overwrite by default.
    accumulate=True adds this acquisition to the previous output once, and a
    cell still NaN takes its first result directly. Accumulate only sums and
    counts: added means, such as default IQ, are not the overall mean.
    program needs only acquire_reduced; soc is its transport. Each completed
    round updates reducer state with normalized visible ADC IQ and a keep mask.
    options selects retry/progress/stop and conversion; converter=None writes
    reducer output directly without averaging. Native qick_options
    are forwarded. Passing progress, round_hook or cancel_flag raises TypeError.
    rounds defaults to one and must be a positive integer
    excluding bool. Return the live slot, retaining completed rounds on
    cancellation. KeyboardInterrupt and exhausted producer errors propagate unchanged.
    None producer results, conversion and update failures propagate without retry.
    """
    selected, acquire_options = _adapt_run_options(options, qick_options)

    def convert(raw: NDArray[np.float64] | None) -> SignalArray:
        if raw is None:
            raise ValueError("run_acquire_reduced requires synchronous results")
        return raw if selected.converter is None else selected.converter(raw)

    return AcquisitionRunner(owner, soc).run(
        out=out,
        accumulate=accumulate,
        acquire=program.acquire_reduced,
        signal_fn=convert,
        options=acquire_options,
        acquire_kwargs=dict(qick_options, reducer=reducer),
    )
