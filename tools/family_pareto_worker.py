"""Isolate one Pareto policy and enforce per-evolve wall deadlines."""

import logging
import pickle
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from multiprocessing.connection import Connection
from time import perf_counter
from traceback import format_exception

from zcu_tools.simulate.evolution import NoValidKernel

from tools.family_pareto_results import EvolveTimeout, FamilyResult


@dataclass(frozen=True)
class _EvolveBoundary:
    started: bool
    timestamp: float


@dataclass(frozen=True)
class _ChildFailure:
    diagnostic: str
    traceback: str
    payload: bytes | None

    @classmethod
    def from_exception(cls, error: BaseException) -> "_ChildFailure":
        # NoValidKernel has a keyword-only constructor and is not pickle-roundtrippable.
        if isinstance(error, NoValidKernel):
            payload = pickle.dumps(
                partial(
                    NoValidKernel,
                    str(error),
                    domain=error.domain,
                    points=error.points,
                    segments=error.segments,
                    attempted=error.attempted,
                )
            )
        else:
            try:
                payload = pickle.dumps(error)
            except Exception:
                logging.exception("Policy exception serialization failed")
                payload = None
        return cls(
            f"{type(error).__name__}: {error}",
            "".join(format_exception(error)),
            payload,
        )

    def restore(self) -> BaseException:
        if self.payload is None:
            error = RuntimeError(f"Unserializable policy failure: {self.diagnostic}")
        else:
            try:
                error = pickle.loads(self.payload)
                if isinstance(error, partial):
                    error = error()
            except Exception as transport_error:
                logging.exception("Policy exception deserialization failed")
                error = RuntimeError(
                    f"Could not restore policy failure: {self.diagnostic} ({transport_error})"
                )
        error.add_note(f"Policy worker traceback:\n{self.traceback}")
        return error


class PolicyMonitor:
    """Child-side evolve watch and untimed progress for one policy."""

    def __init__(self, channel: Connection) -> None:
        """Borrow the child end of the policy's pipe; the worker owns its lifetime."""
        self._channel = channel

    @contextmanager
    def watch_evolve(self) -> Generator[None]:
        """Signal both boundaries of one evolve, even when that evolve raises."""
        self._channel.send(_EvolveBoundary(True, perf_counter()))
        try:
            yield
        finally:
            self._channel.send(_EvolveBoundary(False, perf_counter()))

    def emit(self, event: dict[str, object]) -> None:
        """Deliver one untimed progress event to the parent."""
        self._channel.send(event)


PolicyJob = Callable[[PolicyMonitor], FamilyResult]


def _work(channel: Connection, measure: PolicyJob) -> None:
    with channel:
        try:
            result = measure(PolicyMonitor(channel))
        except BaseException as error:
            logging.exception("Policy worker failed")
            channel.send(_ChildFailure.from_exception(error))
        else:
            channel.send(result)


def _receive(
    channel: Connection,
    seconds: float,
    progress: Callable[[dict[str, object]], None] | None,
) -> FamilyResult | EvolveTimeout:
    deadline = None
    number = 0
    while True:
        if deadline is not None and not channel.poll(max(0, deadline - perf_counter())):
            return EvolveTimeout(seconds, number)
        message = channel.recv()
        if isinstance(message, _EvolveBoundary):
            if message.started:
                number += 1
                deadline = message.timestamp + seconds
            else:
                # A completed overrun can already be in the pipe when the parent wakes.
                if deadline is not None and message.timestamp > deadline:
                    return EvolveTimeout(seconds, number)
                deadline = None
        elif isinstance(message, _ChildFailure):
            raise message.restore()
        elif isinstance(message, FamilyResult):
            return message
        elif progress is not None:
            progress(message)


def run_policy_worker(
    measure: PolicyJob,
    seconds: float,
    progress: Callable[[dict[str, object]], None] | None,
) -> FamilyResult | EvolveTimeout:
    """Run a pickleable policy job in a fresh process and reap it before returning.

    The job must watch each evolve through the supplied monitor. Only watched
    calls have a deadline, in wall seconds. An overrun kills the process and
    returns its evolve ordinal; the worker's failures are raised, not timed out.
    Progress runs in the parent and never contributes to the sample clocks.
    """
    ctx = get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    with receive, send:
        worker = ctx.Process(target=_work, args=(send, measure))
        worker.start()
        send.close()
        try:
            try:
                outcome = _receive(receive, seconds, progress)
            except EOFError as error:
                worker.join()
                raise RuntimeError(
                    f"Policy worker exited without a result (exit {worker.exitcode})"
                ) from error
            if not isinstance(outcome, EvolveTimeout):
                worker.join()
                if worker.exitcode != 0:
                    raise RuntimeError(f"Policy worker failed (exit {worker.exitcode})")
            return outcome
        finally:
            if worker.is_alive():
                worker.kill()
            worker.join()
            worker.close()
