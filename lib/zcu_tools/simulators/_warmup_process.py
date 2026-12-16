"""Own the one compiler job shared by all environments in this process."""

import json
import logging
import os
import subprocess
import sys
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from threading import Lock, Thread
from typing import Literal

from zcu_tools.simulate.boundary import CancellationQuery, Cancelled
from zcu_tools.simulate.compilation import compiler_environment

from ._warmup_worker import RESULT_PREFIX

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WarmupStatus:
    """Terminal status of the process-wide compilation job.

    state is "ready" if all requested builds succeeded or "failed" if a build
    or the worker failed. error gives the failure details, or None when ready.
    """

    state: Literal["ready", "failed"]
    error: str | None = None


_lock = Lock()
_result: Future[WarmupStatus] | None = None


def _reset_in_fork_child() -> None:
    # The supervisor and any lock holder are still in the original process.
    global _lock, _result
    _lock = Lock()
    _result = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_in_fork_child)


def _failed(error: str) -> WarmupStatus:
    logger.error("Simulator background compilation failed: %s", error)
    return WarmupStatus("failed", error)


def _collect(process: subprocess.Popen[str]) -> WarmupStatus:
    # Drain concurrently with compilation: even many failures cannot fill
    # the output pipe and prevent the worker from exiting.
    assert process.stdout is not None
    assert process.stdin is not None
    report = None
    with process.stdin, process.stdout:
        for line in process.stdout:
            if line.startswith(RESULT_PREFIX):
                report = line.removeprefix(RESULT_PREFIX)
            else:
                logger.debug("Simulator compiler: %s", line.rstrip())
        code = process.wait()
    if code != 0:
        return _failed(f"compiler process exited with status {code}")
    if report is None:
        return _failed("compiler process exited without a compilation report")
    try:
        failures = json.loads(report)
    except json.JSONDecodeError as error:
        return _failed(f"invalid compiler report: {error}")
    if not isinstance(failures, list) or not all(
        isinstance(item, str) for item in failures
    ):
        return _failed("invalid compiler report: expected a JSON list of strings")
    return _failed("\n".join(failures)) if failures else WarmupStatus("ready")


def _run(result: Future[WarmupStatus], opencl_dimension: int | None) -> None:
    command = [sys.executable, "-u", "-m", "zcu_tools.simulators._warmup_worker"]
    if opencl_dimension is not None:
        command.append(str(opencl_dimension))
    try:
        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=compiler_environment(),
        ) as process:
            status = _collect(process)
    except Exception as exc:
        # Failure anywhere in the background job must unblock every waiter.
        logger.exception("Simulator background compilation could not finish")
        status = WarmupStatus("failed", f"{type(exc).__name__}: {exc}")
    result.set_result(status)


def start(opencl_dimension: int | None) -> None:
    """Schedule one worker, optionally building OpenCL for this state count."""
    global _result
    with _lock:
        if _result is not None:
            return
        _result = result = Future()
        try:
            Thread(
                target=_run,
                args=(result, opencl_dimension),
                name="simulation-warmup",
                daemon=True,
            ).start()
        except RuntimeError as exc:
            result.set_result(_failed(f"could not start compiler supervisor: {exc}"))


def wait(cancel: CancellationQuery | None) -> WarmupStatus | None:
    """Wait for the worker if started; Stop interrupts only this wait."""
    with _lock:
        result = _result
    if result is None:
        return None
    if cancel is None or result.done():
        return result.result()
    # ADR-0078: Stop interrupts the caller's wait, never the compiler job.
    while True:
        if cancel.is_set():
            raise Cancelled()
        if result.done():
            return result.result()
        with suppress(TimeoutError):
            result.result(timeout=0.01)
