"""Fresh interpreter entry point for the simulator compiler."""

import json
import logging
import os
import sys
from contextlib import redirect_stdout
from importlib import import_module
from threading import Thread

RESULT_PREFIX = "SIMULATOR_WARMUP_RESULT="


def _exit_with_parent() -> None:
    # The parent holds the only writer (not inherited by Popen). Both Linux
    # and Windows close it on owner exit, including a forced termination.
    # Read the descriptor directly so interpreter shutdown cannot contend
    # with a daemon thread holding Python's buffered stdin lock.
    os.read(0, 1)
    os._exit(1)


def _compile(opencl_dimension: int | None) -> tuple[str, ...]:
    # These imports register targets without running numerical workloads.
    from zcu_tools.simulate.compilation import compile_warmup_targets
    from zcu_tools.simulate.evolution import warmup_opencl

    for model in ("ftf", "single_fluxonium", "six_fluxonium"):
        import_module(f"zcu_tools.simulators.{model}.environment.runtime")

    failures = compile_warmup_targets()
    if opencl_dimension is not None:
        failures += warmup_opencl(opencl_dimension)
    return failures


def _main() -> None:
    Thread(target=_exit_with_parent, name="warmup-parent-watch", daemon=True).start()
    with redirect_stdout(sys.stderr):
        try:
            if len(sys.argv) > 2:
                raise ValueError("expected at most one OpenCL dimension")
            dimension = int(sys.argv[1]) if len(sys.argv) == 2 else None
            failures = _compile(dimension)
        except Exception as exc:
            logging.getLogger(__name__).exception("Simulator compiler could not finish")
            failures = (f"{type(exc).__name__}: {exc}",)
    print(f"\n{RESULT_PREFIX}{json.dumps(failures)}", flush=True)


if __name__ == "__main__":
    _main()
