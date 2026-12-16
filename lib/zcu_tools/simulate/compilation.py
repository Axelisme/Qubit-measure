"""Opt-in Numba targets for simulator background compilation."""

import logging
import os
from collections.abc import Callable
from typing import Literal, override

from numba import njit, types
from numba.core import event as numba_event
from numba.core import sigutils
from numba.core.registry import CPUDispatcher

from . import _numba_cache as _numba_cache  # Configure before creating dispatchers.

logger = logging.getLogger(__name__)

type _Arguments = tuple[types.Type, ...]
_targets: dict[CPUDispatcher, tuple[_Arguments, ...]] = {}
_reported: set[tuple[CPUDispatcher, _Arguments]] = set()


class _CompilationListener(numba_event.Listener):
    @override
    def on_start(self, event: numba_event.Event) -> None:
        data = event.data
        if data is None:
            return
        dispatcher = data["dispatcher"]
        declared = _targets.get(dispatcher)
        if declared is None:
            return
        args = data["args"]
        key = (dispatcher, args)
        if args in declared or key in _reported:
            return
        _reported.add(key)
        function = dispatcher.py_func
        logger.warning(
            "Starting Numba compilation of undeclared warmup signature for %s.%s%s",
            function.__module__,
            function.__qualname__,
            args,
        )

    @override
    def on_end(self, event: numba_event.Event) -> None:
        pass


# Numba emits this event under its compiler lock, after memory and disk misses.
numba_event.register("numba:compile", _CompilationListener())


def warmup_njit(
    *signatures: str,
    nogil: bool = False,
    inline: Literal["never", "always"] = "never",
) -> Callable[[Callable[..., object]], CPUDispatcher]:
    """Register a function for background compilation without compiling at import.

    Pass at least one Numba signature string, for example
    ``"float64(float64[::1], float64)"``. These expressions can use names from
    ``numba.types`` and names already defined in the function's module. Only
    the argument types identify a cached specialization; Numba infers the
    return type. Missing or unparseable signatures raise ``ValueError`` when
    the decorator runs, normally during module import.

    The decorated function is a normal Numba dispatcher with disk caching
    enabled. ``nogil=True`` releases the GIL while running native code.
    ``inline="always"`` requests Numba IR inlining into compiled callers;
    ``inline="never"`` disables that inlining.

    Calls with undeclared argument types still use Numba's normal cache and
    compilation path. On a compile start for an undeclared signature, a
    warning names the function and its argument types once per process per
    function and signature. Cache hits and declared signatures do not warn.
    An inlined function with no compile event of its own does not warn.
    """
    if not signatures:
        raise ValueError("warmup_njit requires at least one signature")

    def decorate(function: Callable[..., object]) -> CPUDispatcher:
        namespace = {**vars(types), **function.__globals__}
        declared = []
        for signature in signatures:
            try:
                # Lazy dispatch uses only argument types as the cache key.
                args, _ = sigutils.normalize_signature(eval(signature, namespace))
            except Exception as exc:
                name = f"{function.__module__}.{function.__qualname__}"
                raise ValueError(
                    f"{name}: invalid warmup signature {signature!r}"
                ) from exc
            declared.append(args)
        dispatcher = njit(cache=True, nogil=nogil, inline=inline)(function)
        _targets[dispatcher] = tuple(declared)
        return dispatcher

    return decorate


def compiler_environment() -> dict[str, str]:
    """Copy the current environment for a compiler using the same cache inputs.

    Restore the original NUMBA_CACHE_DIR override (or its absence) so a fresh
    interpreter computes the same namespace instead of nesting it. Do not
    modify this process's environment or Numba configuration.
    """
    environment = os.environ.copy()
    if _numba_cache.initial_cache_parent is None:
        environment.pop("NUMBA_CACHE_DIR", None)
    else:
        environment["NUMBA_CACHE_DIR"] = _numba_cache.initial_cache_parent
    return environment


def compile_warmup_targets() -> tuple[str, ...]:
    """Warm the disk cache for all declared signatures in imported modules.

    Call only in the warmup child process, after importing the modules that
    define the targets. Numba reuses cached code or compiles each signature
    without calling the decorated function.

    A failed signature is logged without stopping the remaining signatures
    or functions. The returned tuple has one string per failure with the
    fully qualified function name, argument types, and exception type and
    message. An empty tuple means no compilation failed.
    """
    failures = []
    for dispatcher, signatures in tuple(_targets.items()):
        for args in signatures:
            try:
                dispatcher.compile(args)
            except Exception as exc:
                function = dispatcher.py_func
                name = f"{function.__module__}.{function.__qualname__}"
                logger.exception("Warmup compilation failed for %s%s", name, args)
                failures.append(f"{name}{args}: {type(exc).__name__}: {exc}")
    return tuple(failures)
