"""Opt-in Numba targets for simulator background compilation."""

import logging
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
            "Numba compiled undeclared warmup signature for %s.%s%s",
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
    """Register compile inputs and return a lazy, cached Numba dispatcher."""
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


def compile_warmup_targets() -> tuple[str, ...]:
    """Compile declared signatures of imported targets without invoking them."""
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
