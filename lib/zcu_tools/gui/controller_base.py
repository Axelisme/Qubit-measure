"""Shared Controller base for the analysis GUI apps (fluxdep, dispersive).

This Qt-free base stores app State and EventBus and dispatches payloads for
its subclasses. Each subclass owns its command methods and domain services.

The base is generic over both the State and the EventBus type, so
``self.state`` / ``self.bus`` return each app's concrete type with no casts. It
never imports a concrete ``EventBus``: the subclass resolves ``bus or
EventBus()`` for its own app and passes the concrete instance up. main-gui does
NOT inherit this (it has a different construction path and an operation
lifecycle); only the two copy-then-rewrite analysis siblings do.
"""

from __future__ import annotations

from typing import Generic, TypeVar

from zcu_tools.gui.event_bus import BaseEventBus, BasePayload

StateT = TypeVar("StateT")
BusT = TypeVar("BusT", bound=BaseEventBus)


class BaseController(Generic[StateT, BusT]):
    """Storage + property skeleton shared by the analysis-GUI Controllers."""

    def __init__(self, state: StateT, bus: BusT) -> None:
        self._state = state
        self._bus = bus

    @property
    def state(self) -> StateT:
        return self._state

    @property
    def bus(self) -> BusT:
        return self._bus

    def _emit(self, payload: BasePayload) -> None:
        """Dispatch an EventBus payload to every subscriber of its type."""
        self._bus.emit(payload)
