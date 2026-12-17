"""Shared hardware mutual-exclusion gate for measurement-session apps."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import Enum

from zcu_tools.gui.event_bus import BaseEventBus, OriginKind
from zcu_tools.gui.session.events import GateChangedPayload, GatePresence
from zcu_tools.gui.session.ports import (
    ExclusionGate,
    HardwareHolder,
    OperationConflictError,
)
from zcu_tools.gui.session.ports import (
    OperationKind as SessionOpKind,
)

__all__ = ["GatePresence", "RunBlocksHardwareGate"]


_SOC = SessionOpKind.SOC.value
_DEVICE = SessionOpKind.DEVICE.value


def _norm(kind: str) -> str:
    """Return the kind's wire string."""

    return kind.value if isinstance(kind, Enum) else str(kind)


@dataclass(frozen=True)
class _ActiveLease:
    """An active exclusion lease keyed by an operation token."""

    kind: str
    owner_id: str
    origin_kind: OriginKind
    note: str
    since: float
    resource_id: str | None = None


class RunBlocksHardwareGate(ExclusionGate):
    """Mutual exclusion among app run kinds, SoC and device operations.

    Any run kind conflicts with all run kinds, SoC and device operations.
    SoC operations conflict with each other. Device operations conflict with
    mutations of the same device (or any device if no resource is requested).
    """

    def __init__(
        self,
        *,
        run_kinds: Collection[str],
        bus: BaseEventBus,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run_kinds = frozenset(_norm(kind) for kind in run_kinds)
        self._bus = bus
        self._clock = clock
        self._active: dict[int, _ActiveLease] = {}

    def ensure_can_start(self, kind: str, *, resource_id: str | None = None) -> None:
        requested = _norm(kind)
        conflicting = next(
            (
                lease
                for lease in self._active.values()
                if self._conflicts(lease, requested, resource_id)
            ),
            None,
        )
        if conflicting is not None:
            raise OperationConflictError(
                f"Cannot start {requested}: {conflicting.kind} is active "
                f"for {conflicting.owner_id!r}",
                holder=HardwareHolder(conflicting.kind, conflicting.owner_id),
            )

    def register(
        self,
        token: int,
        kind: str,
        *,
        owner_id: str,
        origin_kind: OriginKind,
        note: str,
        resource_id: str | None = None,
    ) -> None:
        if not owner_id:
            raise ValueError("owner_id must not be empty")
        if not note.strip():
            raise ValueError("gate presence note must not be blank")
        self._active[token] = _ActiveLease(
            kind=_norm(kind),
            owner_id=owner_id,
            origin_kind=origin_kind,
            note=note,
            since=self._clock(),
            resource_id=resource_id,
        )
        self._emit_changed()

    def release(self, token: int) -> None:
        if token not in self._active:
            raise RuntimeError(f"Operation lease {token} is not active")
        del self._active[token]
        self._emit_changed()

    def snapshot(self) -> tuple[GatePresence, ...]:
        """Return a read-only presence projection without raw monotonic epochs."""

        now = self._clock()
        return tuple(
            GatePresence(
                kind=lease.kind,
                origin_kind=lease.origin_kind,
                note=lease.note,
                active_for_seconds=max(0.0, now - lease.since),
            )
            for lease in self._active.values()
        )

    def _emit_changed(self) -> None:
        self._bus.emit(GateChangedPayload(active=self.snapshot()))

    def has_active(self, kind: str) -> bool:
        return any(lease.kind == _norm(kind) for lease in self._active.values())

    def is_device_mutating(self, name: str) -> bool:
        return any(
            lease.kind == _DEVICE and lease.resource_id == name
            for lease in self._active.values()
        )

    def _conflicts(
        self,
        existing: _ActiveLease,
        requested: str,
        requested_resource: str | None,
    ) -> bool:
        existing_kind = existing.kind
        if existing_kind in self._run_kinds:
            return requested in self._run_kinds or requested in (_SOC, _DEVICE)
        if requested in self._run_kinds:
            return existing_kind in (_SOC, _DEVICE)
        if existing_kind == _SOC:
            return requested == _SOC
        if existing_kind == _DEVICE:
            return requested == _DEVICE and (
                requested_resource is None or existing.resource_id == requested_resource
            )
        return False
