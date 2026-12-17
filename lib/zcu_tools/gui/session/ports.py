"""Session ↔ app seam — ports the session services depend on.

The session services (connection / device / context / ...) never reach for a
concrete app collaborator; they depend on the narrow Protocols here and the app
injects its concrete implementation. This keeps the session core app-agnostic and
free of a back-edge to any ``gui.app.*`` package.

This module holds the **exclusion seam**: the session-core operation-kind
vocabulary (``OperationKind``), the conflict error, and the ``ExclusionGate``
port. Each app keeps its own concrete ``OperationGate`` (the conflict *policy*)
and adds its own app-specific kinds (measure: ``run``, ``workflow``, ``startup``);
the port is keyed by the kind's wire string so a session service can name a
session kind without the gate's full vocabulary leaking here (ADR-0066, decision
3 of the session-core extraction).

More driven-adapter ports (driver factory / progress transport) join
this module as the session services move in.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from zcu_tools.gui.event_bus import OriginKind
from zcu_tools.gui.expected_error import FailedPreconditionError

if TYPE_CHECKING:
    from zcu_tools.device import DeviceActivity
    from zcu_tools.device.base import BaseDeviceInfo
    from zcu_tools.gui.session.context_types import EntryInfo
    from zcu_tools.gui.session.types import DocumentSetCapture
    from zcu_tools.progress_bar.base import ProgressTotal, ProgressValue
    from zcu_tools.resources.entry import ResultEntry


_T = TypeVar("_T")


class OperationKind(str, Enum):
    """Session-core hardware operation kinds (the ones session services emit).

    A ``str``-valued enum: a member IS its wire string, so it passes straight
    through the str-keyed :class:`ExclusionGate`. App-specific kinds (measure's
    ``run``, a future sweep kind) live in the app and are added to the app's gate
    policy — they are deliberately absent here.
    """

    SOC = "soc"
    DEVICE = "device"


@dataclass(frozen=True)
class HardwareHolder:
    """Lease holder identified by its operation wire kind and its owner ID."""

    kind: str
    owner_id: str


class OperationConflictError(FailedPreconditionError):
    """Hardware operation rejected because another operation is active.

    Supply the user-facing message and optional stable reason code. A rejection
    against a specific hardware lease also carries its holder; otherwise
    `holder` is None.
    """

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "",
        holder: HardwareHolder | None = None,
    ) -> None:
        super().__init__(message, reason_code=reason_code)
        self.holder = holder


class ExclusionGate(Protocol):
    """The hardware mutual-exclusion seam a session service depends on.

    ``kind`` is the operation kind's wire string (an ``OperationKind`` member
    passes directly, being a ``str``). The concrete gate (app-owned) holds the
    conflict policy across both session kinds and the app's own kinds; a session
    service only ever names session kinds through this port.
    """

    def ensure_can_start(self, kind: str, *, resource_id: str | None = None) -> None:
        """Fail-fast: raise ``OperationConflictError`` if an active lease
        conflicts with ``kind`` (called before the handle is opened). The error
        carries the holder for a rejection against a specific hardware lease.

        ``resource_id`` scopes the conflict for resource-keyed kinds: two device
        mutations conflict only when they target the *same* device, so different
        devices can be set up concurrently. Global kinds (run / workflow / SoC)
        ignore it and stay mutually exclusive regardless."""
        ...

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
        """Add a lease with captured frontend origin and a nonblank human note."""
        ...

    def release(self, token: int) -> None:
        """Free the lease held by ``token`` on the terminal path."""
        ...

    def is_device_mutating(self, name: str) -> bool:
        """True while a device-mutation lease (connect/disconnect/setup) for
        ``name`` is active — guards a snapshot read against a racing mutation."""
        ...


class OwnerScheduler(Protocol):
    """Thread-safe marshal onto the single State-owner loop.

    ``post`` is fire-and-forget. ``call`` blocks a foreign thread until the owner
    executes the callback and returns its result; calling ``call`` from the owner
    thread is a programming error because it would deadlock a queued adapter.
    Implementations must preserve callback order for calls made by one producer.
    """

    def is_owner_thread(self) -> bool:
        """Return whether the caller is the State-owner thread."""
        ...

    def post(self, callback: Callable[[], None]) -> None:
        """Enqueue ``callback`` for execution on the owner thread."""
        ...

    def call(self, callback: Callable[[], _T]) -> _T:
        """Run ``callback`` on the owner thread and return its result."""
        ...


class BackgroundAdmissionClosedError(RuntimeError):
    """Submission was rejected because the executor's admission is terminally closed.

    No worker or terminal delivery is scheduled for this submission. Already
    accepted work still belongs to the executor and must be drained separately.
    """


type BackgroundError = Exception | KeyboardInterrupt
"""Worker failures delivered unchanged to an executor callback on its owner thread."""


class BackgroundExecutor(Protocol):
    """Off-main execution seam a session service depends on. The app injects its
    runtime-specific executor; the session service never constructs one.

    ``submit`` runs ``work`` off-main, delivering its result to ``on_done`` or
    its Exception or KeyboardInterrupt unchanged to ``on_error`` on the owner
    thread. SystemExit and GeneratorExit are not delivered. ``run_in_pool`` picks the
    shared pool vs a dedicated thread.  All ambient scopes must be built into
    ``work`` by the caller before this call (ADR-0066). Once the concrete executor
    closes admission, submit raises BackgroundAdmissionClosedError synchronously,
    without scheduling work or callbacks. Lifecycle APIs stay on the concrete
    executor; callers of this port do not own admission state.
    """

    def submit(
        self,
        work: Callable[[], Any],
        *,
        run_in_pool: bool,
        on_done: Callable[[Any], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None: ...


class ProgressHub(Protocol):
    """Per-operation progress seam a session service depends on. The app injects
    its concrete ``ProgressService``.

    ``make_factory`` mints the per-operation pbar factory (the op policy's work
    thunk feeds it to ``progress_ambient``); ``discard_operation`` drops the
    operation's progress container at the terminal path.
    """

    def make_factory(self, operation_id: int, owner_id: str) -> Callable[..., Any]: ...
    def discard_operation(self, operation_id: int) -> None: ...


class ProgressEventKind(Enum):
    """The three things a worker progress bar tells the main thread."""

    CREATE = "create"  # a new bar appears (main thread stamps its start_time)
    UPDATE = "update"  # an existing bar advances / relabels
    CLOSE = "close"  # a bar leaves (leave=False bars only)


@dataclass(frozen=True)
class ProgressEvent:
    """One cross-thread progress notification.

    ``operation_id`` selects the owning progress container; ``handle_id`` selects
    a bar within it. The worker never picks a container — it emits these and the
    consumer (main thread) routes by these ids, so a bar created under one
    operation can never update under another.
    """

    operation_id: int
    handle_id: int
    kind: ProgressEventKind
    label: str = ""
    total: ProgressTotal = None  # carried on CREATE and UPDATE (total may change)
    n: ProgressValue = 0  # meaningful on UPDATE


@runtime_checkable
class ProgressTransport(Protocol):
    """Carries progress events from worker threads to a main-thread consumer.

    The whole point of this port is to own the *cross-thread marshal* so the
    consumer (``ProgressService``) stays Qt-free and lock-free. Contract:

    - ``emit`` is thread-safe (called from any worker QThread, fire-and-forget).
    - the receiver registered via ``set_receiver`` is invoked on the *consumer's*
      thread (the main thread) — never on the worker thread.

    The Qt implementation (``QtProgressTransport``) realises the marshal with a
    queued signal connection; a synchronous in-memory implementation suffices
    for single-threaded tests.
    """

    def emit(self, event: ProgressEvent) -> None: ...

    def set_receiver(self, receiver: Callable[[ProgressEvent], None]) -> None: ...


@runtime_checkable
class DeviceProtocol(Protocol):
    """Structural contract a hardware driver must satisfy to be a GUI device.

    pyright only checks the *shape* (these methods exist with these signatures).
    The semantic invariants an implementer must also honour — and which a bug
    silently violates — are:

    - ``setup`` runs **off the main thread** (via ``BackgroundRunner``), never
      the Qt main thread. It MUST poll ``stop_event`` during any long operation:
      cancellation works by ``stop_event.set()``, and the worker reports
      "cancelled" only if it returns with the event set. A ``setup`` that ignores
      ``stop_event`` makes cancel a no-op (the worker blocks until natural
      completion). ``progress`` may drive a pbar via the ambient pbar factory.
    - ``get_info`` returns a fresh value snapshot. It is called on the worker
      right after ``setup``, by the synchronous idle read path, and by the
      off-main poll path that may refresh current values during setup/ramp. It
      must not mutate device state.
    - ``close`` releases the underlying resource and SHOULD be idempotent: it is
      called on disconnect, and on any rollback where a driver was constructed
      but never became the live registry entry.
    """

    def setup(
        self,
        cfg: Any,
        *,
        progress: bool = True,
        stop_event: threading.Event | None = None,
    ) -> None: ...
    def get_info(self) -> BaseDeviceInfo: ...
    def close(self) -> None: ...


@runtime_checkable
class DriverFactoryPort(Protocol):
    """Constructs a live hardware driver from (type_name, address).

    The driven adapter that touches pyvisa / instrument classes. ``DeviceService``
    depends on this port (injected as ``driver_factory``); the app's default
    implementation is the concrete adapter. Tests inject a fake factory to avoid
    real hardware.
    """

    def __call__(self, type_name: str, address: str) -> DeviceProtocol: ...


@dataclass(frozen=True)
class DeviceMemoryInfo:
    """Identity for explicit memory-only registration through DeviceService.

    type_name identifies the device driver type, name is its session-unique
    identifier, and address is the connection string used by Reconnect. The
    caller decides which identities to remember; this value does not own storage.
    """

    type_name: str
    name: str
    address: str


@runtime_checkable
class ContextReadPort(Protocol):
    """Fixed parameter capture, without file I/O or writable resource handles."""

    def read_context(
        self, *, aliases: Mapping[str, str] | None = None, point: str | None = None
    ) -> DocumentSetCapture:
        """Fix installed global/point documents, storage and authored aliases.

        None selects global; a label must equal the focused point. Other labels
        raise InvalidInputError(point_not_focused) without changing selection.

        aliases optionally maps alias names to temporary concrete components;
        dependent links remain authored and no global state changes. Reads use
        $ for aliases, bare paths for concrete components, with no kind policy
        or same-name fallback. Missing/unbound aliases fail by name on use.
        EMPTY raises FailedPreconditionError(no_context); source faults and
        invalid override identifiers propagate. No I/O or later live reads occur.
        """
        ...


@runtime_checkable
class ProjectContextPort(Protocol):
    """Prepared entry installation, used by ProjectSettingsService.

    Resources owns name/file validation; the session context owner publishes
    entry metadata only after preparing all of the entry's required sources/cache.
    """

    def install_entry(self, entry: ResultEntry) -> EntryInfo:
        """Install a resource-validated entry without selecting a point.

        Return owner entry identity/paths. Preparation failure leaves the prior
        binding installed and propagates its cause; no resource rollback occurs.
        """
        ...


@runtime_checkable
class DeviceRegistryPort(Protocol):
    """Device registry seam a session service depends on.

    Production supplies a session-owned DeviceManager. Tests may inject an
    in-memory registry with the same instance interface (ADR-0066).
    """

    def register_device(self, name: str, device: Any) -> None: ...
    def drop_device(self, name: str, *, ignore_error: bool = False) -> None: ...

    def close_device(self, name: str) -> None:
        """Close and remove one driver; retain registration on failure.

        Registry coordinates identity claims so concurrent close cannot run twice.
        Failure propagates with the device name and original cause.
        """
        ...

    def get_device(self, name: str) -> Any: ...
    def get_all_devices(self) -> dict[str, Any]: ...
    def get_info(self, name: str) -> Any: ...

    def activity_snapshot(self) -> dict[str, DeviceActivity]:
        """Return detached named activity without hardware I/O or operation locks.

        Values are immutable; the returned mapping belongs to the caller.
        Fields/drivers are not observed atomically. End times are monotonic
        seconds, comparable only with this process's monotonic clock. This
        observation must not be used for admission or operation settlement.
        """
        ...
