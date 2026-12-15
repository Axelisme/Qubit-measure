from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from zcu_tools.gui.session.events import ConnectionFinishedPayload, SocChangedPayload
from zcu_tools.gui.session.operation_handles import OperationOutcome
from zcu_tools.gui.session.operation_runner import (
    BgResult,
    ExclusionRequest,
    OperationSpec,
    SettleFn,
)
from zcu_tools.gui.session.ports import BackgroundError, OperationKind
from zcu_tools.gui.session.types import SocCfgHandle, SocHandle

if TYPE_CHECKING:
    from zcu_tools.gui.event_bus import BaseEventBus
    from zcu_tools.gui.session.operation_runner import OperationRunner
    from zcu_tools.gui.session.state import SessionState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed requests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConnectRemoteRequest:
    """Remote endpoint: ip is the board host/address, port its TCP service port."""

    ip: str
    port: int


ConnectRequest = ConnectRemoteRequest


# ---------------------------------------------------------------------------
# Typed expected failures
# ---------------------------------------------------------------------------


class SoCConnectionError(RuntimeError):
    """Expected failure: SoC connection attempt rejected by user environment."""


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class SoCConnectionService:
    """Owns the published SoC and its connect lifecycle (ADR-0064).

    Async terminal outcomes are published as typed EventBus facts on the owner
    thread. Remote connects run via the injected executor. Every published board
    belongs to this service: after a board is replaced or uninstalled, its
    release runs once on the owner thread. Boards connected here release through
    release_soc_proxy; installed boards release through the caller's callback.
    """

    def __init__(
        self,
        state: SessionState,
        bus: BaseEventBus,
        runner: OperationRunner,
    ) -> None:
        self._state = state
        self._bus = bus
        # The runner owns exclusion and handles for both inline and async work.
        # Connect has no cancellation point, so every spec uses cancel_hook=None.
        self._runner = runner
        self._connected_request: ConnectRequest | None = None
        # Release for the published board; None means nothing to release.
        self._release: Callable[[], None] | None = None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def has_soc(self) -> bool:
        return self._state.session_env.soc is not None

    def get_soccfg(self) -> SocCfgHandle | None:
        return self._state.session_env.soccfg

    def install_soc(
        self,
        soc: SocHandle,
        soccfg: SocCfgHandle,
        *,
        release: Callable[[], None] | None = None,
    ) -> None:
        """Publish a constructed board and its QICK configuration, taking ownership.

        Call on the session owner thread. Replace any installed pair, clear the
        remote endpoint, bump the SoC version and publish SOC_CHANGED. Reject
        Run or connect conflicts through the SOC_CONNECT gate. release is a
        zero-argument callable run once on the owner thread after uninstalling
        the board or replacing it with a different instance. Reinstalling the
        same instance with None keeps its release; a supplied callback replaces
        the old one without running it. For a different board, None means no
        release. Release runs after publication; failures are logged.
        """
        self._replace_soc(
            soc,
            soccfg,
            None if release is None else partial(_release_installed, release),
        )

    def uninstall_soc(self) -> None:
        """Clear the board/configuration and endpoint on the session owner thread.

        Publish SOC_CHANGED with None handles and bump the SoC version, even
        when already empty. Reject Run/connect conflicts. After publication the
        removed board's release runs once, with INFO log lines before and after.
        """
        self._replace_soc(None, None, None)

    def _replace_soc(
        self,
        soc: SocHandle | None,
        soccfg: SocCfgHandle | None,
        release: Callable[[], None] | None,
    ) -> None:
        spec = OperationSpec(
            exclusion=ExclusionRequest(
                kind=OperationKind.SOC_CONNECT,
                owner_id="soc",
                note="replace SoC",
            ),
            owner_id="soc",
            wants_progress=False,
            cancel_hook=None,
        )
        with self._runner.inline(spec):
            self._apply_connection(soc, soccfg, None, release)

    def current_request(self) -> ConnectRemoteRequest | None:
        """Read the last successful remote endpoint on-owner, without network I/O.

        None means no board or a caller-installed board without a remote
        endpoint. This detached value is not a connection preference or a file
        format; failed connects preserve the previous successful endpoint.
        """
        return self._connected_request

    def connected_endpoint(self) -> dict[str, str | int | None]:
        """The last successful remote address, including GUI-initiated connects."""
        if isinstance(self._connected_request, ConnectRemoteRequest):
            return {
                "address": self._connected_request.ip,
                "port": self._connected_request.port,
            }
        return {"address": None, "port": None}

    # ------------------------------------------------------------------
    # Connect (async-shaped API, OperationRunner client)
    # ------------------------------------------------------------------

    @staticmethod
    def _run_connect_work(req: ConnectRequest) -> tuple[SocHandle, SocCfgHandle]:
        """Do the actual SoC connect, returning the (soc, soccfg) handles.

        The single source of truth for "how a connect is performed", shared by the
        async ``start_connect`` (off-main via the runner) and the synchronous
        ``connect_sync`` (on-main via the wire). It does only the connect itself —
        no State writes, no version bump, no event emit (those are the caller's job
        via ``_apply_connection``), so neither caller's threading model leaks in.
        """
        # remote
        try:
            from zcu_tools.qick_remote import make_soc_proxy
        except ImportError as exc:
            raise SoCConnectionError(
                f"Cannot import ZCU client libraries: {exc}. "
                "Use a startup Python environment for offline acquisition."
            ) from exc
        return make_soc_proxy(req.ip, req.port)

    def connect_sync(self, req: ConnectRequest) -> tuple[SocHandle, SocCfgHandle]:
        """Connect synchronously on the calling (Qt main) thread.

        The wire path (``soc.connect``) wants a single blocking call that returns
        the connected SoC directly, with all post-connect side effects applied
        before it returns — so it runs on-main and the IO worker blocks on it. It
        still holds the same SOC_CONNECT exclusion lease as the async path (so the
        wire connect and the GUI's connect button cannot race), minting a token
        purely as the lease handle (no async await: the work runs inline here, not
        on a bg thread). On success it calls the shared ``_apply_connection`` — the
        identical State write and soc version bump as the async path. This low-level
        connection does not provision devices or a simulated environment.
        """
        if type(req) is not ConnectRemoteRequest:
            raise TypeError(f"Unsupported connect request: {type(req).__name__}")

        spec = OperationSpec(
            exclusion=ExclusionRequest(
                kind=OperationKind.SOC_CONNECT,
                owner_id="soc",
                note="connect SoC (remote)",
            ),
            owner_id="soc",
            wants_progress=False,
            cancel_hook=None,
        )
        with self._runner.inline(spec) as lease:
            try:
                soc, soccfg = self._run_connect_work(req)
                self._apply_connection(
                    soc, soccfg, req, partial(_release_connected, soc, req)
                )
            except Exception as exc:
                lease.settle(OperationOutcome.from_exception(exc))
                raise
            return soc, soccfg

    def start_connect(self, req: ConnectRequest) -> int:
        """Start a SoC connect; outcome arrives as ``ConnectionFinishedPayload``.

        Delegates to OperationRunner with cancel_hook=None (connect has no
        cancellation point — §B.3 equivalence with old _ConnectWorker). Returns
        the operation token minted by runner.begin.
        """
        if type(req) is not ConnectRemoteRequest:
            raise TypeError(f"Unsupported connect request: {type(req).__name__}")

        def work(_factory: object) -> tuple[SocHandle, SocCfgHandle]:
            # factory is None (wants_progress=False). Both branches run off-main via
            # the executor and publish one typed completion fact on the owner thread.
            return self._run_connect_work(req)

        def on_terminal(bg: BgResult, settle: SettleFn) -> None:
            # Runs on main thread (bg marshal). _apply_connection writes State and
            # calls version.bump("soc") — main-thread invariant preserved (§B.2).
            if bg.ok:
                soc, soccfg = bg.result
                self._apply_connection(
                    soc, soccfg, req, partial(_release_connected, soc, req)
                )
                settle(OperationOutcome("finished"))
                self._bus.emit(ConnectionFinishedPayload(success=True))
            else:
                assert bg.error is not None
                msg = _format_error(bg.error)
                settle(OperationOutcome.from_exception(bg.error))
                self._bus.emit(
                    ConnectionFinishedPayload(success=False, error_message=msg)
                )

        spec = OperationSpec(
            exclusion=ExclusionRequest(
                kind=OperationKind.SOC_CONNECT,
                owner_id="soc",
                note="connect SoC (remote)",
            ),
            owner_id="soc",
            wants_progress=False,
            cancel_hook=None,
            work=work,
            run_in_pool=False,  # dedicated thread, matching old _ConnectWorker
            on_terminal=on_terminal,
        )

        return self._runner.begin(spec)

    def _apply_connection(
        self,
        soc: SocHandle | None,
        soccfg: SocCfgHandle | None,
        req: ConnectRequest | None,
        release: Callable[[], None] | None,
    ) -> None:
        previous = self._state.session_env.soc
        previous_release = self._release
        new_ctx = dataclasses.replace(self._state.session_env, soc=soc, soccfg=soccfg)
        self._state.set_context(new_ctx)
        self._connected_request = req
        if previous is not soc or release is not None:
            self._release = release
        # soc is its own resource (a run depends on it independently of context);
        # bump it here, on the main thread, where the soc is written. Deliberately
        # NOT bumping ``context``: set_context no longer does so, and a soc connect
        # does not change md/ml — bumping context would spuriously mark md/ml-
        # dependent ops (run / editor.commit / writeback) stale.
        self._state.version.bump("soc")
        if soc is None:
            logger.info("SoC uninstalled")
        elif previous is None:
            logger.info("SoC installed")
        else:
            logger.info("SoC replaced")
        self._bus.emit(SocChangedPayload(soc=soc, soccfg=soccfg))
        # Release after publication so no subscriber still holds the old board.
        if previous_release is not None and previous is not soc:
            previous_release()


def _release_installed(release: Callable[[], None]) -> None:
    """Run an installed board's caller release, logging start and duration.

    A failed release is logged with its traceback and does not stop the
    caller's replacement or GUI teardown; the board is already unpublished.
    """
    logger.info("Releasing installed SoC")
    started = time.monotonic()
    try:
        release()
    except Exception:
        logger.exception("Releasing installed SoC failed")
        return
    elapsed_ms = (time.monotonic() - started) * 1000
    logger.info("Released installed SoC in %.0f ms", elapsed_ms)


def _release_connected(soc: SocHandle, req: ConnectRemoteRequest) -> None:
    """Close a board connection this service created, logging start and duration.

    A failed close is logged with its traceback and does not stop the caller's
    replacement or GUI teardown; the board is already unpublished.
    """
    from zcu_tools.qick_remote import release_soc_proxy

    logger.info("Releasing SoC connection %s:%s", req.ip, req.port)
    started = time.monotonic()
    try:
        release_soc_proxy(soc)
    except Exception:
        logger.exception("Releasing SoC connection %s:%s failed", req.ip, req.port)
        return
    elapsed_ms = (time.monotonic() - started) * 1000
    logger.info(
        "Released SoC connection %s:%s in %.0f ms", req.ip, req.port, elapsed_ms
    )


def _format_error(exc: BackgroundError) -> str:
    """Classify connection exceptions to user-facing prefixes (§B.5).

    Mirrors the old _ConnectWorker.run error classification so MCP / View error
    messages stay stable after the runner migration.
    """
    if isinstance(exc, (ConnectionRefusedError, TimeoutError, OSError)):
        return f"Connection failed: {exc}"
    return f"Connection error: {exc}"
