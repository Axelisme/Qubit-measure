"""Shared process runtime for standalone GUI apps.

The runtime owns process-level mechanics shared by GUI entry points:
logging, rendering initialization, QApplication setup, remote-control socket
start/stop, and exit-code handling. App modules provide only their fixed
runtime contract plus app-specific assembly/lifecycle behavior.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol, TextIO

from zcu_tools.gui.remote.rpc_endpoint import ControlOptions
from zcu_tools.utils.logging_setup import setup_session_logging

if TYPE_CHECKING:
    from qtpy.QtWidgets import QApplication

    from zcu_tools.gui.lifetime import LifetimeScope


# Every status request hands work between threads several times. While a worker runs pure
# Python, such as compiling an RB program, each handoff waits this long for its turn;
# CPython's default of 5 ms adds up to about 0.3 s per request.
_THREAD_SWITCH_INTERVAL_S = 0.0005


@dataclass(frozen=True)
class GuiRuntimeSpec:
    """Fixed startup settings for a GUI app.

    app_name labels the session log; app_slug identifies the app to clients.
    default_control_port is the preferred TCP port, or None for local-only apps.
    logging_group selects the log directory group; logging_extra_namespaces
    adds fixed DEBUG namespaces alongside ``zcu_tools.gui`` in the session log.
    """

    app_name: str
    app_slug: str
    default_control_port: int | None = None
    logging_group: str = "gui"
    logging_extra_namespaces: tuple[str, ...] = ()


@dataclass(frozen=True)
class GuiLaunchOptions:
    """Launch-time process options supplied by the CLI edge."""

    log_root: Path
    to_file: bool = True
    log_file: Path | None = None
    control_port: int | None = None
    control_token: str | None = None
    control_allow_external: bool = False
    no_control: bool = False


class ExitWatchdog(Protocol):
    """Faulthandler-compatible watchdog retaining its output until process exit."""

    def dump_traceback_later(
        self, timeout: float, *, file: TextIO, exit: bool = False
    ) -> None:
        """Schedule one all-thread dump, keeping file referenced until finalization."""
        ...


class GuiExitDiagnostics:
    """Append a post-teardown watchdog header and delayed stacks to the GUI log.

    log_file is the GUI log path, or None to use stderr. timeout is positive
    seconds. watchdog defaults to the process-global faulthandler and retains
    the separately opened output until process finalization. Do not close that
    output or install another delayed dump while exit diagnostics are active.
    Diagnostic I/O failures are logged without changing the GUI exit result.
    """

    def __init__(
        self,
        log_file: Path | None,
        *,
        timeout: float = 5,
        watchdog: ExitWatchdog = faulthandler,
    ) -> None:
        if timeout <= 0:
            raise ValueError("exit diagnostic timeout must be positive")
        self._log_file = log_file
        self._timeout = timeout
        self._watchdog = watchdog
        self._armed = False

    def arm(self) -> None:
        """Arm once, leaving the watchdog active through interpreter teardown.

        threading._shutdown runs before atexit, then module/GC finalization may
        block in object destructors. Do not cancel at atexit. CPython's
        faulthandler retains the file object until its own finalization, so the
        independent append fd survives logging.shutdown closing its handlers.
        """
        if self._armed:
            return
        output = sys.stderr
        try:
            if self._log_file is not None:
                output = self._log_file.open("a", encoding="utf-8")
            output.write(
                "\n=== GUI exit watchdog armed; Python stacks follow if still "
                f"running after {self._timeout:g} seconds ===\n"
            )
            output.flush()
            self._watchdog.dump_traceback_later(self._timeout, file=output, exit=False)
        except (OSError, ValueError, RuntimeError):
            if output is not sys.stderr:
                output.close()
            logging.getLogger(__name__).warning(
                "Could not arm GUI exit-stack watchdog", exc_info=True
            )
            return
        self._armed = True


class GuiWindow(Protocol):
    def show(self) -> None: ...


class ControlAdapter(Protocol):
    def start(self) -> int: ...

    def stop(self) -> None: ...


@dataclass
class GuiAssembly:
    """Objects the runtime needs after app-specific assembly.

    exit_without_finalizers is an optional nonblocking owner-thread query. Return
    True only when the app has accepted shutdown with live work that must not
    be joined during finalization. The standalone runtime then flushes logging
    and exits the process instead of returning to the launcher.
    """

    controller: object
    window: GuiWindow
    control_adapter: ControlAdapter | None = None
    exit_without_finalizers: Callable[[], bool] | None = None


class GuiRuntimeBehavior(ABC):
    """App-specific behavior behind the shared runtime interface."""

    spec: ClassVar[GuiRuntimeSpec]

    @abstractmethod
    def assemble(self, control: ControlOptions | None) -> GuiAssembly:
        """Build controller/window and optionally the app-local control adapter."""
        raise NotImplementedError

    def before_show(self, assembly: GuiAssembly) -> None:
        """Run app-specific setup after assembly and before the window is shown."""
        del assembly

    def after_show(self, assembly: GuiAssembly) -> None:
        """Run app-specific setup after the window is shown and control is started."""
        del assembly

    def close(self, assembly: GuiAssembly | None) -> None:
        """Release app-owned resources after drain, including failed startup."""
        del assembly


def build_control_options(
    spec: GuiRuntimeSpec, options: GuiLaunchOptions
) -> ControlOptions | None:
    """Combine an app's preferred port with the requested launch settings.

    Return None when the app is local-only or options.no_control is set.
    Raise ValueError if a local-only app receives a port override, a token,
    or a request to allow external connections.
    """
    if spec.default_control_port is None:
        if (
            options.control_port is not None
            or options.control_token is not None
            or options.control_allow_external
        ):
            raise ValueError(f"{spec.app_name} does not support remote control")
        return None
    if options.no_control:
        return None
    return ControlOptions(
        port=(
            spec.default_control_port
            if options.control_port is None
            else options.control_port
        ),
        token=options.control_token,
        allow_external=options.control_allow_external,
        allow_port_fallback=options.control_port is None,
        app_slug=spec.app_slug,
    )


def launch_gui_runtime(
    spec: GuiRuntimeSpec,
    options: GuiLaunchOptions,
    *,
    behavior_factory: Callable[[], GuiRuntimeBehavior],
    logging_namespaces: tuple[str, ...],
) -> int:
    """Configure process policy, instantiate behavior, and return its exit code.

    spec declares the app's fixed process requirements; options supplies CLI
    settings. logging_namespaces comes from the caller's lab description and is
    appended to spec.logging_extra_namespaces without mutating the spec.
    behavior_factory takes no arguments; bind the behavior's explicit constructor
    parameters with functools.partial at the composition root. Logging is set up
    before invoking it so catalog registration and construction failures reach
    the session log. Logging, construction and runtime failures propagate.
    Shortens the interpreter's thread switch interval for the whole process, so
    the window and remote clients stay responsive while a worker computes.
    """
    sys.setswitchinterval(_THREAD_SWITCH_INTERVAL_S)
    log_file = setup_session_logging(
        app_name=spec.app_name,
        log_root=options.log_root,
        group=spec.logging_group,
        debug_namespaces=(
            "zcu_tools.gui",
            *spec.logging_extra_namespaces,
            *logging_namespaces,
        ),
        to_file=options.to_file,
        log_file=options.log_file,
    )
    control = build_control_options(spec, options)
    behavior = behavior_factory()
    return run_gui_runtime(
        behavior, control, exit_diagnostics=GuiExitDiagnostics(log_file)
    )


def run_gui_runtime(
    behavior: GuiRuntimeBehavior,
    control: ControlOptions | None,
    *,
    exit_diagnostics: GuiExitDiagnostics | None = None,
) -> int:
    """Run behavior on Qt, then log live threads after app-owned resources close.

    Rendering initialization applies the shared Matplotlib style to process-wide
    rcParams before assembling the app. Authors can override it with native
    Matplotlib arguments or style contexts after initialization.
    exit_diagnostics optionally arms a process-exit watchdog after close;
    None records only the thread summary. The launcher supplies diagnostics
    using the resolved GUI log path. Quit callbacks are disconnected after
    behavior.close, including failure paths. Plotting stays in shutdown mode
    after quit to protect canvas destructors during process finalization.
    If the assembly requests exit_without_finalizers after the event loop and
    close complete, flush logging and exit with the event-loop code without
    destroying the window; abandoned work may still be using Qt. On other
    exits, destroy any remaining window while QApplication is alive, but only
    after app close and scope close both succeed. If close fails, leave the
    window with the app for retry. Preserve a startup or teardown exception.
    """
    from zcu_tools.gui.lifetime import LifetimeScope

    app = _get_or_create_qapplication()
    scope = LifetimeScope()
    assembly = None
    shutdown_complete = False
    with ExitStack() as window_lifetime:
        try:
            _initialize_rendering(app, scope)
            assembly = behavior.assemble(control)
            window = assembly.window
            window_lifetime.push(
                lambda _kind, error, _trace: (
                    _destroy_gui_window(window, error) if shutdown_complete else None
                )
            )
            _validate_control_assembly(control, assembly)
            behavior.before_show(assembly)
            assembly.window.show()

            if assembly.control_adapter is not None:
                if not _start_control_adapter(
                    behavior.spec, control, assembly.control_adapter
                ):
                    return 1
                # stop() unsubscribes app-side listeners synchronously, so keep it on the
                # Qt main thread; aboutToQuit is emitted there.
                scope.connect(app.aboutToQuit, assembly.control_adapter.stop)

            behavior.after_show(assembly)
            exit_code = int(app.exec())
            force_exit = assembly.exit_without_finalizers
        finally:
            # Runs after admission/drain on success and on every startup failure.
            # A close failure retains the original exception as its context.
            try:
                behavior.close(assembly)
            finally:
                scope.close()
            shutdown_complete = True
            threads = "; ".join(
                f"name={thread.name!r} daemon={thread.daemon} ident={thread.ident}"
                for thread in threading.enumerate()
            )
            logging.getLogger(__name__).info(
                "GUI teardown complete; live Python threads: %s", threads
            )
            if exit_diagnostics is not None:
                exit_diagnostics.arm()

        if force_exit is not None and force_exit():
            window_lifetime.pop_all()
            logging.shutdown()
            os._exit(exit_code)
        return exit_code


def _destroy_gui_window(window: GuiWindow, during: BaseException | None) -> None:
    """Delete a real Qt window synchronously, preserving any runtime failure."""
    from PyQt6 import sip
    from qtpy.QtWidgets import QWidget

    try:
        if isinstance(window, QWidget) and not sip.isdeleted(window):
            # The event loop has stopped; deleteLater may not be delivered.
            sip.delete(window)
    except Exception as error:
        if during is None:
            raise
        during.add_note(f"Could not destroy the GUI window: {error}")


def _validate_control_assembly(
    control: ControlOptions | None, assembly: GuiAssembly
) -> None:
    if control is None and assembly.control_adapter is not None:
        raise RuntimeError("control adapter was built while control is disabled")
    if control is not None and assembly.control_adapter is None:
        raise RuntimeError("control options were provided but no adapter was built")


def _start_control_adapter(
    spec: GuiRuntimeSpec, control: ControlOptions | None, adapter: ControlAdapter
) -> bool:
    try:
        adapter.start()
    except RuntimeError as exc:
        port = getattr(control, "port", "?")
        print(
            f"\nERROR: cannot open control socket for {spec.app_name!r} on port {port}.\n"
            f"  {exc}\n\n"
            f"  That port is pinned and already in use.\n"
            f"  Pass a different --control-port <N>, omit it to auto-pick a\n"
            f"  free port, or --no-control to disable the remote-control socket.\n",
            file=sys.stderr,
        )
        return False
    return True


def _initialize_rendering(app: QApplication, scope: LifetimeScope) -> None:
    from matplotlib import style

    from zcu_tools.gui.plotting import (
        ensure_host,
        install_mathtext_lock,
        prewarm_mathtext,
        set_shutting_down,
    )
    from zcu_tools.plotting import DEFAULT_STYLE

    style.use(DEFAULT_STYLE)
    ensure_host()
    scope.connect(app.aboutToQuit, lambda: set_shutting_down(value=True))
    install_mathtext_lock()
    prewarm_mathtext()


def _get_or_create_qapplication() -> QApplication:
    from qtpy.QtWidgets import QApplication

    from zcu_tools.gui.widgets.selectable_text import install_selectable_message_boxes

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    if not isinstance(app, QApplication):
        raise RuntimeError("existing Qt application is not a QApplication")
    # Process-wide Qt behavior shared by every launcher that runs on this runtime.
    install_selectable_message_boxes(app)
    return app


__all__ = [
    "ControlAdapter",
    "ExitWatchdog",
    "GuiExitDiagnostics",
    "GuiAssembly",
    "GuiLaunchOptions",
    "GuiRuntimeBehavior",
    "GuiRuntimeSpec",
    "GuiWindow",
    "build_control_options",
    "launch_gui_runtime",
    "run_gui_runtime",
]
