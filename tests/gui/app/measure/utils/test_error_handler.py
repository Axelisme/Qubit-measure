"""Tests for install_global_exception_hook.

Validates that sys.excepthook and threading.excepthook are replaced correctly,
KeyboardInterrupt is passed through without showing a dialog, and ordinary
exceptions trigger the injected presenter.

Tests that install hooks over the process hooks reset both to the built-ins
afterward. Tests that seed their own hooks use scoped monkeypatching. Neither
leaves a hook chain behind during Qt teardown.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from zcu_tools.utils.logging_setup import setup_session_logging

from tests._session_logging import isolated_session_logging


def _restore_hooks() -> None:
    """Unconditionally reset both hooks to the Python built-ins."""
    sys.excepthook = sys.__excepthook__
    threading.excepthook = threading.__excepthook__


def test_install_replaces_sys_excepthook(qapp):
    from zcu_tools.gui.app.measure.utils.error_handler import (
        install_global_exception_hook,
    )

    try:
        install_global_exception_hook(MagicMock())
        assert sys.excepthook is not sys.__excepthook__
    finally:
        _restore_hooks()


def test_install_replaces_threading_excepthook(qapp):
    from zcu_tools.gui.app.measure.utils.error_handler import (
        install_global_exception_hook,
    )

    try:
        install_global_exception_hook(MagicMock())
        assert threading.excepthook is not threading.__excepthook__
    finally:
        _restore_hooks()


def test_keyboard_interrupt_bypasses_dialog(qapp):
    from zcu_tools.gui.app.measure.utils.error_handler import (
        install_global_exception_hook,
    )

    # Reset first so install() wraps exactly one layer.
    _restore_hooks()
    try:
        # Inject a recording presenter instead of patching the private symbol.
        mock_show = MagicMock()
        install_global_exception_hook(show_dialog=mock_show)
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
        mock_show.assert_not_called()
    finally:
        _restore_hooks()


def test_ordinary_exception_calls_show_dialog(qapp):
    from zcu_tools.gui.app.measure.utils.error_handler import (
        install_global_exception_hook,
    )

    _restore_hooks()
    try:
        mock_show = MagicMock()
        install_global_exception_hook(show_dialog=mock_show)
        exc_type = ValueError
        exc_val = ValueError("boom")
        sys.excepthook(exc_type, exc_val, None)
        mock_show.assert_called_once_with(exc_type, exc_val, None)
    finally:
        _restore_hooks()


def test_main_thread_exception_reaches_log_and_presenter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zcu_tools.gui.app.measure.utils.error_handler import (
        install_global_exception_hook,
    )

    with isolated_session_logging("zcu_tools.gui"), monkeypatch.context() as hooks:
        target = setup_session_logging(
            app_name="measure",
            log_root=tmp_path,
            group="gui",
            debug_namespaces=("zcu_tools.gui",),
        )
        assert target is not None
        presenter = MagicMock()
        previous_hook = MagicMock()
        hooks.setattr(sys, "excepthook", previous_hook)
        hooks.setattr(threading, "excepthook", threading.__excepthook__)
        install_global_exception_hook(presenter)

        try:
            raise ValueError("unhandled main-thread marker")
        except ValueError as error:
            args = (type(error), error, error.__traceback__)
        sys.excepthook(*args)

        presenter.assert_called_once_with(*args)
        previous_hook.assert_called_once_with(*args)
        contents = target.read_text(encoding="utf-8")
        assert "[ERROR" in contents
        assert "Traceback (most recent call last):" in contents
        assert "ValueError: unhandled main-thread marker" in contents


def test_thread_keyboard_interrupt_bypasses_log(qapp):
    from zcu_tools.gui.app.measure.utils.error_handler import (
        install_global_exception_hook,
    )

    _restore_hooks()
    try:
        install_global_exception_hook(MagicMock())
        with patch("zcu_tools.gui.app.measure.utils.error_handler.logger") as mock_log:
            args = threading.ExceptHookArgs(
                [KeyboardInterrupt, KeyboardInterrupt(), None, None]
            )
            threading.excepthook(args)
            mock_log.error.assert_not_called()
    finally:
        _restore_hooks()


def test_thread_ordinary_exception_logs_error(qapp):
    from zcu_tools.gui.app.measure.utils.error_handler import (
        install_global_exception_hook,
    )

    _restore_hooks()
    try:
        install_global_exception_hook(MagicMock())
        with patch("zcu_tools.gui.app.measure.utils.error_handler.logger") as mock_log:
            exc_type = RuntimeError
            exc_val = RuntimeError("thread boom")
            exc_tb = MagicMock()  # fake traceback — avoids actual exception raising

            args = threading.ExceptHookArgs([exc_type, exc_val, exc_tb, None])
            threading.excepthook(args)
            mock_log.error.assert_called_once()
    finally:
        _restore_hooks()
