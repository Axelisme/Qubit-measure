"""Isolate process-global state in tests that configure real session logging."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from unittest.mock import MagicMock


@contextmanager
def isolated_session_logging(*names: str) -> Generator[None]:
    """Restore root handlers, levels for root and named loggers, and warning capture."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    loggers = (root, *(logging.getLogger(name) for name in names))
    levels = {logger: logger.level for logger in loggers}
    with warnings.catch_warnings():
        original_showwarning = warnings.showwarning
        # Detect prior capture even if pytest replaced its warning hook.
        marker = MagicMock()
        warnings.showwarning = marker
        logging.captureWarnings(False)
        previous_capture = warnings.showwarning
        warnings.showwarning = original_showwarning
        try:
            yield
        finally:
            for handler in list(root.handlers):
                if handler not in handlers:
                    root.removeHandler(handler)
                    handler.close()
            for logger, level in levels.items():
                logger.setLevel(level)
            logging.captureWarnings(False)
            if previous_capture is not marker:
                warnings.showwarning = previous_capture
                logging.captureWarnings(True)
