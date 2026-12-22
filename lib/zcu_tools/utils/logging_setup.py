"""Process-wide session log routing, timestamped log paths, and retention."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import suppress
from datetime import datetime
from pathlib import Path

LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)-7s] %(name)s: %(message)s"
LOG_DATE = "%H:%M:%S"

# Sortable per-session filename stem (lexical order == chronological order), so a
# plain ``sorted()`` of the directory is also a recency ordering for retention.
_SESSION_STAMP = "%Y-%m-%d_%H%M%S"

_DEFAULT_RETAIN = 10

_MANAGED_ATTR = "_zcu_tools_session_logging_managed"
_MANAGED_KIND_ATTR = "_zcu_tools_session_logging_kind"


def session_log_path(
    log_root: Path, group: str, app_name: str, *, suffix: str = ".log"
) -> Path:
    """Build ``<log_root>/logs/<group>/<app_name>/<stamp><suffix>`` for this session.

    ``group`` and ``app_name`` are directory names supplied by the caller.
    ``suffix`` follows the timestamp, e.g. ``"-calls.jsonl"``.
    Create the directory eagerly and propagate creation errors.
    """
    log_dir = log_root / "logs" / group / app_name
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(_SESSION_STAMP)
    return log_dir / f"{stamp}{suffix}"


def purge_old_logs(log_dir: Path, retain: int, *, pattern: str = "*.log") -> None:
    """Try to delete all but the newest ``retain`` files in ``log_dir``.

    Only names matching the glob ``pattern`` count, including a directory, which
    is never deleted. Recency follows name order (newest sorts last). Raise
    ValueError if ``retain`` is less than 1. Skip files whose deletion raises
    OSError, such as files held open on Windows, so retention is best effort.
    """
    if retain < 1:
        raise ValueError(f"retain must be >= 1, got {retain}")
    if not log_dir.is_dir():
        return
    log_files = sorted(log_dir.glob(pattern))
    for stale in log_files[:-retain]:
        # Best-effort purge: on Windows a stale log still held open by another
        # running process cannot be deleted (PermissionError, WinError 32).
        # Skip it so another session can start. A later run can purge it.
        with suppress(OSError):
            stale.unlink(missing_ok=True)


def _iter_configured_loggers() -> Iterator[logging.Logger]:
    yield logging.getLogger()
    for logger in logging.Logger.manager.loggerDict.values():
        if isinstance(logger, logging.Logger):
            yield logger


def _mark_managed(handler: logging.Handler, kind: str) -> None:
    setattr(handler, _MANAGED_ATTR, True)
    setattr(handler, _MANAGED_KIND_ATTR, kind)


def _remove_managed_handlers(kind: str | None = None) -> None:
    closed: set[int] = set()
    for logger in _iter_configured_loggers():
        for handler in list(logger.handlers):
            if not getattr(handler, _MANAGED_ATTR, False):
                continue
            if kind is not None and getattr(handler, _MANAGED_KIND_ATTR, None) != kind:
                continue
            logger.removeHandler(handler)
            ident = id(handler)
            if ident not in closed:
                handler.close()
                closed.add(ident)


# tolerated: Runtime and MCP inject paths/namespaces directly; handler enablement, override and retention have no shared caller-owned options record.
def setup_session_logging(  # noqa: PLR0913
    *,
    app_name: str,
    log_root: Path,
    group: str,
    debug_namespaces: tuple[str, ...],
    to_file: bool = True,
    log_file: Path | None = None,
    retain: int = _DEFAULT_RETAIN,
) -> Path | None:
    """Configure process-wide session logging and replace prior managed handlers.

    The default file is timestamped under ``<log_root>/logs/<group>/<app_name>/``.
    ``group`` and ``app_name`` name the directories. Before opening the default
    path, try to purge all but the newest ``retain`` existing logs (at least 1).
    An explicit ``log_file`` is used verbatim and skips retention. Open either
    path in mode "w", truncating any existing file. Directory and file
    creation errors propagate.

    Set the root logger to DEBUG. When file logging is enabled, also set every
    logger named in ``debug_namespaces`` to DEBUG. Those levels affect other
    handlers as well.

    For records that reach root, the file writes DEBUG and above from
    ``debug_namespaces`` and their descendants, and WARNING and above from
    other loggers. Pass an empty tuple to log only WARNING and above. Python
    warnings are routed through logging. Stderr always writes WARNING and above.
    Return the chosen file path, or ``None`` when ``to_file`` is False.
    """
    _remove_managed_handlers()

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(logging.WARNING)
    stderr_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE))
    _mark_managed(stderr_handler, "stderr")
    root.addHandler(stderr_handler)
    logging.captureWarnings(True)

    if not to_file:
        return None

    if log_file is not None:
        target = log_file
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        target = session_log_path(log_root, group, app_name)
        purge_old_logs(target.parent, retain)

    debug_prefixes = tuple(f"{name}." for name in debug_namespaces)

    def include_record(record: logging.LogRecord) -> bool:
        return (
            record.levelno >= logging.WARNING
            or record.name in debug_namespaces
            or record.name.startswith(debug_prefixes)
        )

    file_handler = logging.FileHandler(target, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.addFilter(include_record)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE))
    _mark_managed(file_handler, "file")

    for name in debug_namespaces:
        logging.getLogger(name).setLevel(logging.DEBUG)
    root.addHandler(file_handler)

    print(f"[{app_name}] Logging DEBUG output to: {target}", file=sys.stderr)
    return target


__all__ = [
    "LOG_FORMAT",
    "LOG_DATE",
    "session_log_path",
    "purge_old_logs",
    "setup_session_logging",
]
