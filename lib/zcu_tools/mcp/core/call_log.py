"""Per-session JSONL call-log for the MCP tool layer (Phase 166).

Each top-level MCP tool invocation is recorded as one JSON line:
  {ts, tool, input, output, status, duration_ms}      # success
  {ts, tool, input, output:null, status, error, duration_ms}  # error

Design decisions:
- Lazy file open: the log file is only created on the first write, so
  importing this module (and even calling wrap_handler) has zero I/O side
  effects during testing or in processes that never invoke a wrapped tool.
- Path convention mirrors logging_setup.session_log_path:
  <repo_root>/logs/mcp/measure/<timestamp>-calls.jsonl
  Keeps all measure MCP logs co-located for easy inspection.
- Env kill-switch: ZCU_MCP_CALL_LOG=0|false|no disables all writes so unit
  tests and CI can opt out with zero overhead.
- Never raises: every write is guarded by try/except so a log failure never
  breaks a tool call. Internal errors are written to stderr at most once.
- Calls may finish on different threads, so opening and writing share one lock.
- Flush per line: each JSON line is flushed immediately so a crash never
  loses the last entry. The process owns the sink and closes it at normal exit.
- Field truncation at 8 KiB: large inputs/outputs (e.g. screenshots as
  base64) are truncated rather than written in full; they are only a hint.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
from collections.abc import Callable, Collection
from contextlib import ExitStack, suppress
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any, TextIO

from zcu_tools.mcp.core.reply import DeferredReply, ToolReply

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TRUNCATE_BYTES = 8192
_DEFAULT_RETAIN = 10
_SESSION_STAMP = "%Y-%m-%d_%H%M%S"

# Resolved once at import time — same parent-chain logic as server.py comments:
# call_log.py -> core -> mcp -> zcu_tools -> lib -> repo root (parents[4]).
_REPO_ROOT: Path = Path(__file__).resolve().parents[4]

# ---------------------------------------------------------------------------
# Kill-switch: ZCU_MCP_CALL_LOG=0|false|no  →  entire module is no-op.
# ---------------------------------------------------------------------------


def _logging_enabled() -> bool:
    raw = os.environ.get("ZCU_MCP_CALL_LOG", "").strip().lower()
    return raw not in {"0", "false", "no"}


# ---------------------------------------------------------------------------
# Lazy file handle (module-level singleton for the lifetime of the process)
# ---------------------------------------------------------------------------

_log_lock = Lock()
_log_file: TextIO | None = None
_open_attempted: bool = False
_internal_error_reported: bool = False


def _log_path() -> Path:
    """Build the per-session call-log path under <repo>/logs/mcp/measure/."""
    log_dir = _REPO_ROOT / "logs" / "mcp" / "measure"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(_SESSION_STAMP)
    return log_dir / f"{stamp}-calls.jsonl"


def _purge_old_call_logs(log_dir: Path, retain: int) -> None:
    """Delete all but the newest ``retain`` ``*-calls.jsonl`` files in log_dir.

    Uses the same sortable-timestamp convention as purge_old_logs in
    logging_setup.py, but targets ``*-calls.jsonl`` instead of ``*.log``
    so the two purge functions remain independent.
    """
    if not log_dir.is_dir():
        return
    files = sorted(log_dir.glob("*-calls.jsonl"))
    for stale in files[:-retain]:
        with suppress(OSError):  # Best-effort; skip locked files on Windows
            stale.unlink(missing_ok=True)


def _get_log_file() -> TextIO | None:
    """Return the open log file, opening it lazily on first call.

    Returns None if the kill-switch is active or if opening failed.
    """
    global _log_file, _open_attempted, _internal_error_reported

    if _open_attempted:
        return _log_file
    _open_attempted = True

    if not _logging_enabled():
        return None

    try:
        path = _log_path()
        _purge_old_call_logs(path.parent, _DEFAULT_RETAIN)
        with ExitStack() as resources:
            _log_file = resources.enter_context(open(path, "w", encoding="utf-8"))
            # Transfer this sink to process exit, independent of module reloads.
            atexit.register(resources.pop_all().close)
    # tolerated: Any log setup failure must leave tool execution available without a log file.
    except Exception as exc:  # noqa: BLE001
        if not _internal_error_reported:
            _internal_error_reported = True
            print(
                f"[call_log] Failed to open call log: {exc}",
                file=sys.stderr,
            )
        _log_file = None

    return _log_file


# ---------------------------------------------------------------------------
# JSON serialization helpers
# ---------------------------------------------------------------------------


def _safe_dumps(obj: Any) -> str:
    """Serialize ``obj`` to a JSON string, falling back to repr on failure."""
    try:
        return json.dumps(obj, default=str)
    # tolerated: Handler objects can raise arbitrary exceptions in __str__; still try repr for the log.
    except Exception:  # noqa: BLE001
        try:
            return repr(obj)
        # tolerated: Handler objects can also raise arbitrary exceptions in __repr__; keep logging best-effort.
        except Exception:  # noqa: BLE001
            return "<unrepresentable>"


def _truncate_if_needed(serialized: str) -> str:
    """Truncate ``serialized`` to _TRUNCATE_BYTES with an ellipsis marker.

    The marker includes the original byte count so readers know how much was
    dropped without needing the original value.
    """
    encoded = serialized.encode("utf-8")
    if len(encoded) <= _TRUNCATE_BYTES:
        return serialized
    n_bytes = len(encoded)
    truncated = encoded[:_TRUNCATE_BYTES].decode("utf-8", errors="replace")
    return truncated + f"…<truncated {n_bytes} bytes>"


def _serialize_field(obj: Any) -> Any:
    """Return a JSON-safe value for one log field, truncated if >8 KiB.

    The field is serialized to a string first (to measure bytes), then
    parsed back to a native type so the JSONL line stores structured JSON
    rather than a doubly-encoded string.  Falls back to the truncated string
    if round-trip parse fails.
    """
    raw = _safe_dumps(obj)
    truncated = _truncate_if_needed(raw)
    try:
        return json.loads(truncated)
    except json.JSONDecodeError:
        # truncated string may not be valid JSON after mid-character cut —
        # store it as a plain string rather than crashing.
        return truncated


# ---------------------------------------------------------------------------
# Log write
# ---------------------------------------------------------------------------


def _write_entry(entry: dict[str, Any]) -> None:
    """Write one JSON line to the call log.  Never raises."""
    global _internal_error_reported
    try:
        with _log_lock:
            fh = _get_log_file()
            if fh is None:
                return
            line = json.dumps(entry, default=str) + "\n"
            fh.write(line)
            fh.flush()
    # tolerated: Serialization or log I/O failures must not replace a tool result or exception.
    except Exception as exc:  # noqa: BLE001
        with _log_lock:
            first = not _internal_error_reported
            _internal_error_reported = True
        if first:
            print(f"[call_log] Write failed: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

HandlerFn = Callable[[dict[str, Any]], Any]


def wrap_handler(
    name: str, handler: HandlerFn, *, redact_inputs: Collection[str] = ()
) -> HandlerFn:
    """Return a new handler that logs each invocation then delegates to ``handler``.

    The wrapper is transparent: it accepts the same arguments and returns (or
    re-raises) exactly what the original handler would.  The only side effect
    is writing one JSONL line per call.  A DeferredReply is logged once, when it
    finishes, with the time since the call began.

    ``name`` is the MCP tool name used as the ``tool`` field in the log entry.
    ``redact_inputs`` hides secret top-level fields only in the log, not from the handler.
    """

    def _wrapped(arguments: dict[str, Any]) -> Any:
        ts = datetime.now().isoformat()
        t_start = datetime.now().timestamp()
        logged_input = (
            {
                key: "<REDACTED>" if key in redact_inputs else value
                for key, value in arguments.items()
            }
            if redact_inputs
            else arguments
        )

        def elapsed_ms() -> float:
            return round((datetime.now().timestamp() - t_start) * 1000, 3)

        def logged(run: Callable[[], Any]) -> Any:
            try:
                result = run()
            except Exception as exc:
                duration_ms = elapsed_ms()
                error_text = str(exc)
                reason = getattr(exc, "reason", None)
                if reason:
                    error_text = f"{error_text} [reason={reason}]"
                # Logging must not replace the handler's exception.
                with suppress(Exception):
                    _write_entry(
                        {
                            "ts": ts,
                            "tool": name,
                            "input": _serialize_field(logged_input),
                            "output": None,
                            "status": "error",
                            "error": _truncate_if_needed(error_text),
                            "duration_ms": duration_ms,
                        }
                    )
                raise  # re-raise original exception unchanged

            if isinstance(result, DeferredReply):
                return DeferredReply(partial(logged, result.finish))
            duration_ms = elapsed_ms()
            with suppress(Exception):  # Logging must not replace the handler's result
                _write_entry(
                    {
                        "ts": ts,
                        "tool": name,
                        "input": _serialize_field(logged_input),
                        "output": _serialize_field(
                            result.data if isinstance(result, ToolReply) else result
                        ),
                        "status": "success",
                        "duration_ms": duration_ms,
                    }
                )
            return result

        return logged(partial(handler, arguments))

    return _wrapped


__all__ = ["wrap_handler"]
