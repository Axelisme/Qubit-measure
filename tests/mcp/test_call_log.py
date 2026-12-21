"""Tests for mcp.core.call_log — Phase 166.

All tests use a temporary directory as the log root and manipulate the module's
internal state directly (via monkeypatching) to keep the tests hermetic.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from textwrap import dedent
from typing import Any

import pytest
from zcu_tools.mcp.core.reply import DeferredReply, PngImage, ToolReply

# ---------------------------------------------------------------------------
# Helpers for resetting the lazy-open module state between tests
# ---------------------------------------------------------------------------


def _reload_call_log(monkeypatch, tmp_path: Path, enabled: bool = True):
    """Reload call_log with a patched _REPO_ROOT pointing to tmp_path.

    Also sets / clears ZCU_MCP_CALL_LOG env var so the kill-switch is
    deterministic, and resets the lazy-open singleton state.
    """
    if enabled:
        monkeypatch.delenv("ZCU_MCP_CALL_LOG", raising=False)
    else:
        monkeypatch.setenv("ZCU_MCP_CALL_LOG", "0")

    # Remove cached module so re-import resets module globals.
    sys.modules.pop("zcu_tools.mcp.core.call_log", None)

    import zcu_tools.mcp.core.call_log as mod

    # Point _REPO_ROOT at tmp_path so log files land there.
    monkeypatch.setattr(mod, "_REPO_ROOT", tmp_path)
    # Reset lazy-open state so the first _get_log_file() call opens a fresh file.
    monkeypatch.setattr(mod, "_log_file", None)
    monkeypatch.setattr(mod, "_open_attempted", False)
    monkeypatch.setattr(mod, "_internal_error_reported", False)

    return mod


def _collect_jsonl_entries(log_dir: Path) -> list[dict[str, Any]]:
    """Parse all *-calls.jsonl files in log_dir and return a flat list of entries."""
    entries: list[dict[str, Any]] = []
    for path in sorted(log_dir.glob("*-calls.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


# tolerated(capability): A real process exit runs atexit cleanup and exposes sink
# closure; an in-process call cannot verify this shutdown boundary.
@pytest.mark.requires_subprocess
@pytest.mark.parametrize("handler_fails", [False, True], ids=["success", "error"])
def test_process_exit_closes_and_flushes_call_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, handler_fails: bool
) -> None:
    """Process-owned logging closes its sink after successful or failing calls."""
    monkeypatch.delenv("ZCU_MCP_CALL_LOG", raising=False)
    log_path = tmp_path / "calls.jsonl"
    script = dedent(
        """\
        import atexit
        import builtins
        import json
        import sys

        opened = []

        def report_closed():
            print(json.dumps({"opened": len(opened),
                              "closed": all(stream.closed for stream in opened)}))

        # Observe after the process owner has run its later-registered cleanup.
        atexit.register(report_closed)

        from zcu_tools.mcp.core.call_log import wrap_handler

        real_open = builtins.open

        def recording_open(path, *args, **kwargs):
            if str(path).endswith("-calls.jsonl"):
                # Delegate real sink I/O to this test's isolated filesystem path.
                stream = real_open(sys.argv[1], *args, **kwargs)
                opened.append(stream)
                return stream
            return real_open(path, *args, **kwargs)

        builtins.open = recording_open

        def handler(arguments):
            if arguments["fail"]:
                raise ValueError("synthetic tool failure")
            return {"value": 42}

        wrapped = wrap_handler("exit_probe", handler)
        try:
            wrapped({"fail": sys.argv[2] == "True"})
        except ValueError:
            pass
        """
    )
    child = subprocess.run(
        [
            sys.executable,
            "-W",
            "always::ResourceWarning",
            "-c",
            script,
            str(log_path),
            str(handler_fails),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == {"opened": 1, "closed": True}
    assert "ResourceWarning" not in child.stderr
    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(entries) == 1
    assert entries[0]["tool"] == "exit_probe"
    assert entries[0]["status"] == ("error" if handler_fails else "success")
    assert entries[0]["output"] == (None if handler_fails else {"value": 42})


def test_success_entry_written(monkeypatch, tmp_path):
    """A successful handler call writes one JSONL entry with expected fields."""
    mod = _reload_call_log(monkeypatch, tmp_path)

    def my_handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return {"value": 42}

    wrapped = mod.wrap_handler("gui_foo", my_handler)
    result = wrapped({"x": 1})

    assert result == {"value": 42}

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    entries = _collect_jsonl_entries(log_dir)
    assert len(entries) == 1

    e = entries[0]
    assert e["tool"] == "gui_foo"
    assert e["status"] == "success"
    assert e["input"] == {"x": 1}
    assert e["output"] == {"value": 42}
    assert isinstance(e["duration_ms"], float | int)
    assert "ts" in e


@pytest.mark.parametrize("fails", [False, True])
def test_deferred_reply_logs_once_with_the_whole_call_time(
    monkeypatch, tmp_path, fails
):
    mod = _reload_call_log(monkeypatch, tmp_path)
    log_dir = tmp_path / "logs" / "mcp" / "measure"
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(mod, "datetime", Clock)

    def finish() -> dict[str, Any]:
        if fails:
            raise ValueError("operation is gone")
        return {"done": True}

    reply = mod.wrap_handler("wait", lambda _: DeferredReply(finish))({"op": 1})
    assert _collect_jsonl_entries(log_dir) == []
    now += timedelta(seconds=90)
    if fails:
        with pytest.raises(ValueError, match="operation is gone"):
            reply.finish()
    else:
        assert reply.finish() == {"done": True}

    (entry,) = _collect_jsonl_entries(log_dir)
    assert entry["input"] == {"op": 1}
    assert entry["duration_ms"] == 90_000
    assert entry["status"] == ("error" if fails else "success")
    assert entry["output"] == (None if fails else {"done": True})


@pytest.mark.parametrize("with_image", [False, True])
def test_typed_reply_is_preserved_and_logs_structured_data_only(
    monkeypatch, with_image
):
    import zcu_tools.mcp.core.call_log as mod

    state_names = ("_log_file", "_open_attempted", "_internal_error_reported")
    original = {name: vars(mod)[name] for name in state_names}
    images = (PngImage(b"binary payload" * 10_000),) if with_image else ()
    expected = ToolReply(
        {"summary": {"frequency": 5.0}, "figure": "/session/fit.png"}, images
    )
    with io.StringIO() as log, monkeypatch.context() as patch:
        patch.delenv("ZCU_MCP_CALL_LOG", raising=False)
        patch.setattr(mod, "_log_file", log)
        patch.setattr(mod, "_open_attempted", True)
        result = mod.wrap_handler("tab_analyze", lambda _: expected)({"tab": "t"})
        assert result is expected
        entries = [json.loads(line) for line in log.getvalue().splitlines()]
        assert len(entries) == 1
        assert entries[0]["output"] == expected.data
        assert entries[0]["status"] == "success"
    assert {name: vars(mod)[name] for name in state_names} == original, (
        "typed reply logging test leaked module state"
    )


def test_redacted_input_is_not_logged_but_reaches_the_handler(monkeypatch, tmp_path):
    mod = _reload_call_log(monkeypatch, tmp_path)
    received: list[str] = []

    def connect(arguments: dict[str, Any]) -> dict[str, Any]:
        received.append(arguments["token"])
        if arguments["token"] == "wrong":
            raise RuntimeError("auth rejected")
        return {"connected": True}

    wrapped = mod.wrap_handler("connect", connect, redact_inputs={"token"})
    assert wrapped({"port": 9000, "token": "test-secret"}) == {"connected": True}
    with pytest.raises(RuntimeError, match="auth rejected"):
        wrapped({"port": 9000, "token": "wrong"})
    assert received == ["test-secret", "wrong"]
    entries = _collect_jsonl_entries(tmp_path / "logs" / "mcp" / "measure")
    assert [entry["input"] for entry in entries] == [
        {"port": 9000, "token": "<REDACTED>"},
        {"port": 9000, "token": "<REDACTED>"},
    ]
    assert entries[0]["status"] == "success"
    assert entries[1]["status"] == "error"


def test_error_entry_written_and_reraises(monkeypatch, tmp_path):
    """A failing handler: error entry is written and the original exception is re-raised."""
    mod = _reload_call_log(monkeypatch, tmp_path)

    class MyError(RuntimeError):
        pass

    def bad_handler(arguments: dict[str, Any]) -> dict[str, Any]:
        raise MyError("something went wrong")

    wrapped = mod.wrap_handler("gui_bar", bad_handler)

    with pytest.raises(MyError, match="something went wrong"):
        wrapped({})

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    entries = _collect_jsonl_entries(log_dir)
    assert len(entries) == 1

    e = entries[0]
    assert e["tool"] == "gui_bar"
    assert e["status"] == "error"
    assert e["output"] is None
    assert "something went wrong" in e["error"]
    assert isinstance(e["duration_ms"], float | int)


def test_large_input_truncated(monkeypatch, tmp_path):
    """Input fields larger than 8 KiB are truncated with the ellipsis marker."""
    mod = _reload_call_log(monkeypatch, tmp_path)

    big_value = "A" * 20_000  # well over 8 KiB when JSON-serialized

    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    wrapped = mod.wrap_handler("gui_big", handler)
    wrapped({"data": big_value})

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    entries = _collect_jsonl_entries(log_dir)
    assert len(entries) == 1

    # The input field was serialized; the string containing 20000 A's would be
    # >8 KiB, so the JSONL entry's input field must be a truncated string.
    raw_line = next(
        (log_dir / f).read_text(encoding="utf-8")
        for f in sorted(os.listdir(log_dir))
        if f.endswith("-calls.jsonl")
    )
    assert "truncated" in raw_line


def test_large_output_truncated(monkeypatch, tmp_path):
    """Output fields larger than 8 KiB are truncated with the ellipsis marker."""
    mod = _reload_call_log(monkeypatch, tmp_path)

    big_output = "B" * 20_000

    def handler(arguments: dict[str, Any]) -> str:
        return big_output

    wrapped = mod.wrap_handler("gui_bigout", handler)
    wrapped({})

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    raw_line = next(
        (log_dir / f).read_text(encoding="utf-8")
        for f in sorted(os.listdir(log_dir))
        if f.endswith("-calls.jsonl")
    )
    assert "truncated" in raw_line


def test_unserializable_input_does_not_crash(monkeypatch, tmp_path):
    """An input containing a non-JSON-serializable object falls back to repr."""
    mod = _reload_call_log(monkeypatch, tmp_path)

    class Weird:
        def __repr__(self):
            return "<Weird object>"

    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    wrapped = mod.wrap_handler("gui_weird", handler)
    # Should not raise even though Weird() is not normally JSON-serializable.
    result = wrapped({"obj": Weird()})
    assert result == {"ok": True}

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    entries = _collect_jsonl_entries(log_dir)
    # Entry was written (possibly with repr fallback in the value)
    assert len(entries) == 1


def test_kill_switch_no_file_written(monkeypatch, tmp_path):
    """ZCU_MCP_CALL_LOG=0 disables all logging — no file is created."""
    mod = _reload_call_log(monkeypatch, tmp_path, enabled=False)

    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    wrapped = mod.wrap_handler("gui_noop", handler)
    result = wrapped({"x": 1})
    assert result == {"ok": True}

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    # Directory should not exist (or contain no calls files) when disabled
    call_files = list(log_dir.glob("*-calls.jsonl")) if log_dir.is_dir() else []
    assert call_files == []


@pytest.mark.parametrize("env_val", ["0", "false", "no", "False", "NO", "False"])
def test_kill_switch_variants(monkeypatch, tmp_path, env_val):
    """All recognized kill-switch values disable logging."""
    monkeypatch.setenv("ZCU_MCP_CALL_LOG", env_val)
    sys.modules.pop("zcu_tools.mcp.core.call_log", None)
    import zcu_tools.mcp.core.call_log as mod

    monkeypatch.setattr(mod, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "_log_file", None)
    monkeypatch.setattr(mod, "_open_attempted", False)
    monkeypatch.setattr(mod, "_internal_error_reported", False)

    wrapped = mod.wrap_handler("gui_x", lambda args: {"ok": True})
    wrapped({})

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    call_files = list(log_dir.glob("*-calls.jsonl")) if log_dir.is_dir() else []
    assert call_files == []


def test_purge_keeps_newest_n(monkeypatch, tmp_path):
    """Opening the log purges old *-calls.jsonl files, keeping only the newest N."""

    log_dir = tmp_path / "logs" / "mcp" / "measure"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Pre-create 12 stale call-log files with sortable timestamps
    for i in range(12):
        (log_dir / f"2026-01-{i + 1:02d}_000000-calls.jsonl").write_text(
            '{"old": true}\n', encoding="utf-8"
        )

    # Now reload and trigger the first write (which runs purge)
    monkeypatch.delenv("ZCU_MCP_CALL_LOG", raising=False)
    sys.modules.pop("zcu_tools.mcp.core.call_log", None)
    import zcu_tools.mcp.core.call_log as mod2  # fresh module

    monkeypatch.setattr(mod2, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod2, "_log_file", None)
    monkeypatch.setattr(mod2, "_open_attempted", False)
    monkeypatch.setattr(mod2, "_internal_error_reported", False)

    # Trigger lazy open (writes a new file as entry 13)
    wrapped = mod2.wrap_handler("gui_purge", lambda args: {"ok": True})
    wrapped({})

    remaining = sorted(log_dir.glob("*-calls.jsonl"))
    # purge runs before the new file is opened: 12 old files → purge deletes 2
    # (sorted old[:-10]) → 10 old remain → new session file is then opened → 11
    # total.  This mirrors logging_setup.py's behaviour where purge precedes open.
    assert len(remaining) == 11


def test_write_failure_does_not_affect_handler(monkeypatch, tmp_path):
    """A log write failure must not propagate — the handler result is still returned."""
    mod = _reload_call_log(monkeypatch, tmp_path)

    # Patch _write_entry to always raise
    def _bad_write(entry):
        raise OSError("disk full")

    monkeypatch.setattr(mod, "_write_entry", _bad_write)

    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    wrapped = mod.wrap_handler("gui_diskfull", handler)
    # Should not raise despite write failure
    result = wrapped({"x": 1})
    assert result == {"ok": True}


def test_wrap_handler_transparent(monkeypatch, tmp_path):
    """The wrapped handler returns the same value as the original handler."""
    mod = _reload_call_log(monkeypatch, tmp_path)

    expected = {"nested": [1, 2, 3], "flag": True}

    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return {**expected, "echo": arguments.get("key")}

    wrapped = mod.wrap_handler("gui_echo", handler)
    result = wrapped({"key": "val"})

    assert result == {**expected, "echo": "val"}
