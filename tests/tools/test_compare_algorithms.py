"""Sampling policy, version processes and the command of the comparison tool."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from tests.tools.family_pareto_support import (
    make_scene,
    write_test_cache,
    write_test_index,
)
from tools._compare_child import Evolved, Refused, encode_density
from tools._compare_report import (
    FirstEvolve,
    ProcessStarted,
    Record,
    RunEnded,
    Sample,
    Stopped,
    Version,
    read_run,
)
from tools.compare_algorithms import main, measure_family
from tools.family_pareto_inputs import Input

ROOT = Path(__file__).resolve().parents[2]


class _Side:
    """A version whose evolves are scripted; it logs calls into a shared list."""

    def __init__(
        self,
        name: str,
        calls: list[tuple[str, bool]],
        reply: Callable[[int], Evolved | Refused],
        identity: str = "same",
    ) -> None:
        self.version = Version(
            name=name, checkout=Path("/v"), commit="0" * 40, dirty=False
        )
        self._calls, self._reply, self._identity = calls, reply, identity
        self._count = self.opened = 0

    def open(self, scene: str, family: str) -> str:
        self.opened += 1
        return self._identity

    def evolve(self, *, telemetry: bool) -> Evolved | Refused:
        self._calls.append((self.version.name, telemetry))
        self._count += 1
        return self._reply(self._count)


def _evolved(wall_s: float = 1.0, density: complex = 1.0) -> Evolved:
    return Evolved(
        density=encode_density(np.full((1, 1, 1), density, dtype=np.complex128)),
        wall_s=wall_s,
        cpu_s=wall_s,
        error=1e-6,
        work={},
        guard_failed={},
    )


def _measure(sides: list[_Side], rounds: int = 2) -> list[Record]:
    records: list[Record] = []
    measure_family(
        sides, "scene", "t6", identity="same", rounds=rounds, record=records.append
    )
    return records


def test_versions_alternate_after_untimed_first_evolves_and_two_warmups() -> None:
    calls: list[tuple[str, bool]] = []
    records = _measure(
        [
            _Side("a", calls, lambda n: _evolved()),
            _Side("b", calls, lambda n: _evolved(density=1.25)),
        ]
    )
    # Route facts come from the first evolves only, so they never cost sample time.
    assert calls[:4] == [("a", True), ("a", True), ("b", True), ("b", True)]
    assert calls[4:8] == [("a", False), ("b", False)] * 2
    assert [name for name, _ in calls[8:]] == ["a", "b", "b", "a"] * 2
    assert not any(telemetry for _, telemetry in calls[4:])
    samples = [r for r in records if isinstance(r, Sample)]
    assert [(s.version, s.round) for s in samples] == [
        *[("a", 0), ("b", 0), ("b", 0), ("a", 0)],
        *[("a", 1), ("b", 1), ("b", 1), ("a", 1)],
    ]
    firsts = [r for r in records if isinstance(r, FirstEvolve)]
    assert [f.difference for f in firsts] == [None, 0.25]


def test_one_version_takes_one_sample_per_round() -> None:
    calls: list[tuple[str, bool]] = []
    _measure([_Side("a", calls, lambda n: _evolved())], rounds=5)
    assert len(calls) == 2 + 2 + 5


def test_first_evolve_facts_leave_out_the_compilation_of_a_new_checkout() -> None:
    side = _Side("a", [], lambda n: _evolved(5.0 if n == 1 else 0.3))
    (first,) = [r for r in _measure([side]) if isinstance(r, FirstEvolve)]
    assert first.wall_s == 0.3
    # The recorded evolve needs its own Engine, or it would find prepared kernels.
    assert side.opened == 2


@pytest.mark.parametrize(("first_s", "evolves"), [(60.0, 2 + 2 + 5), (60.1, 1 + 1)])
def test_only_an_evolve_above_a_minute_skips_warmups_and_repeats(
    first_s: float, evolves: int
) -> None:
    calls: list[tuple[str, bool]] = []
    _measure([_Side("a", calls, lambda n: _evolved(first_s))], rounds=5)
    assert len(calls) == evolves


def test_a_refused_version_is_not_timed_and_the_other_continues() -> None:
    calls: list[tuple[str, bool]] = []
    records = _measure(
        [
            _Side("a", calls, lambda n: Refused(status="not_candidate", reason="no")),
            _Side("b", calls, lambda n: _evolved()),
        ]
    )
    (stopped,) = [r for r in records if isinstance(r, Stopped)]
    assert (stopped.version, stopped.status, stopped.reason) == (
        "a",
        "not_candidate",
        "no",
    )
    assert calls.count(("a", True)) == 1 and ("a", False) not in calls
    assert {r.version for r in records if isinstance(r, Sample)} == {"b"}


@pytest.mark.parametrize("late_evolve", [1, 2, 3, 6])
def test_a_timeout_drops_only_that_version(late_evolve: int) -> None:
    def reply(number: int) -> Evolved:
        if number == late_evolve:
            raise TimeoutError("over 1 s")
        return _evolved()

    calls: list[tuple[str, bool]] = []
    records = _measure(
        [_Side("a", calls, reply), _Side("b", calls, lambda n: _evolved())]
    )
    (stopped,) = [r for r in records if isinstance(r, Stopped)]
    assert (stopped.version, stopped.status) == ("a", "timeout")
    assert [name for name, _ in calls].count("a") == late_evolve
    assert [name for name, _ in calls].count("b") == 2 + 2 + 4


def test_a_session_that_does_not_open_is_no_verdict_on_the_algorithm() -> None:
    class Unready(_Side):
        def open(self, scene: str, family: str) -> str:
            raise TimeoutError("b gave no reply within 600 s")

    records: list[Record] = []
    sides = [
        _Side("a", [], lambda n: _evolved()),
        Unready("b", [], lambda n: _evolved()),
    ]
    with pytest.raises(TimeoutError, match="b gave no reply"):
        measure_family(
            sides, "scene", "t6", identity="same", rounds=1, record=records.append
        )
    assert records == []


def test_a_refusal_after_admission_is_an_error() -> None:
    def reply(number: int) -> Evolved | Refused:
        return _evolved() if number <= 2 else Refused(status="not_candidate", reason="")

    with pytest.raises(RuntimeError, match="refused after"):
        _measure([_Side("a", [], reply)])


def test_versions_must_read_the_same_scene() -> None:
    calls: list[tuple[str, bool]] = []
    with pytest.raises(ValueError, match="different scene"):
        _measure([_Side("a", calls, lambda n: _evolved(), identity="other")])
    assert calls == []


@pytest.fixture
def library(tmp_path: Path) -> list[str]:
    """Publish one tiny scene with its reference; return the options that select it."""
    items = [Input("tiny", lambda: make_scene("idle_coherence"), "synthetic")]
    index, references = tmp_path / "index.json", tmp_path / "references"
    write_test_index(items, index)
    write_test_cache(items, references)
    return [
        *("--index", str(index)),
        *("--scenes", str(tmp_path / "scenes")),
        *("--references", str(references)),
    ]


@pytest.mark.requires_subprocess
def test_command_compares_two_versions_and_shows_the_saved_run_again(
    library: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run.jsonl"
    argv = [
        *library,
        *("--version", f"now={ROOT}", "--version", f"cpu={ROOT}@cpu"),
        *("--family", "t4", "--family", "default", "--family", "dyson"),
        *("--rounds", "1", "--out", str(out)),
    ]
    assert main(argv) == 0
    printed = capsys.readouterr().out
    records = read_run(out)
    assert isinstance(records[-1], RunEnded)
    assert {(r.version, r.family) for r in records if isinstance(r, Sample)} == {
        (version, family) for version in ("now", "cpu") for family in ("t4", "default")
    }
    assert {r.family for r in records if isinstance(r, Stopped)} == {"dyson"}
    # One process per version serves every family.
    assert [r.version for r in records if isinstance(r, ProcessStarted)] == [
        "now",
        "cpu",
    ]

    assert main(["--show", str(out)]) == 0
    assert capsys.readouterr().out.strip() in printed
    saved = out.read_bytes()
    with pytest.raises(SystemExit) as usage:
        main(argv)
    assert usage.value.code == 2 and out.read_bytes() == saved


@pytest.mark.requires_subprocess
def test_a_timed_out_process_is_replaced_for_the_next_family(
    library: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "run.jsonl"
    argv = [*library, "--family", "t4", "--family", "t6", "--timeout", "1e-6"]
    assert main([*argv, "--out", str(out)]) == 0
    records = read_run(out)
    assert [r.status for r in records if isinstance(r, Stopped)] == ["timeout"] * 2
    started = [r.pid for r in records if isinstance(r, ProcessStarted)]
    assert len(set(started)) == 2
    assert not any(Path(f"/proc/{pid}").exists() for pid in started)


def test_missing_reference_stops_before_any_process(
    library: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, empty = tmp_path / "run.jsonl", tmp_path / "empty"
    options = [*library[:4], "--references", str(empty)]
    for command in ([*options, "--out", str(out)], [*options, "--check"]):
        assert main(command) == 1
        message = capsys.readouterr().err
        assert "tiny" in message and "family_pareto_reference_producer" in message
    assert not out.exists() and not empty.exists()


def test_check_lists_ready_scenes_without_measuring(
    library: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*library, "--check"]) == 0
    assert "tiny" in capsys.readouterr().out


@pytest.mark.parametrize(
    "option",
    [
        ("unknown-scene",),
        ("--family", "unknown"),
        ("--version", "no-checkout"),
        ("--version", f"a={ROOT}@tpu"),
        ("--version", f"a={ROOT}", "--version", f"a={ROOT}"),
        ("--rounds", "0"),
        ("--timeout", "nan"),
    ],
)
def test_bad_options_are_usage_errors(
    library: list[str], tmp_path: Path, option: tuple[str, ...]
) -> None:
    out = tmp_path / "run.jsonl"
    with pytest.raises(SystemExit) as usage:
        main([*option, *library, "--out", str(out)])
    assert usage.value.code == 2 and not out.exists()


@pytest.mark.requires_subprocess
@pytest.mark.uses_wall_clock
def test_killing_the_controller_leaves_no_process_and_a_readable_run(
    library: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The process boundary itself is under test: nothing can clean up after SIGKILL.
    out = tmp_path / "run.jsonl"
    controller = subprocess.Popen(
        [
            *(sys.executable, "-m", "tools.compare_algorithms", *library),
            *("--family", "t4", "--rounds", "1000000", "--out", str(out)),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while not out.exists() or b'"sample"' not in out.read_bytes():
            assert controller.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        os.kill(controller.pid, signal.SIGKILL)
        controller.wait()
    (child,) = [r.pid for r in read_run(out) if isinstance(r, ProcessStarted)]
    deadline = time.monotonic() + 10
    while Path(f"/proc/{child}").exists():
        assert time.monotonic() < deadline, (
            "the version process outlived its controller"
        )
        time.sleep(0.05)
    assert main(["--show", str(out)]) == 0
    assert "未完成" in capsys.readouterr().out
