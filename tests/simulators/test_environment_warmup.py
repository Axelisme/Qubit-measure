"""Exercise the process boundary without compiling a full simulator inventory."""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import pytest

# OS process liveness and the blocked external compiler need wall-clock polling.
pytestmark = [pytest.mark.requires_subprocess, pytest.mark.uses_wall_clock]

# Python starts the external compiler in a fresh interpreter. Replace only the
# compiler workload, which has no public injection point on the environment.
_COMPILER = """
import os
import time
from pathlib import Path

from zcu_tools.simulate import compilation


def compile_targets():
    with Path('compilers').open('a') as report:
        print(os.getpid(), file=report)
    if Path('compile-tiny').exists():
        from numba import types
        from warmup_example import successor

        successor.compile((types.int64,))
    while not Path('finish').exists():
        time.sleep(0.01)
    if Path('fail').exists():
        return ('example: RuntimeError: broken target',)
    if Path('report').exists():
        import json

        return json.loads(Path('report').read_text())
    Path('compiled').touch()
    return ()


compilation.compile_warmup_targets = compile_targets
"""

_DRIVER = """
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

from tests.program._profiles import load_soccfg
from zcu_tools.simulators.environment import white_noise


WATCHDOG = 30


class Stop(Event):
    def __init__(self):
        super().__init__()
        self.queried = Event()

    def is_set(self):
        self.queried.set()
        return super().is_set()


def environment():
    return white_noise(load_soccfg(), std_adc=3, seed=17, routes='all')


def await_compiler(index=0):
    report = Path('compilers')
    # Each compiler reports on entry, before waiting for its release file.
    deadline = time.monotonic() + WATCHDOG
    while True:
        pids = report.read_text().splitlines() if report.exists() else []
        if len(pids) > index:
            return int(pids[index])
        assert time.monotonic() < deadline, 'warmup did not reach the compiler'
        time.sleep(0.01)


os.environ['PYTHONPATH'] = os.pathsep.join((str(Path.cwd()), os.environ['PYTHONPATH']))
"""


def _driver_environment(tmp_path: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
        "ZCU_TOOLS_CACHE_DIR": str(tmp_path / "zcu-tools"),
    }


@pytest.fixture
def compiler_directory(tmp_path: Path) -> Path:
    (tmp_path / "sitecustomize.py").write_text(_COMPILER, encoding="utf-8")
    return tmp_path


@pytest.fixture
def run_driver(compiler_directory: Path) -> Callable[[str], str]:
    tmp_path = compiler_directory

    def run(scenario: str) -> str:
        process = subprocess.run(
            [sys.executable, "-c", _DRIVER + scenario],
            cwd=tmp_path,
            env=_driver_environment(tmp_path),
            capture_output=True,
            text=True,
            timeout=75,
            check=False,
        )
        assert process.returncode == 0, process.stderr
        return process.stderr

    return run


_SINGLE_FLIGHT = """
first, second = environment(), environment()
barrier = Barrier(2)


def start(env):
    # Both submitted callers reach the barrier before either starts warmup.
    barrier.wait(timeout=WATCHDOG)
    env.start_warmup()


try:
    with ThreadPoolExecutor(2) as pool:
        starts = [pool.submit(start, env) for env in (first, second)]
        for call in starts:
            call.result(timeout=WATCHDOG)
    await_compiler()
    second.start_warmup()
finally:
    Path('finish').touch()
assert first.wait_warmup().state == 'ready'
assert second.wait_warmup().state == 'ready'
first.start_warmup()
assert Path('compilers').read_text().count('\\n') == 1
"""


def test_concurrent_and_repeated_start_share_one_child(run_driver):
    run_driver(_SINGLE_FLIGHT)


_ACQUIRE = """
import numpy as np
from zcu_tools.program.acquisition import StoppedPartialAcquireError
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg


def program(env):
    builder = TimelineBuilder(env.soccfg, reps=2)
    builder.emit(PulseReadoutCfg(
        gen_ch=0, ro_ch=0, nqz=1, freq=100.0, gain=0.1,
        waveform=ConstWaveformCfg(length=0.1), ro_length=0.1,
    ).build('readout'))
    return builder.build()


env = environment()
prog = program(env)
"""


def test_no_start_means_no_wait_or_child(run_driver):
    run_driver(
        _ACQUIRE
        + """
assert env.wait_warmup() is None
assert prog.acquire(env.soc, progress=False)[0].shape == (1, 2)
assert env.wait_warmup() is None
assert not Path('compilers').exists()
"""
    )


def test_acquire_waits_for_warmup_started_by_another_environment(run_driver):
    run_driver(
        _ACQUIRE
        + """
def round_completed(*_):
    assert Path('compiled').exists(), 'the round completed before the compiler'


other = environment()
other.start_warmup()
stop = Stop()
try:
    await_compiler()
    with ThreadPoolExecutor(1) as pool:
        acquire = pool.submit(
            prog.acquire, env.soc, cancel_flag=stop, round_hook=round_completed, progress=False,
        )
        try:
            # The compiler is blocked, so the acquire must query Stop in its wait.
            assert stop.queried.wait(WATCHDOG), 'acquire did not reach the warmup wait'
            assert not acquire.done(), 'acquire completed before the compiler was released'
        finally:
            Path('finish').touch()
            result = acquire.result(timeout=WATCHDOG)
        assert result[0].shape == (1, 2)
finally:
    Path('finish').touch()
assert env.wait_warmup().state == 'ready'
"""
    )


@pytest.mark.parametrize("entry", ["acquire", "acquire_decimated"])
def test_stop_during_warmup_preserves_first_seeded_result(run_driver, entry):
    run_driver(
        _ACQUIRE
        + f"""
stop = Stop()
other = environment()
expected = getattr(program(other), {entry!r})(other.soc, progress=False)[0]
env.start_warmup()
acquire = getattr(prog, {entry!r})
try:
    await_compiler()
    with ThreadPoolExecutor(1) as pool:
        call = pool.submit(acquire, env.soc, cancel_flag=stop, progress=False)
        try:
            # The compiler cannot finish until release; the wait must query Stop.
            assert stop.queried.wait(WATCHDOG)
            stop.set()
            try:
                call.result(timeout=WATCHDOG)
            except StoppedPartialAcquireError:
                pass
            else:
                raise AssertionError('Stop while the compiler is running must abort acquire')
        finally:
            Path('finish').touch()
finally:
    Path('finish').touch()
assert env.wait_warmup().state == 'ready', 'Stop must not kill the compiler'
np.testing.assert_array_equal(acquire(env.soc, progress=False)[0], expected)
"""
    )


@pytest.mark.skipif(sys.platform != "linux", reason="exercises a Linux caller fork")
def test_fork_child_starts_its_own_warmup_while_parent_is_waiting(run_driver):
    run_driver("""
import select
import signal
import traceback
from types import SimpleNamespace


def unexpected_query():
    raise AssertionError('fork child inherited the parent warmup job')


env = environment()
env.start_warmup()
stop = Stop()
child = None
read_end, write_end = os.pipe()
with ThreadPoolExecutor(1) as pool:
    wait = pool.submit(env.wait_warmup, stop)
    try:
        await_compiler()
        # The blocked compiler forces the parent wait to query Stop before it can finish.
        assert stop.queried.wait(WATCHDOG), 'parent did not enter the warmup wait'
        child = os.fork()
        if child == 0:
            os.close(read_end)
            try:
                # Querying Stop at all would expose an inherited pending job.
                assert env.wait_warmup(SimpleNamespace(is_set=unexpected_query)) is None
                assert env.wait_warmup() is None
                env.start_warmup()
                await_compiler(index=1)
                os.write(write_end, b'1')
                assert env.wait_warmup().state == 'ready'
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        os.close(write_end)
        write_end = None
        # The child signals on starting its compiler, or closes the pipe on failure.
        ready, _, _ = select.select([read_end], [], [], WATCHDOG)
        assert ready and os.read(read_end, 1) == b'1', 'fork child did not start its compiler'
        assert not wait.done(), 'parent wait ended before the compiler release'
    finally:
        Path('finish').touch()
        os.close(read_end)
        if write_end is not None:
            os.close(write_end)
        if child:
            # Release lets both compiler workers exit; join even on failure.
            deadline = time.monotonic() + WATCHDOG
            while not (finished := os.waitpid(child, os.WNOHANG))[0]:
                if time.monotonic() >= deadline:
                    os.kill(child, signal.SIGKILL)
                    os.waitpid(child, 0)
                    raise AssertionError('fork child did not finish after compiler release')
                time.sleep(0.01)
        status = wait.result(timeout=WATCHDOG)
    assert status.state == 'ready', status
assert os.waitstatus_to_exitcode(finished[1]) == 0
assert len(set(Path('compilers').read_text().splitlines())) == 2
""")


def test_parent_loads_machine_code_written_by_child(compiler_directory, run_driver):
    (compiler_directory / "warmup_example.py").write_text(
        "from zcu_tools.simulate.compilation import warmup_njit\n"
        '@warmup_njit("int64(int64)")\n'
        "def successor(value):\n"
        "    return value + 1\n",
        encoding="utf-8",
    )
    run_driver("""
from numba.core import event
from warmup_example import successor

Path('compile-tiny').touch()
Path('finish').touch()
env = environment()
env.start_warmup()
status = env.wait_warmup()
assert status.state == 'ready', status
with event.install_listener('numba:compile', event.RecordingListener()) as calls:
    assert successor(41) == 42
assert not calls.buffer, 'the foreground recompiled instead of loading the child cache'
""")


@pytest.mark.parametrize("ending", ["failure", "kill"])
def test_acquire_falls_back_when_the_compiler_fails(run_driver, ending):
    reason = "broken target" if ending == "failure" else "exited with status"
    log = run_driver(
        _ACQUIRE
        + f"""
import signal

env.start_warmup()
pid = await_compiler()
if {ending!r} == 'failure':
    Path('fail').touch()
    Path('finish').touch()
else:
    os.kill(pid, signal.SIGTERM)
assert prog.acquire(env.soc, progress=False)[0].shape == (1, 2)
status = env.wait_warmup()
assert status.state == 'failed' and {reason!r} in status.error, status
"""
    )
    assert "Simulator background compilation failed" in log
    assert reason in log


@pytest.mark.parametrize("report", ["null", "{}", '["failure", 7]'])
def test_malformed_compiler_report_fails_and_is_logged(run_driver, report):
    log = run_driver(f"""
env = environment()
Path('report').write_text({report!r})
Path('finish').touch()
env.start_warmup()
status = env.wait_warmup()
assert status.state == 'failed' and 'expected a JSON list of strings' in status.error, status
""")
    assert "Simulator background compilation failed" in log
    assert "expected a JSON list of strings" in log


def test_worker_reports_unexpected_arguments(compiler_directory):
    directory = compiler_directory
    (directory / "finish").touch()
    env = _driver_environment(directory)
    env["PYTHONPATH"] = os.pathsep.join((str(directory), env["PYTHONPATH"]))
    read_end, write_end = os.pipe()
    try:
        # The worker uses stdin for parent liveness. Keep the writer open until
        # the worker reports; the released compiler double also exits on red.
        process = subprocess.run(
            [sys.executable, "-m", "zcu_tools.simulators._warmup_worker", "8", "extra"],
            stdin=read_end,
            cwd=directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    finally:
        os.close(read_end)
        os.close(write_end)
    assert process.returncode == 0, process.stderr
    report = process.stdout.strip().removeprefix("SIMULATOR_WARMUP_RESULT=")
    assert json.loads(report) == ["ValueError: expected at most one OpenCL dimension"]
    assert "expected at most one OpenCL dimension" in process.stderr


def test_launch_failure_is_logged_and_does_not_block_acquire(run_driver):
    log = run_driver(
        _ACQUIRE
        + """
from unittest.mock import patch

with patch('subprocess.Popen', side_effect=OSError('compiler could not launch')):
    env.start_warmup()
    status = env.wait_warmup()
assert status.state == 'failed' and 'compiler could not launch' in status.error
assert prog.acquire(env.soc, progress=False)[0].shape == (1, 2)
"""
    )
    assert "compiler could not launch" in log


@pytest.mark.parametrize(
    "gpu",
    ["enabled", "excluded", "no-gpu", "no-platform", "fail-context", "fail-dop853"],
)
def test_ftf_warms_opencl_only_for_an_eligible_device_and_family(
    compiler_directory, run_driver, gpu
):
    (compiler_directory / "pyopencl.py").write_text(
        "from tests.simulators._warmup_opencl import "
        "Context, Error, Program, VERSION_TEXT, device_type, get_platforms\n",
        encoding="utf-8",
    )
    log = run_driver(f"""
from tests.program._profiles import profile_soccfg
from tests.simulators.ftf.config._data import ftf_document
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import ftf

gpu = {gpu!r}
Path(gpu).touch()
settings = parse_ftf(ftf_document())
families = ('t4',) if gpu == 'excluded' else None
env = ftf(settings, soccfg=profile_soccfg('ftf'), families=families)
assert env.wait_warmup() is None, 'factories must not start the compiler'
Path('finish').touch()
env.start_warmup()
status = env.wait_warmup()
assert status.state == ('failed' if gpu.startswith('fail-') else 'ready'), status
if gpu == 'fail-context':
    assert 'OpenCL context' in status.error, status
elif gpu == 'fail-dop853':
    assert 'temporary compiler rejection' in status.error, status
assert Path('opencl-discovery').exists() == (gpu != 'excluded')
builds = Path('opencl-builds')
if gpu in ('enabled', 'fail-dop853'):
    levels = settings.numerics.truncation.retained_levels
    options = [line.split() for line in builds.read_text().splitlines()]
    assert len(options) == 2
    assert all(f'-DD={{levels}}' in option for option in options)
    assert {{arg for option in options for arg in option if arg.startswith('-DDP54=')}} == {{'-DDP54=0', '-DDP54=1'}}
else:
    assert not builds.exists()
env.close()
""")
    if gpu.startswith("fail-"):
        assert "Simulator background compilation failed" in log
        assert (
            "OpenCL context" if gpu == "fail-context" else "compiler rejection"
        ) in log


def _wait_until(predicate: Callable[[], bool], reason: str, *, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, reason
        time.sleep(0.01)


def _exited(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    try:
        # An orphan may briefly remain as a zombie awaiting the system reaper.
        return stat.read_text().rsplit(")", 1)[1].split()[0] in {"Z", "X"}
    except FileNotFoundError:
        return True


@pytest.mark.skipif(sys.platform != "linux", reason="process liveness uses Linux /proc")
@pytest.mark.parametrize("ending", ["normal", "forced", "fork"])
def test_child_exits_when_parent_exits(compiler_directory, ending):
    scenario = f"""
env = environment()
env.start_warmup()
await_compiler()
env.close()
Path('closed').touch()
if {ending!r} == 'fork' and os.fork() == 0:
    Path('fork-child').write_text(str(os.getpid()))
    Path('fork-ready').touch()
    while not Path('exit-fork-child').exists():
        time.sleep(0.01)
    os._exit(0)
while not Path('exit-parent').exists():
    time.sleep(0.01)
"""
    directory = compiler_directory
    with (
        (directory / "parent-output").open("w+", encoding="utf-8") as output,
        subprocess.Popen(
            [sys.executable, "-c", _DRIVER + scenario],
            cwd=directory,
            env=_driver_environment(directory),
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as parent,
    ):
        compiler = descendant = None
        try:
            # The scenario closes the environment while the compiler is blocked.
            _wait_until(
                (directory / "closed").exists,
                "env.close() waited for warmup",
                seconds=30,
            )
            compiler = int((directory / "compilers").read_text().splitlines()[0])
            assert not _exited(compiler), (
                "closing just the environment killed the compiler"
            )
            if ending == "fork":
                _wait_until(
                    (directory / "fork-ready").exists,
                    "fork child did not reach its hold point",
                    seconds=30,
                )
                descendant = int((directory / "fork-child").read_text())
                assert not _exited(compiler), (
                    "fork killed the compiler before owner exit"
                )
            if ending == "forced":
                parent.kill()
            else:
                (directory / "exit-parent").touch()
            assert parent.wait(timeout=30) == (
                -signal.SIGKILL if ending == "forced" else 0
            )
            # Owner exit alone must release the blocked compiler, even after a fork.
            _wait_until(
                lambda: _exited(compiler), "compiler outlived its parent", seconds=20
            )
            if descendant is not None:
                assert not _exited(descendant), (
                    "fork child did not outlive the compiler"
                )
        finally:
            (directory / "finish").touch()
            (directory / "exit-fork-child").touch()
            # The private group also covers descendants whose handshake failed.
            with suppress(ProcessLookupError):
                os.killpg(parent.pid, signal.SIGKILL)
            parent.wait(timeout=30)
            for pid in (compiler, descendant):
                if pid is not None:
                    _wait_until(
                        lambda pid=pid: _exited(pid),
                        f"process {pid} did not exit",
                        seconds=30,
                    )
