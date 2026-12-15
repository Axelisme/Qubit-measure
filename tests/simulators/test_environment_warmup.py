"""Exercise the process boundary without compiling a full simulator inventory."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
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
    return ()


compilation.compile_warmup_targets = compile_targets
"""

_DRIVER = """
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from tests.program._profiles import load_soccfg
from zcu_tools.simulators.environment import white_noise


def environment():
    return white_noise(load_soccfg(), std_adc=3, seed=17, routes='all')


def await_compiler():
    report = Path('compilers')
    deadline = time.monotonic() + 10
    while not report.exists() or not report.read_text().strip():
        assert time.monotonic() < deadline, 'warmup did not reach the compiler'
        time.sleep(0.01)
    return int(report.read_text().splitlines()[0])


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
            timeout=20,
            check=False,
        )
        assert process.returncode == 0, process.stderr
        return process.stderr

    return run


_SINGLE_FLIGHT = """
first, second = environment(), environment()
barrier = Barrier(2)


def start(env):
    barrier.wait(timeout=5)
    env.start_warmup()


with ThreadPoolExecutor(2) as pool:
    starts = [pool.submit(start, env) for env in (first, second)]
    for call in starts:
        call.result(timeout=5)
await_compiler()
second.start_warmup()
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
from threading import Event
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
other = environment()
other.start_warmup()
await_compiler()
with ThreadPoolExecutor(1) as pool:
    acquire = pool.submit(prog.acquire, env.soc, progress=False)
    try:
        acquire.result(timeout=0.3)
    except TimeoutError:
        pass
    else:
        raise AssertionError('acquire completed while the compiler was still running')
    finally:
        Path('finish').touch()
    assert acquire.result(timeout=5)[0].shape == (1, 2)
assert env.wait_warmup().state == 'ready'
"""
    )


@pytest.mark.parametrize("entry", ["acquire", "acquire_decimated"])
def test_stop_during_warmup_preserves_first_seeded_result(run_driver, entry):
    run_driver(
        _ACQUIRE
        + f"""
class Stop(Event):
    queried = Event()

    def is_set(self):
        self.queried.set()
        return super().is_set()


stop = Stop()
other = environment()
expected = getattr(program(other), {entry!r})(other.soc, progress=False)[0]
env.start_warmup()
await_compiler()
acquire = getattr(prog, {entry!r})
with ThreadPoolExecutor(1) as pool:
    call = pool.submit(acquire, env.soc, cancel_flag=stop, progress=False)
    try:
        assert stop.queried.wait(5)
        stop.set()
        try:
            call.result(timeout=3)
        except StoppedPartialAcquireError:
            pass
        else:
            raise AssertionError('Stop while the compiler is running must abort acquire')
    finally:
        Path('finish').touch()
assert env.wait_warmup().state == 'ready', 'Stop must not kill the compiler'
np.testing.assert_array_equal(acquire(env.soc, progress=False)[0], expected)
"""
    )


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


@pytest.mark.parametrize("gpu", ["enabled", "excluded", "unavailable"])
def test_ftf_warms_opencl_only_for_an_eligible_device_and_family(
    compiler_directory, run_driver, gpu
):
    (compiler_directory / "pyopencl.py").write_text(
        "from tests.simulators._warmup_opencl import "
        "Context, Error, Program, VERSION_TEXT, device_type, get_platforms\n",
        encoding="utf-8",
    )
    run_driver(f"""
from tests.program._profiles import profile_soccfg
from tests.simulators.ftf.config._data import ftf_document
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import ftf

gpu = {gpu!r}
if gpu == 'unavailable':
    Path('no-gpu').touch()
settings = parse_ftf(ftf_document())
families = ('t4',) if gpu == 'excluded' else None
env = ftf(settings, soccfg=profile_soccfg('ftf'), families=families)
assert env.wait_warmup() is None, 'factories must not start the compiler'
Path('finish').touch()
env.start_warmup()
status = env.wait_warmup()
assert status.state == 'ready', status
assert Path('opencl-discovery').exists() == (gpu != 'excluded')
builds = Path('opencl-builds')
if gpu == 'enabled':
    levels = settings.numerics.truncation.retained_levels
    options = [line.split() for line in builds.read_text().splitlines()]
    assert len(options) == 2
    assert all(f'-DD={{levels}}' in option for option in options)
    assert {{arg for option in options for arg in option if arg.startswith('-DDP54=')}} == {{'-DDP54=0', '-DDP54=1'}}
else:
    assert not builds.exists()
env.close()
""")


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
@pytest.mark.parametrize("forced", [False, True])
def test_child_exits_when_parent_exits(compiler_directory, forced):
    scenario = """
env = environment()
env.start_warmup()
await_compiler()
env.close()
Path('closed').touch()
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
        ) as parent,
    ):
        try:
            _wait_until(
                (directory / "closed").exists,
                "env.close() waited for warmup",
                seconds=10,
            )
            child = int((directory / "compilers").read_text().splitlines()[0])
            assert not _exited(child), (
                "closing just the environment killed the compiler"
            )
            if forced:
                parent.kill()
            else:
                (directory / "exit-parent").touch()
            assert parent.wait(timeout=5) == (-signal.SIGKILL if forced else 0)
            _wait_until(
                lambda: _exited(child), "compiler outlived its parent", seconds=4
            )
        finally:
            if parent.poll() is None:
                parent.kill()
            # Even the broken implementation must not leave the fake worker running.
            (directory / "finish").touch()
