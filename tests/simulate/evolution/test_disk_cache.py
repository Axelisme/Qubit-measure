"""Exercise machine-code cache reuse and invalidation through public evolution."""

import json
import os
import shutil
import subprocess
import sys
from ast import FunctionDef, parse
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]

_CHILD = """
import json
import os

# The package must also configure an already-imported Numba.
from numba import config
import numpy as np
from zcu_tools.simulate.evolution import RWACoefficients, interaction_hamiltonian

positive = np.array([[[0, 0.5], [0, 0]]], dtype=np.complex128)
coefficients = RWACoefficients(
    positive, positive.conj().transpose(0, 2, 1), np.zeros((1, 2))
)
result = interaction_hamiltonian(
    0.0, np.zeros(2), coefficients, np.ones(1, dtype=np.complex128)
)
print("RESULT=" + json.dumps({
    "matrix": result.real.tolist(),
    "cache": config.CACHE_DIR,
    "environment_cache": os.environ.get("NUMBA_CACHE_DIR"),
}))
"""

_MULTITONE_GATE = """
import json
from contextlib import closing

from numba.core import event
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import Engine

from tests.simulate.evolution.contract.accuracy_cases import multitone_phase_case


class Compilations(event.Listener):
    def __init__(self):
        self.names = []

    def on_start(self, compile_event):
        self.names.append(compile_event.data["dispatcher"].py_func.__qualname__)

    def on_end(self, compile_event):
        pass


case = multitone_phase_case("drag", repeats=1)
with (
    closing(case.source),
    closing(Engine(1, backend="cpu")) as engine,
    event.install_listener("numba:compile", Compilations()) as compilations,
):
    result = routing.evolve(engine, case.source, (case.batch,), families=case.families)
assert result.paths.segments_by_kernel == {"multitone_gate": 1}
print("RESULT=" + json.dumps({
    "compiled": compilations.names,
    "density": result.densities.tobytes().hex(),
}))
"""


@pytest.fixture
def copied_package(tmp_path: Path) -> Path:
    source = _REPO_ROOT / "lib" / "zcu_tools"
    target = tmp_path / "lib" / "zcu_tools"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def launch(
    package: Path,
    cache: Path,
    *,
    numba_parent: Path | None = None,
    script: str = _CHILD,
    timeout_s: int = 25,
) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment.pop("NUMBA_CACHE_DIR", None)
    environment.pop("PYTHONPYCACHEPREFIX", None)
    environment.update(
        PYTHONPATH=os.pathsep.join((str(package.parent), str(_REPO_ROOT))),
        PYTHONDONTWRITEBYTECODE="1",
        ZCU_TOOLS_CACHE_DIR=str(cache),
        NUMBA_DEBUG_CACHE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    if numba_parent is not None:
        environment["NUMBA_CACHE_DIR"] = str(numba_parent)
    # Each child runs a small public calculation; timeout only guards hangs.
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=package.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def result(process: subprocess.CompletedProcess[str]) -> dict[str, object]:
    assert process.returncode == 0, process.stdout + process.stderr
    line = next(
        line for line in process.stdout.splitlines() if line.startswith("RESULT=")
    )
    return json.loads(line.removeprefix("RESULT="))


@pytest.mark.parametrize("override", [False, True], ids=["user-root", "numba-parent"])
def test_new_process_loads_machine_code_from_the_namespaced_cache(
    copied_package: Path, tmp_path: Path, override: bool
) -> None:
    root = tmp_path / "cache"
    parent = tmp_path / "external-numba" if override else None
    empty = launch(copied_package, root, numba_parent=parent)
    first = result(empty)
    np.testing.assert_array_equal(first["matrix"], [[0, 0.5], [0.5, 0]])
    destination = Path(str(first["cache"]))
    assert first["environment_cache"] == str(destination)
    assert destination.parent == (parent if override else root / "numba")
    prefix = "zcu-simulate-" if override else ""
    digest = destination.name.removeprefix(prefix)
    assert len(digest) == 64
    assert "[cache] data saved" in empty.stdout

    hit = launch(copied_package, root, numba_parent=parent)
    assert result(hit) == first
    assert "[cache] data loaded" in hit.stdout
    assert "[cache] data saved" not in hit.stdout


@pytest.mark.requires_subprocess
def test_fresh_process_builds_dual_tone_gate_without_recompiling(
    copied_package: Path, tmp_path: Path
) -> None:
    cache = tmp_path / "cache"
    # Cold DOP853 compilation can take longer than the small Hamiltonian probe.
    cold = result(launch(copied_package, cache, script=_MULTITONE_GATE, timeout_s=60))
    warm = result(launch(copied_package, cache, script=_MULTITONE_GATE, timeout_s=60))

    assert cold["compiled"], cold
    assert not warm["compiled"], f"Recompiled in the second process: {warm['compiled']}"
    assert warm["density"] == cold["density"]


def test_callee_source_change_uses_new_machine_code_in_a_new_process(
    copied_package: Path, tmp_path: Path
) -> None:
    # This synthetic inline dependency tests cross-file cache invalidation,
    # not DOP853 physics. The public caller stays byte-for-byte unchanged
    # between processes, so Numba's own caller timestamp check cannot help.
    kernels = copied_package / "simulate" / "evolution" / "kernels"
    callee = kernels / "_disk_cache_fixture.py"
    callee.write_text(
        'from numba import njit\n@njit(inline="always")\n'
        "def disk_cache_scale():\n    return 1.0\n"
    )
    caller = kernels / "_rwa_fourier.py"
    source = caller.read_text()
    hamiltonian = next(
        (
            node
            for node in parse(source).body
            if isinstance(node, FunctionDef) and node.name == "interaction_hamiltonian"
        ),
        None,
    )
    assert hamiltonian is not None, "Cannot locate the Hamiltonian fixture target"
    lines = source.splitlines(keepends=True)
    return_index = hamiltonian.body[-1].lineno - 1
    assert lines[return_index] == "    return h\n", "Cannot locate the fixture return"
    lines[return_index] = "    return h * disk_cache_scale()\n"
    # The caller compiles lazily, so the callee can be imported at module end.
    caller.write_text(
        "".join(lines) + "\nfrom ._disk_cache_fixture import disk_cache_scale\n"
    )

    root = tmp_path / "cache"
    first = result(launch(copied_package, root))
    np.testing.assert_array_equal(first["matrix"], [[0, 0.5], [0.5, 0]])
    # Preserve size and mtime too: correctness must depend on content, not stat.
    stamp = callee.stat()
    callee.write_text(callee.read_text().replace("return 1.0", "return 2.0"))
    os.utime(callee, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    for bytecode in kernels.glob("__pycache__/_disk_cache_fixture.*.pyc"):
        bytecode.unlink()
    changed = result(launch(copied_package, root))
    np.testing.assert_array_equal(changed["matrix"], [[0, 1.0], [1.0, 0]])
    assert changed["cache"] != first["cache"]


def test_unreadable_simulator_source_stops_import_before_using_disk_cache(
    copied_package: Path, tmp_path: Path
) -> None:
    missing = copied_package / "simulate" / "unreadable.py"
    missing.symlink_to(tmp_path / "missing-source")
    process = launch(copied_package, tmp_path / "cache")
    assert process.returncode != 0
    assert "FileNotFoundError" in process.stderr
    assert "unreadable.py" in process.stderr


def test_unusable_namespace_stops_import_instead_of_loading_unnamespaced_code(
    copied_package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "not-a-directory"
    parent.write_text("a cache directory cannot be created beneath this file")
    # A caller-selected fallback must not bypass simulator source invalidation.
    monkeypatch.setenv("NUMBA_CACHE_LOCATOR_CLASSES", "InTreeCacheLocator")
    process = launch(copied_package, tmp_path / "cache", numba_parent=parent)
    assert process.returncode != 0
    assert "cannot cache function" in process.stderr
    assert "[cache] data loaded" not in process.stdout
    assert "[cache] data saved" not in process.stdout


def test_unreadable_source_directory_stops_import_instead_of_omitting_sources(
    copied_package: Path, tmp_path: Path
) -> None:
    directory = copied_package / "simulate" / "inaccessible_sources"
    directory.mkdir()
    (directory / "callee.py").write_text("CONSTANT = 1\n")
    directory.chmod(0o100)
    try:
        if os.access(directory, os.R_OK):
            pytest.skip(
                "this user, such as root, can read directories without permission"
            )
        process = launch(copied_package, tmp_path / "cache")
        assert process.returncode != 0
        assert "PermissionError" in process.stderr
        assert "inaccessible_sources" in process.stderr
    finally:
        directory.chmod(0o700)
