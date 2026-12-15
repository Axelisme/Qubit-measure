"""Exercise simulator compilation through decorated functions and Numba events."""

import logging
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
from numba.core import event


@pytest.fixture
def load_kernel_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    name = f"kernels_{tmp_path.name}"

    def load(source: str) -> ModuleType:
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        return import_module(name)

    yield load
    sys.modules.pop(name, None)


def test_import_does_not_compile_declared_signature(load_kernel_module):
    with event.install_recorder("numba:compile") as importing:
        load_kernel_module("""
from zcu_tools.simulate.compilation import warmup_njit

@warmup_njit("float64(float64)", nogil=True)
def double(value):
    return value * 2
""")
    assert not importing.buffer


@pytest.mark.parametrize("declaration", ["", '"float64(NotDefined)"', '"("'])
def test_import_rejects_missing_or_invalid_signature(load_kernel_module, declaration):
    with pytest.raises(ValueError, match=r"warmup(_njit requires| signature)"):
        load_kernel_module(f"""
from zcu_tools.simulate.compilation import warmup_njit

@warmup_njit({declaration})
def double(value):
    return value * 2
""")


def test_only_real_undeclared_compilation_warns_once(load_kernel_module, caplog):
    kernels = load_kernel_module("""
from numba import njit
from zcu_tools.simulate.compilation import warmup_njit

@warmup_njit("float64(float64)")
def double(value):
    return value * 2

@njit
def native(value):
    return value * 3
""")
    with caplog.at_level(logging.WARNING, logger="zcu_tools.simulate"):
        assert kernels.double(2.5) == 5.0  # declared, cold
        assert kernels.native(3) == 9  # untracked, cold
        assert kernels.double(3) == 6  # undeclared, cold
        assert kernels.double(4) == 8  # in-memory hit
        with event.install_recorder("numba:compile") as recompiling:
            kernels.double.recompile()

    assert any(
        entry.is_start and entry.data["dispatcher"] is kernels.double
        for _, entry in recompiling.buffer
    )
    (warning,) = caplog.records
    assert warning.levelno == logging.WARNING
    assert f"{kernels.__name__}.double" in warning.getMessage()
    assert "int64" in warning.getMessage()
