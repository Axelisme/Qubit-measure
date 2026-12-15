"""Check that invalid warmup declarations fail during import."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.mark.parametrize("declaration", ["", '"float64(NotDefined)"', '"("'])
def test_import_rejects_missing_or_invalid_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declaration: str
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    name = f"kernels_{tmp_path.name}"
    (tmp_path / f"{name}.py").write_text(
        f"""
from zcu_tools.simulate.compilation import warmup_njit

@warmup_njit({declaration})
def double(value):
    return value * 2
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"warmup(_njit requires| signature)"):
        import_module(name)
