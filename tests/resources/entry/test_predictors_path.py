"""Entry analysis-directory bindings have no filesystem side effects."""

from pathlib import Path

import pytest
from zcu_tools.resources.entry import ResultEntry


@pytest.mark.parametrize(
    ("property_name", "directory_name"),
    [
        ("predictors_path", "analysis/predictors"),
        ("dispersive_path", "analysis/dispersive"),
        ("fast_drag_designs_path", "analysis/fast_drag_designs"),
    ],
)
def test_entry_analysis_path_is_read_only_and_does_not_create_directory(
    entry: ResultEntry, property_name: str, directory_name: str
) -> None:
    expected = entry.result_path / directory_name

    assert getattr(entry, property_name) == expected
    assert not expected.exists()
    with pytest.raises(AttributeError):
        setattr(entry, property_name, Path("other"))
    assert getattr(entry, property_name) == expected

    expected.mkdir(parents=True)
    saved = expected / "existing.json"
    saved.write_text("retained", encoding="utf-8")
    assert getattr(entry, property_name) == expected
    assert saved.read_text(encoding="utf-8") == "retained"
