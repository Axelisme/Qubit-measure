"""Saved summaries become one table, whatever experiment saved them."""

from pathlib import Path

import pytest
from zcu_tools.datafile import JsonObject
from zcu_tools.gui.app.measure.services.results_comparison import (
    ComparisonTable,
    build_comparison,
)
from zcu_tools.gui.app.measure.services.results_index import scan_results

from tests.gui.app.measure._saved_runs import save_run

_IDENTITY = ("entry", "point", "experiment", "time")


def _compare(root: Path, *names: str) -> ComparisonTable:
    return build_comparison(scan_results(root), tuple(f"e/{name}" for name in names))


def test_columns_join_every_summary_in_pin_order(tmp_path: Path) -> None:
    save_run(
        tmp_path,
        "e",
        "first",
        experiment="retired/custom",
        summary={"unknown": 12.5, "fit": {"nested": {"r2": 0.03}}, "zero": 0},
    )
    save_run(
        tmp_path, "e", "second", point=None, summary={"zero": False, "later": "saved"}
    )
    (tmp_path / "Database/e/runs/bare").mkdir()
    table = _compare(tmp_path, "first", "second", "bare")
    assert table.columns == (*_IDENTITY, "unknown", "fit.nested.r2", "zero", "later")
    assert [row[:3] + row[4:] for row in table.rows] == [
        ("e", "p1", "retired/custom", "12.5", "0.03", "0", "—"),
        ("e", "—", "mux/readout", "—", "—", "false", "saved"),
        ("e", "—", "—", "—", "—", "—", "—"),
    ]
    assert table.rows[2][3] == "—" != table.rows[0][3]
    swapped = _compare(tmp_path, "second", "first")
    assert swapped.columns[4:] == ("zero", "later", "unknown", "fit.nested.r2")
    assert swapped.rows[0][1] == "—"
    assert _compare(tmp_path) == ComparisonTable(_IDENTITY, ())
    with pytest.raises(KeyError):
        _compare(tmp_path, "missing")


@pytest.mark.parametrize(
    ("value", "cells"),
    [
        (
            [{"a": "Q5", "b": {"c": True}}, {}],
            {".a": "0: Q5\n1: —", ".b.c": "0: true\n1: —"},
        ),
        ([1, "two", None], {"": '[1, "two", null]'}),
        ([{"a": 3}, 4], {"": '[{"a": 3}, 4]'}),
        ([], {"": "[]"}),
        ({}, {}),
        (None, {"": "null"}),
    ],
)
def test_nested_values_become_readable_cells(
    tmp_path: Path, value: JsonObject, cells: dict[str, str]
) -> None:
    save_run(tmp_path, "e", "run", summary={"x": value})
    table = _compare(tmp_path, "run")
    assert dict(zip(table.columns[4:], table.rows[0][4:], strict=True)) == {
        f"x{path}": cell for path, cell in cells.items()
    }


def test_several_analysis_files_share_cells_and_a_broken_one_is_skipped(
    tmp_path: Path,
) -> None:
    analysis = save_run(tmp_path, "e", "run", summary={"value": 1}) / "analysis"
    (analysis / "second.json").write_text('{"summary": {"value": 2, "later": null}}')
    (analysis / "broken.json").write_text("{")
    table = _compare(tmp_path, "run")
    assert table.columns == (*_IDENTITY, "value", "later")
    assert table.rows[0][4:] == (
        "analysis.json: 1\nsecond.json: 2",
        "second.json: null",
    )
