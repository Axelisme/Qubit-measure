"""Headless tests for parsing and editing transition pairs."""

from __future__ import annotations

import pytest
from qtpy.QtWidgets import QFormLayout, QLineEdit
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.gui.app.fluxdep.ui.transitions_form import (
    TransitionsForm,
    format_pairs,
    parse_pairs,
)

# --- pure parse/format -----------------------------------------------------


def test_parse_pairs_basic():
    assert parse_pairs("(0,1),(0,2)") == [(0, 1), (0, 2)]


def test_parse_pairs_with_spaces():
    assert parse_pairs(" (0, 1) , (1, 3) ") == [(0, 1), (1, 3)]


def test_parse_pairs_empty():
    assert parse_pairs("") == []
    assert parse_pairs("   ") == []


def test_parse_pairs_malformed_raises():
    with pytest.raises(ValueError, match="transition pair must be 'i,j'"):
        parse_pairs("(0,1,2)")
    with pytest.raises(ValueError, match="transition pair must be integers"):
        parse_pairs("(a,b)")


def test_format_pairs_roundtrip():
    pairs = [(0, 1), (1, 3), (2, 4)]
    assert parse_pairs(format_pairs(pairs)) == pairs


# --- widget ----------------------------------------------------------------


def test_form_get_transitions_drops_empty(qapp):
    form = TransitionsForm()
    form.set_transitions(TransitionDict({"mirror": [(0, 2)]}))
    form.set_transitions(TransitionDict({"transitions": [(0, 1)]}))
    t = form.get_transitions()
    assert t == {"transitions": [(0, 1)]}
    form.deleteLater()


def test_dynamic_row_disconnects_before_deletion(qapp, monkeypatch):
    form = TransitionsForm()
    form.set_transitions(TransitionDict({"transitions2": [(0, 1)]}))
    remove_row = QFormLayout.removeRow
    removed_connections: list[int] = []

    def observe_removal(layout, row):
        if isinstance(row, QLineEdit):
            removed_connections.append(row.receivers(row.textChanged))
        remove_row(layout, row)

    # The form emits only edit events; Qt's removal seam exposes disconnect order.
    monkeypatch.setattr(QFormLayout, "removeRow", observe_removal)
    try:
        form.set_transitions(TransitionDict())
        assert removed_connections == [0]
        assert form.get_transitions() == {}
    finally:
        form.close()
        form.deleteLater()


def test_form_set_then_get_roundtrip(qapp):
    form = TransitionsForm()
    src = TransitionDict({"transitions": [(0, 1), (1, 2)], "mirror": [(0, 2)]})
    form.set_transitions(src)
    out = form.get_transitions()
    assert out["transitions"] == [(0, 1), (1, 2)]
    assert out["mirror"] == [(0, 2)]
    form.deleteLater()
