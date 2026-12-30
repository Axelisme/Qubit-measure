"""The window labels follow the entry and point selected over RPC."""

import logging
from dataclasses import replace

import pytest
from qtpy.QtWidgets import QLabel
from zcu_tools.gui.app.measure.ui.main_window import MainWindow

from ._point_application import PointApplication


def test_active_point_label_and_real_window_follow_published_target_not_aliases(
    application: PointApplication, qapp, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR)
    controller = application.controller
    window = MainWindow(controller, templates=lambda: {})
    previous_view = application.remote.render_view
    application.remote.render_view = window

    def assert_visible_snapshot(entry: str, point: str) -> None:
        snapshot = window.get_view_snapshot()
        assert snapshot["entry_label"] == entry
        assert snapshot["point_label"] == point
        labels = window.findChildren(QLabel)
        assert any(
            label.objectName() == "current_entry" and label.text() == entry
            for label in labels
        )
        assert any(
            label.objectName() == "current_point" and label.text() == point
            for label in labels
        )
        assert (
            application.result("tab.list_all", {})["active_tab_id"]
            == snapshot["active_tab_id"]
        )

    try:
        window.refresh_context_panel()
        assert_visible_snapshot("No entry open", "No point selected")
        assert application.result("state.readiness", {})["point"] is None
        info = application.open_entry()
        assert_visible_snapshot(info.name, "Global")
        context = controller.context_control
        context.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
        context.add_component("Q2", "fake/drive/a", {"rate": 20.0}, point=None)
        assert application.result("state.readiness", {})["point"] is None
        for point in ("base", "next"):
            application.result("point.new", {"label": point, "description": point})
            assert application.result("state.readiness", {})["point"] == point
            assert_visible_snapshot(info.name, point)
            for name in ("Q1", "Q2", ""):
                context.apply_aliases(
                    {"driver": name}, point=context.current_point_label()
                )
                assert application.result("state.readiness", {})["point"] == point
                assert_visible_snapshot(info.name, point)
        assert context.get_entry_info() == info
        application.state.set_context(
            replace(controller.get_session_env(), parameters=None)
        )
        window.refresh_context_panel()
        assert_visible_snapshot(info.name, "No point selected")
        assert not caplog.records, (
            "Entry/point/alias facts must not raise in GUI subscribers"
        )
    finally:
        application.remote.render_view = previous_view
        window.deleteLater()
        qapp.processEvents()
