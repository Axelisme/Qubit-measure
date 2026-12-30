"""Synchronous Save readiness through the assembled driving seam."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.services.app_services import build_app_services
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler

from tests.gui.app.measure._native_save_support import (
    GUI_ORIGIN,
    native_save_session,
)


@pytest.mark.parametrize("access_state", ("switching", "unavailable", "shutting_down"))
def test_assembled_save_driving_entry_observes_shared_catalog_access(
    access_state: str, tmp_path: Path, qapp: QApplication
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        services = build_app_services(
            state=session.state,
            bus=session.bus,
            registry=Registry(),
            progress_transport=MagicMock(),
            render_host=lambda: None,
            owner_scheduler=QtOwnerScheduler(),
            project_root=str(tmp_path),
        )
        try:
            services.experiment_access.switching = access_state == "switching"
            services.experiment_access.available = access_state != "unavailable"
            services.experiment_access.shutting_down = access_state == "shutting_down"
            before = session.state.get_artifact_snapshots("tab")

            with pytest.raises(FailedPreconditionError, match="unavailable"):
                services.save_control.save_artifacts(
                    "tab", comment="new", origin=GUI_ORIGIN
                )

            assert not (session.entry.database_path / "runs").exists()
            assert not session.state.is_tab_busy("tab")
            assert session.state.get_tab("tab").run.comment == ""
            assert session.state.get_artifact_snapshots("tab") == before
            assert services.handles.live_count() == 0
            services.experiment_access.switching = False
            services.experiment_access.available = True
            services.experiment_access.shutting_down = False
            assert services.save_control.save_artifacts("tab", origin=GUI_ORIGIN)
        finally:
            services.background.quiesce()
            services.background.deleteLater()
            qapp.processEvents()
