"""Module metadata block lifetime through a host's public close path."""

from collections.abc import Iterator

import pytest
from qtpy.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
from zcu_tools.cfg_model import ModuleMetadata
from zcu_tools.gui.widgets.module_metadata import ModuleMetadataBlock

from tests.gui._user_input import ComponentDriver


@pytest.fixture
def retired_block(
    qapp: QApplication,
) -> Iterator[tuple[ComponentDriver, ComponentDriver]]:
    host = QWidget()
    layout = QVBoxLayout(host)
    status = QLabel("No metadata committed")
    status.setObjectName("host.status")

    def commit(_metadata: ModuleMetadata) -> None:
        status.setText("Metadata committed")

    block = ModuleMetadataBlock(host, commit)
    layout.addWidget(block)
    layout.addWidget(status)
    block.show_entry("pulse", {"note": "original"})
    host.show()
    host.activateWindow()
    qapp.processEvents()
    try:
        ui = ComponentDriver(host)
        ui.click("Edit…")
        popup = ui.dialog("Metadata — pulse")
        block.close()
        yield ui, popup
    finally:
        host.close()
        host.deleteLater()
        qapp.processEvents()


def test_retiring_block_discards_open_popup_without_commit(
    retired_block: tuple[ComponentDriver, ComponentDriver],
) -> None:
    ui, popup = retired_block

    # Try submitting any surviving, visible popup. This must not reach the host.
    if ui.dialogs():
        popup.click("OK")
    assert ui.observe(object_name="host.status").text == "No metadata committed"
    assert not ui.dialogs()
