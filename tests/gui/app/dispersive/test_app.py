"""The dispersive composition root does not expose remote control."""

import pytest
from zcu_tools.gui.app.dispersive.app import DispersiveGuiBehavior
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.remote.rpc_endpoint import ControlOptions

from tests._lab import synthetic_lab
from tests.gui.app._assembly import assembled_controller


def test_assemble_rejects_control_options(qapp) -> None:
    behavior = DispersiveGuiBehavior(synthetic_lab())
    control = ControlOptions(port=9999, app_slug="dispersive")
    with (
        pytest.raises(ValueError, match="does not support remote control"),
        assembled_controller(behavior, Controller, qapp=qapp, control=control),
    ):
        pass
