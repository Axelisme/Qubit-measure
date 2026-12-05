"""Discover persistent templates without an opened entry."""

from pathlib import Path

from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec, TemplateDef
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.types import SessionEnv

from tests.gui.app.measure.remote._helpers import dispatch_handler


def test_template_discovery_preserves_kind_and_name_suggestion(qapp, tmp_path: Path):
    templates = {
        "probe": TemplateDef(PulseSpec, "Probe", {}, "probe"),
        "envelope": TemplateDef(ConstWaveformCfg, "Envelope", {"length": 0.5}),
    }
    controller = Controller(
        State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        Registry(templates=templates),
        None,
        BaseEventBus(),
        project_root=str(tmp_path),
    )
    try:
        assert dispatch_handler(controller, "context.ml_list_roles", {}) == {
            "roles": [
                {
                    "role_id": "probe",
                    "label": "Probe",
                    "item_kind": "module",
                    "default_name": "probe",
                },
                {
                    "role_id": "envelope",
                    "label": "Envelope",
                    "item_kind": "waveform",
                    "default_name": "",
                },
            ]
        }
    finally:
        controller.close()
