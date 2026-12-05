"""Controller setup shared by the offline Form and Run tools."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from shutil import copytree
from typing import TYPE_CHECKING

import yaml

from tools._experiment_wall_time_inputs import FixturePoint, Sources

if TYPE_CHECKING:
    from qtpy.QtCore import QCoreApplication
    from zcu_tools.gui.app.measure import Registry
    from zcu_tools.gui.app.measure.controller import Controller
    from zcu_tools.simulators.ftf.config import FTFSettings

WALL_TIME_DATA_DIR = Path(__file__).resolve().parent / "data" / "experiment_wall_time"


@dataclass(frozen=True)
class SimulationOptions:
    """Set the FTF worker count and optionally transform its loaded settings.

    configure takes the settings read from the fixture and returns the settings
    to use for this environment. None keeps the loaded settings unchanged.
    """

    workers: int = 1
    configure: Callable[[FTFSettings], FTFSettings] | None = None


def headless_application() -> QCoreApplication:
    """Reuse or create the Qt application on the owner thread, without a view."""
    from qtpy.QtCore import QCoreApplication

    return QCoreApplication.instance() or QCoreApplication([])


def register_lab() -> Registry:
    """Register lab component types and return a fresh registry of lab adapters."""
    from zcu_tools.gui.app.measure import Registry
    from zcu_tools.resources.entry.registry import component_registry

    from zcu_lab.assembly import lab_definitions

    # ADR-0072: lab declarations enter only through the assembly callbacks.
    lab = lab_definitions()
    lab.register_components(component_registry)
    registry = Registry(templates=lab.templates)
    lab.register_experiments(registry)
    return registry


_DEFAULT_SIMULATION = SimulationOptions()


def _finish_controller(
    ctrl: Controller, cleanup: ExitStack, retained: list[ExitStack]
) -> None:
    try:
        ctrl.finish_close()
    except TimeoutError:
        # An idle operation registry is not a successful background drain.
        pending = cleanup.pop_all()
        pending.callback(ctrl.finish_close)
        retained.append(pending)
        raise


def open_controller(
    registry: Registry,
    sources: Sources,
    project: Path,
    cleanup: ExitStack,
    retained: list[ExitStack],
    *,
    simulation: SimulationOptions = _DEFAULT_SIMULATION,
) -> Controller:
    """Copy the fixture to a new writable project and install a simulated SoC.

    The caller holds the Qt application and owns cleanup. The Controller closes
    before FTF; if it fails to drain, pending callbacks move to retained so the
    caller's resources stay alive. Setup errors propagate. No entry or tab is
    opened and no hardware is contacted.
    """
    from zcu_tools.gui.app.measure import State
    from zcu_tools.gui.app.measure.adapter import SessionEnv
    from zcu_tools.gui.app.measure.controller import Controller
    from zcu_tools.gui.event_bus import BaseEventBus
    from zcu_tools.program import build_soccfg
    from zcu_tools.simulators.ftf.config import load_ftf
    from zcu_tools.simulators.ftf.environment import ftf

    copytree(sources.fixture, project)
    soccfg = build_soccfg(yaml.safe_load(sources.board.read_text(encoding="utf-8")))
    settings = load_ftf(sources.settings)
    if simulation.configure is not None:
        settings = simulation.configure(settings)
    env = ftf(settings, soccfg=soccfg, workers=simulation.workers, time_scale=0.0)
    cleanup.callback(env.close)
    try:
        ctrl = Controller(
            state=State(SessionEnv(parameters=None, soc=None, soccfg=None)),
            registry=registry,
            view=None,
            bus=BaseEventBus(),
            project_root=str(project),
            device_registry=env.devices,
            driver_factory=env.create_device,
        )
    except Exception:
        env.devices.close_all_devices()
        raise
    cleanup.callback(_finish_controller, ctrl, cleanup, retained)
    ctrl.session_services.soc_connection.install_soc(env.soc, env.soccfg)
    return ctrl


def read_fixture_point(sources: Sources) -> FixturePoint:
    """Read the entry and point from the fixture metadata, ignoring wall-time scenes.

    I/O and invalid or missing fixture labels raise without opening an entry.
    """
    return FixturePoint.model_validate_json(sources.manifest.read_bytes())


def use_fixture_point(ctrl: Controller, entry: str, point: str) -> None:
    """Open the named fixture entry and use its point; propagate setup errors."""
    from zcu_tools.gui.session.context_types import EntryRequest

    ctrl.entry_control.open_entry(EntryRequest(entry))
    ctrl.entry_control.use_point(point)
