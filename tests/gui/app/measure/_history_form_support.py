"""Source-dependent native history for tab-owner contract and UI scenarios."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from zcu_tools.cfg_model import PulseCfg, PulseSpec, Template
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.resources.entry import component_registry
from zcu_tools.resources.entry.schema import ComponentSchema

from tests.experiment._saving_support import SavingCfg
from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._native_save_support import SavingAdapter
from tests.gui.app.measure._record_support import require_target


class HistorySource(ComponentSchema):
    """A synthetic library namespace without calibration fields."""


class HistoryCfg(SavingCfg):
    """Allow template binding to fail after a successful factory invocation."""

    pulse: PulseCfg | None = None


def source_dependent_form(ctx: FormContext) -> Form[SavingCfg]:
    """Require a captured library source, never the historical native cfg."""
    if ctx.has("$history.pulses.template"):
        return Form(HistoryCfg, {"pulse": Template("missing")})
    if not ctx.has("$history.pulses.history"):
        if ctx.has("$history.pulses.retry"):
            raise ValueError("factory: replacement source is still missing")
        raise ValueError("factory: history_source is missing")
    return Form(SavingCfg, {"gain": 0.25})


SourceDependentAdapter = Adapter(
    spec=SavingAdapter.spec,
    make_form=source_dependent_form,
    run=SavingAdapter.run,
    guide=None,
)


def install_history_context(ctrl: Controller) -> None:
    """Select a synthetic point with the alias needed by the history adapter."""
    ctrl.entry_control.new_entry(EntryRequest("current"))
    ctrl.entry_control.new_point(PointCreateRequest("p", "", CommandOrigin("gui")))
    point = ctrl.context_control.current_point_label()
    ctrl.context_control.add_component("Q1", "history/source", {}, point=point)
    ctrl.context_control.apply_aliases({"history": "Q1"}, point=point)


def publish_history_pulse(ctrl: Controller, name: str) -> None:
    """Publish a named pulse to the installed history point's Q1 library."""
    ctrl.context_control.set_module(
        require_target(capture_focus(ctrl.context_control)),
        f"Q1.pulses.{name}",
        PulseSpec(ch=0, nqz=1, freq=100.0, gain=0.25, waveform="Q1.waveforms.flat"),
    )


@contextmanager
def history_controller(
    root: Path, *, registry: Registry | None = None
) -> Generator[Controller]:
    """Compose real application owners with only the synthetic adapter catalog."""
    component_registry.register("history/source", HistorySource)
    try:
        registry = registry if registry is not None else Registry()
        registry.register("history", SourceDependentAdapter)
        ctrl = Controller(
            State(SessionEnv(parameters=None, soc=None, soccfg=None)),
            registry,
            None,
            BaseEventBus(),
            project_root=str(root),
        )
        try:
            yield ctrl
        finally:
            ctrl.close()
    finally:
        component_registry.unregister("history/source")
