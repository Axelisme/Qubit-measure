"""Synthetic experiment whose form seeds and validates from fixed device info."""

from collections.abc import Mapping

from pydantic import JsonValue, create_model
from zcu_tools.cfg_model import Range
from zcu_tools.device.fake import FakeDeviceInfo
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.form import FormEnv, FormModel, FormPath
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.session.operation_runner import ExclusionRequest, OperationSpec

from ._synthetic import SampleAdapter, SampleCfg


def _observed_value(env: FormEnv) -> float:
    info = env.devices["bias"]
    if not isinstance(info, FakeDeviceInfo):
        raise TypeError("Expected a synthetic bias source")
    return info.value


class _GainChoices(FormModel):
    @classmethod
    def choices(cls, env: FormEnv, /) -> Mapping[FormPath, tuple[JsonValue, ...]]:
        return {("gain",): (0.1, _observed_value(env))}


def _initial_values(
    env: FormEnv, defaults: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    sweep = defaults["sweep"]
    assert isinstance(sweep, dict)
    sweep["start"] = _observed_value(env)
    return defaults


def _make_form(_ctx: FormContext) -> Form[SampleCfg]:
    form = Form(
        SampleCfg, {"sweep": Range(0.0, 2.0, expts=3)}, initial_values=_initial_values
    )
    form.model = create_model("LiveBiasForm", __base__=(_GainChoices, form.model))
    return form


LiveBiasAdapter = Adapter(
    spec=SampleAdapter.spec, make_form=_make_form, run=SampleAdapter.run, guide=None
)


def other_hardware_operation(kind: str) -> OperationSpec:
    """Describe a lease held by a different tab or device for refusal tests."""
    return OperationSpec(
        kind=kind,
        note="Synthetic hardware activity",
        exclusion=ExclusionRequest(resource_id="other" if kind == "device" else None),
        owner_id="other",
        wants_progress=False,
        cancel_hook=None,
    )
