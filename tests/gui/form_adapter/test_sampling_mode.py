"""Step sweeps project the scanned coordinates without changing the typed ones."""

import pytest
from pydantic import JsonValue
from zcu_tools.cfg_model import ConfigBase, Range
from zcu_tools.gui.form import (
    FormEnv,
    FormErrors,
    FormInput,
    FormState,
)
from zcu_tools.gui.form_adapter import Form, StepCenter, StepRange
from zcu_tools.program.v2.sweep import SweepCfg


class SamplingCfg(ConfigBase):
    sweep: SweepCfg
    other: float = 1


def step_state(start: float = 0, stop: float = 1, *, center: bool = False):
    form = Form(SamplingCfg, {"sweep": Range(start, stop, 5)})
    state = FormState(form.default_input(FormEnv()))
    kind = "center_step" if center else "linrange_step"
    state.select(("sweep",), {"kind": kind}, FormEnv())
    return form, state


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    ("start", "stop", "step", "n", "actual_stop"),
    [
        (0, 1, 0.3, 4, 0.9),
        (0, 1, 0.26, 4, 0.78),
        (0, 0.3, 0.1, 4, 0.3),
        (0, 1, 0.1, 11, 1),
        (1, 0, -0.3, 4, 0.1),
    ],
)
def test_step_projection_preserves_authored_input(
    center, start, stop, step, n, actual_stop
):
    env = FormEnv()
    form, state = step_state(start, stop, center=center)
    state.write({("sweep", "step"): {"expr": str(step)}}, env)
    authored = state.input.to_json()
    preview = state.preview(env)
    assert preview.errors is None
    coord = "center" if center else "stop"
    assert preview.values[("sweep", coord)] == pytest.approx(
        (start + actual_stop) / 2 if center else actual_stop
    )
    if center:
        assert preview.values[("sweep", "span")] == pytest.approx(actual_stop - start)
    result = state.result(env)
    assert not isinstance(result, FormErrors)
    cfg = form.to_cfg(result, env)
    assert not isinstance(cfg, FormErrors)
    assert cfg.sweep.start == start
    assert cfg.sweep.stop == pytest.approx(actual_stop)
    assert cfg.sweep.step == step
    assert cfg.sweep.expts == n
    assert state.input.to_json() == authored


@pytest.mark.parametrize("center", [False, True], ids=["range", "center"])
@pytest.mark.parametrize("descending", [False, True], ids=["ascending", "descending"])
def test_large_offset_step_count_survives_effective_projection(center, descending):
    start, stop, step, actual_stop = (
        (1000000000.5, 1000000000.0, -0.3, 1000000000.2)
        if descending
        else (1000000000.0, 1000000000.5, 0.3, 1000000000.3)
    )
    env = FormEnv()
    form, state = step_state(start, stop, center=center)
    state.write({("sweep", "step"): step}, env)
    authored = state.input.to_json()
    preview = state.preview(env)
    assert preview.errors is None, "A two-point Step sweep must remain valid"
    coordinate = "center" if center else "stop"
    assert preview.values[("sweep", coordinate)] == pytest.approx(
        (start + actual_stop) / 2 if center else actual_stop, rel=0, abs=2e-7
    )
    result = state.result(env)
    assert not isinstance(result, FormErrors)
    sweep = getattr(result, "sweep", None)
    assert isinstance(sweep, StepRange | StepCenter)
    try:
        count = sweep.n
        cfg = form.to_cfg(result, env)
    except ValueError as error:
        pytest.fail(f"Validated two-point Step sweep must lower successfully: {error}")
    assert count == 2
    assert not isinstance(cfg, FormErrors)
    assert cfg.sweep.expts == count
    assert cfg.sweep.start == pytest.approx(start, rel=0, abs=2e-7)
    assert cfg.sweep.stop == pytest.approx(actual_stop, rel=0, abs=2e-7)
    assert cfg.sweep.step == step
    assert state.input.to_json() == authored


@pytest.mark.parametrize("step", [0, -0.1, 2, {"expr": "1 / 0"}])
def test_invalid_step_has_no_result(step: JsonValue):
    _, state = step_state()
    state.write({("sweep", "step"): step}, FormEnv())
    assert state.preview(FormEnv()).errors is not None
    assert isinstance(state.result(FormEnv()), FormErrors)


def test_valid_step_preview_still_projects_when_unrelated_field_is_invalid():
    _, state = step_state()
    state.write({("sweep", "step"): 0.3, ("other",): {"expr": "1 / 0"}}, FormEnv())
    preview = state.preview(FormEnv())
    assert preview.errors is not None
    assert preview.values[("sweep", "stop")] == pytest.approx(0.9)


def test_restored_expression_lowers_and_native_rejects_an_inconsistent_point():
    env = FormEnv()
    form = Form(SamplingCfg, {"sweep": Range(3, 3, 1)})
    state = FormState(form.default_input(env))
    state.select(("sweep",), {"kind": "center"}, env)
    state.write({("sweep", "center"): {"expr": "1 + 2"}}, env)
    restored = FormState(FormInput.from_json(form.model, state.input.to_json()))
    assert restored.input.data == state.input.data
    result = restored.result(env)
    assert not isinstance(result, FormErrors)
    assert form.to_cfg(result, env) == SamplingCfg(
        sweep=SweepCfg(start=3, stop=3, expts=1, step=0)
    )
    restored.write({("sweep", "span"): 2}, env)
    result = restored.result(env)
    assert not isinstance(result, FormErrors)
    assert isinstance(form.to_cfg(result, env), FormErrors)
