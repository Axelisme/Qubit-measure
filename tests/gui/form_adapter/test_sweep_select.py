"""Sweep selection computes the target fields and keeps the scanned points."""

import pytest
from pydantic import JsonValue
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.gui.form import FormEnv, FormErrors, FormInput, FormModel, FormState
from zcu_tools.gui.form_adapter import (
    Form,
    LogicalEdit,
    SweepInput,
    prepare_logical_selection,
)
from zcu_tools.program.v2.sweep import SweepCfg


class SweepPlan(ConfigBase):
    sweep: SweepCfg
    other: float


class SweepGroup(ConfigBase):
    items: list[SweepPlan]


class HandwrittenSweep(FormModel):
    sweep: SweepInput
    other: float


@pytest.fixture(params=["generated", "indexed", "handwritten"])
def sweep_state(request):
    env = FormEnv()
    raw: dict[str, JsonValue] = {
        "sweep": {"kind": "linrange", "start": 10, "stop": 14, "n": 3},
        "other": {"expr": "1 / 0"},
    }
    if request.param == "indexed":
        model = Form(SweepGroup, {}).model
        data: dict[str, JsonValue] = {"items": [raw, raw.copy()]}
        path = ("items", 1, "sweep")
    else:
        model = (
            HandwrittenSweep
            if request.param == "handwritten"
            else Form(SweepPlan, {}).model
        )
        data = raw
        path = ("sweep",)
    return FormState(FormInput(model, data)), path, env


def replace_sweep(data, path, value):
    """Return detached expected input with only the mounted sweep replaced."""
    if len(path) == 1:
        data["sweep"] = value
    else:
        data["items"][1]["sweep"] = value
    return data


REPRESENTATIONS = [
    {"kind": "linrange", "start": 10, "stop": 14, "n": 3},
    {"kind": "center", "center": 12, "span": 4, "n": 3},
    {"kind": "linrange_step", "start": 10, "stop": 14, "step": 2},
    {"kind": "center_step", "center": 12, "span": 4, "step": 2},
]


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (source, target)
        for source in REPRESENTATIONS
        for target in REPRESENTATIONS
        if source != target
    ],
    ids=lambda raw: raw["kind"],
)
def test_select_converts_both_dimensions_and_roundtrips(sweep_state, source, target):
    state, path, env = sweep_state
    state.write({path: source}, env)
    before, base = state.input, state.base
    events = []
    state.subscribe(lambda: events.append("changed"))
    state.select(path, {"kind": target["kind"]}, env)
    assert state.input.data == replace_sweep(before.data, path, target)
    assert events == ["changed"]
    state.select(path, {"kind": source["kind"]}, env)
    assert state.input.data == before.data
    assert state.base.same_as(base)
    assert events == ["changed", "changed"]


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        pytest.param(
            {"kind": "linrange", "start": {"expr": "5 + 5"}, "stop": 14, "n": 3},
            "center",
            {"center": 12, "span": 4, "n": 3},
            id="expression-is-computed",
        ),
        pytest.param(
            {"kind": "linrange", "start": {"expr": "5 + 5"}, "stop": 14, "n": 3},
            "linrange_step",
            {"start": {"expr": "5 + 5"}, "stop": 14, "step": 2},
            id="shared-expression-stays-typed",
        ),
        pytest.param(
            {"kind": "linrange", "start": {"expr": "1 / 0"}, "stop": 14, "n": 3},
            "center",
            {"n": 3},
            id="failed-expression-empties-both-coordinates",
        ),
        pytest.param(
            {"kind": "linrange", "stop": 14, "n": {"expr": "2 + 2"}},
            "center",
            {"n": {"expr": "2 + 2"}},
            id="missing-start-keeps-sampling",
        ),
        pytest.param(
            {"kind": "linrange", "start": "bad", "stop": 14, "n": 3},
            "linrange_step",
            {"start": "bad", "stop": 14},
            id="invalid-start-stays-where-it-is-shared",
        ),
        pytest.param(
            {"kind": "linrange", "start": 10, "stop": 14, "n": {"expr": "3"}},
            "center_step",
            {"center": 12, "span": 4, "step": 2},
            id="both-dimensions",
        ),
        pytest.param(
            {"kind": "linrange", "start": 10, "stop": 14, "n": {"expr": "1 / 0"}},
            "center_step",
            {"center": 12, "span": 4},
            id="failed-count-empties-only-step",
        ),
        pytest.param(
            {"kind": "linrange", "start": 10, "stop": 14, "n": 10**309},
            "center_step",
            {"center": 12, "span": 4},
            id="count-overflow-empties-only-step",
        ),
        pytest.param(
            {"kind": "linrange", "start": 10, "stop": 14, "n": 1},
            "linrange_step",
            {"start": 10, "stop": 14},
            id="single-point-with-span-has-no-step",
        ),
        pytest.param(
            {"kind": "linrange", "start": 10, "stop": 10, "n": 3},
            "center_step",
            {"center": 10, "span": 0},
            id="several-points-without-span-have-no-step",
        ),
        pytest.param(
            {"kind": "linrange", "start": -1e308, "stop": 1e308, "n": 3},
            "center",
            {"center": 0, "n": 3},
            id="span-overflow-keeps-center",
        ),
        pytest.param(
            {"kind": "linrange_step", "start": 10, "stop": 14, "step": -2},
            "center",
            {"center": 12, "span": 4},
            id="wrong-direction-has-no-count",
        ),
        pytest.param(
            {"kind": "linrange_step", "start": 0, "stop": 10, "step": 3},
            "center",
            {"center": 4.5, "span": 9, "n": 4},
            id="count-uses-the-scanned-interval",
        ),
        pytest.param(
            {"kind": "center_step", "center": 12, "span": 4, "step": 1.5},
            "linrange",
            {"start": 10, "stop": 13, "n": 3},
            id="scanned-interval-keeps-its-start",
        ),
        pytest.param(
            {"kind": "center_step", "center": 12, "span": 4, "step": {"expr": "1/0"}},
            "linrange_step",
            {"start": 10, "stop": 14, "step": {"expr": "1/0"}},
            id="coordinates-ignore-invalid-step",
        ),
        pytest.param(
            {"kind": "center", "span": 6, "n": 4},
            "center_step",
            {"span": 6, "step": 2},
            id="step-needs-no-center",
        ),
        pytest.param(
            {"kind": "center_step", "center": {"expr": "1/0"}, "span": 10, "step": 3},
            "center",
            {"span": 9, "n": 4},
            id="shortened-interval-needs-a-center",
        ),
        pytest.param(
            {"kind": "linrange", "start": 10, "stop": 10, "n": 1},
            "center_step",
            {"center": 10, "span": 0, "step": 0},
            id="single-point",
        ),
        pytest.param(
            {"kind": "center_step", "center": 10, "span": 0, "step": 0},
            "linrange",
            {"start": 10, "stop": 10, "n": 1},
            id="single-point-back",
        ),
    ],
)
def test_select_fills_what_can_be_computed_and_leaves_the_rest_empty(
    sweep_state, source, target, expected
):
    state, path, env = sweep_state
    state.write({path: source}, env)
    before, base = state.input, state.base
    events = []
    state.subscribe(lambda: events.append("changed"))
    state.select(path, {"kind": target}, env)
    assert state.input.data == replace_sweep(
        before.data, path, {"kind": target, **expected}
    )
    assert state.base.same_as(base)
    assert events == ["changed"]


@pytest.mark.parametrize(
    "route",
    [["center_step"], ["center", "center_step"], ["linrange_step", "center_step"]],
    ids=lambda route: "-".join(route),
)
def test_sweep_without_count_converts_the_same_in_one_or_two_switches(
    sweep_state, route
):
    state, path, env = sweep_state
    state.write({path: {"kind": "linrange", "start": 10, "stop": 4}}, env)
    before = state.input
    for kind in route:
        state.select(path, {"kind": kind}, env)
    assert state.input.data == replace_sweep(
        before.data, path, {"kind": "center_step", "center": 7, "span": -6}
    )


@pytest.mark.parametrize("target", ["linrange", "center", "center_step"])
def test_step_sweep_scans_the_same_points_after_switching(target):
    env = FormEnv()
    form = Form(SweepPlan, {})
    state = FormState(
        FormInput(
            form.model,
            {
                "sweep": {"kind": "linrange_step", "start": 0, "stop": 10, "step": 3},
                "other": 1,
            },
        )
    )
    state.select(("sweep",), {"kind": target}, env)
    result = state.result(env)
    assert not isinstance(result, FormErrors)
    cfg = form.to_cfg(result, env)
    assert not isinstance(cfg, FormErrors)
    assert cfg.sweep == SweepCfg(start=0, stop=9, expts=4, step=3)


def test_describe_and_logical_select_share_field_title_labels(sweep_state):
    state, path, env = sweep_state
    target = state.describe(path, env).target
    assert target is not None and target.options is not None
    assert target.selector == "menu"
    assert {option.label: option.value["kind"] for option in target.options} == {
        "Start / Stop / Expts": "linrange",
        "Center / Span / Expts": "center",
        "Start / Stop / Step": "linrange_step",
        "Center / Span / Step": "center_step",
    }
    for option in target.options:
        logical = prepare_logical_selection(state.input, path, option.label, env)
        direct = FormState(state.input)
        direct.select(path, option.value, env)
        assert logical.input.same_as(direct.input)


def test_nullable_generated_sweep_converts_and_disables():
    class OptionalPlan(ConfigBase):
        sweep: SweepCfg | None = None

    env = FormEnv()
    state = FormState(Form(OptionalPlan, {}).default_input(env))
    state.select(("sweep",), {"kind": "linrange"}, env)
    assert state.input.data == {"sweep": {"kind": "linrange"}}
    state.write({("sweep", "start"): 10, ("sweep", "stop"): 4}, env)
    state.select(("sweep",), {"kind": "center"}, env)
    assert state.input.data == {"sweep": {"kind": "center", "center": 7, "span": -6}}
    state.select(("sweep",), None, env)
    assert state.input.data == {"sweep": None}


def test_reselect_active_branch_keeps_invalid_raw(sweep_state):
    state, path, env = sweep_state
    source = {"kind": "center_step", "center": {"expr": "12"}, "span": "bad"}
    state.write({path: source}, env)
    before = state.input
    state.select(path, {"kind": "center_step"}, env)
    assert state.input.data == before.data


def test_complete_logical_sweep_edit_does_not_require_old_draft_to_convert():
    env = FormEnv()
    form = Form(SweepPlan, {})
    state = FormState(
        FormInput(form.model, {"sweep": {"kind": "center", "span": "bad"}})
    )
    before = state.input
    replacement: dict[str, JsonValue] = {
        "kind": "linrange",
        "start": {"expr": "10"},
        "stop": 14,
        "n": 3,
    }
    candidate = form.prepare_logical_edits(
        state.input, (LogicalEdit(("sweep",), replacement),), env
    )
    assert state.input.same_as(before)
    state.install_input(candidate.input)
    assert state.input.data == {"sweep": replacement}
