"""Reading, describing and editing a tab's draft over RPC."""

from dataclasses import dataclass, replace
from typing import Annotated
from unittest.mock import MagicMock

import pytest
from pydantic import Field, JsonValue, field_validator
from zcu_tools.cfg_model import (
    ConfigBase,
    ConstWaveformCfg,
    Expr,
    FieldMeta,
    PulseCfg,
    PulseSpec,
    Range,
    Slot,
)
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.registry import RegisteredAdapter
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.form import FormInput
from zcu_tools.gui.form_adapter import FixedElements, Form, FormContext

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg

from ._point_application import PointApplication

type Path = list[str | int]


class Tone(ConfigBase):
    name: Annotated[str, FieldMeta(readonly=True)]
    freq: float

    @field_validator("freq")
    @classmethod
    def require_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("frequency must be positive")
        return value


class Channel(ConfigBase):
    gain: float


class DraftCfg(SampleCfg):
    """One field for each kind of input a draft can hold; required starts unset."""

    required: float = Field(allow_inf_nan=False)
    nullable: float | None = None
    samples: tuple[complex, ...] = (1 + 2j, 3 - 4j)
    mapping: dict[str, list[int]] = Field(default_factory=dict)
    tones: Annotated[list[Tone], FieldMeta(element_label="name")]
    slots: list[Channel]
    pulse: PulseCfg | None = None


def make_form(ctx: FormContext) -> Form[DraftCfg]:
    del ctx
    return Form(
        DraftCfg,
        {
            "sweep": Range(1.0, 2.0, expts=3),
            "tones": [
                {"name": "A", "freq": Expr("50 + 50")},
                {"name": "B", "freq": 200.0},
            ],
            "slots": [{"gain": 0.1}],
            "pulse": Slot("Q1.pi"),
        },
        fixed_elements=(FixedElements(("slots",)),),
    )


@pytest.fixture
def application_adapters() -> dict[str, RegisteredAdapter]:
    spec = replace(SampleAdapter.spec, cfg_type=DraftCfg)
    return {
        "draft": Adapter(
            spec=spec, make_form=make_form, run=SampleAdapter.run, guide=None
        )
    }


@dataclass
class Draft:
    """The draft of one open tab."""

    app: PointApplication
    tab: str

    @property
    def target(self) -> dict[str, object]:
        return {"kind": "tab", "tab_id": self.tab}

    def read(self, *path: str | int) -> dict[str, object]:
        params = {"target": self.target, "path": list(path)}
        return self.app.result("draft.read", params)

    def describe(self, *path: str | int) -> dict[str, object]:
        params = {"target": self.target, "path": list(path)}
        return self.app.result("draft.describe", params)

    def edit(self, *ops: dict[str, object]) -> dict[str, object]:
        return self.app.result("draft.edit", {"target": self.target, "ops": list(ops)})

    def refuse(self, *ops: dict[str, object]) -> dict[str, object]:
        return self.app.refusal("draft.edit", {"target": self.target, "ops": list(ops)})


@pytest.fixture
def draft(application: PointApplication) -> Draft:
    application.open_entry()
    application.result("point.new", {"label": "base"})
    context = application.controller.context_control
    context.add_component("Q1", "fake/drive/a", {}, point="base")
    context.set_module(
        require_target(capture_focus(context)),
        "Q1.pi",
        PulseSpec(
            ch=0, nqz=1, freq=100.0, gain=0.2, waveform=ConstWaveformCfg(length=0.1)
        ),
    )
    tab = application.result("tab.new", {"adapter_name": "draft"})["tab_id"]
    assert isinstance(tab, str)
    return Draft(application, tab)


def leaf(path: Path, value: object) -> dict[str, object]:
    return {"path": path, "value": value}


MISSING = [{"path": ["required"], "message": "Field required"}]
SAMPLES = [{"__complex__": [1.0, 2.0]}, {"__complex__": [3.0, -4.0]}]


def test_read_returns_input_values_and_errors_with_full_paths(draft: Draft) -> None:
    root = draft.app.result("draft.read", {"target": draft.target})
    assert root == draft.read()
    assert (root["path"], root["errors"]) == ([], MISSING)
    given, values = root["input"], root["values"]
    assert isinstance(given, dict) and isinstance(values, list)
    assert "required" not in given
    assert (given["pulse"], given["samples"]) == ("Q1.pi", SAMPLES)
    assert leaf(["samples"], SAMPLES) in values
    # A library reference is one leaf until it is made inline.
    assert leaf(["pulse"], "Q1.pi") in values

    tone = draft.read("tones", 0)
    assert tone == {
        "path": ["tones", 0],
        "input": {"name": "A", "freq": {"expr": "50 + 50"}},
        "values": [leaf(["tones", 0, "name"], "A"), leaf(["tones", 0, "freq"], 100.0)],
        "errors": [],
    }


def test_read_shows_the_value_that_will_be_used_beside_the_input(draft: Draft) -> None:
    draft.edit(
        leaf(["sweep"], {"kind": "linrange_step", "start": 0, "stop": 1, "step": 0.3})
    )
    stop = draft.read("sweep", "stop")
    assert stop["input"] == 1
    assert stop["values"] == [leaf(["sweep", "stop"], pytest.approx(0.9))]


def test_describe_lists_one_layer_and_where_a_value_comes_from(draft: Draft) -> None:
    pulse = draft.describe("pulse")
    target, selector = pulse["target"], pulse["selector"]
    assert isinstance(target, dict) and isinstance(selector, dict)
    assert (pulse["path"], pulse["input"], selector["mode"]) == (
        ["pulse"],
        "Q1.pi",
        "key",
    )
    assert "Q1.pi" in [option["label"] for option in target["options"]]

    gain = draft.describe("pulse", "gain")
    assert isinstance(gain["target"], dict) and gain["target"]["kind"] == "number"
    assert gain | {"target": None} == {
        "path": ["pulse", "gain"],
        "target": None,
        "children": [],
        "input_present": False,
        "input": None,
        "value": 0.2,
        "value_status": "available",
        "errors": [],
        "selector": None,
        "source": {
            "selector_path": ["pulse"],
            "key": "Q1.pi",
            "source_kind": "module",
            "spec_path": ["gain"],
        },
        "readonly": True,
    }
    tones = draft.describe("tones")["target"]
    assert isinstance(tones, dict)
    assert tones["elements"] == [
        {"index": 0, "name": "A", "path": ["tones", 0]},
        {"index": 1, "name": "B", "path": ["tones", 1]},
    ]


def test_describe_tells_an_unset_field_from_an_explicit_null(draft: Draft) -> None:
    draft.edit(leaf(["nullable"], None))
    unset, null = draft.describe("required"), draft.describe("nullable")
    assert (unset["input_present"], unset["input"]) == (False, None)
    assert (null["input_present"], null["input"]) == (True, None)
    assert (unset["errors"], null["errors"]) == (MISSING, [])


def test_edits_run_in_order_until_one_is_refused(draft: Draft) -> None:
    view = draft.app.remote.render_view
    assert isinstance(view, MagicMock)
    view.select_tab_pane.reset_mock()
    bad: Path = ["pulse", "missing"]

    error = draft.refuse(
        {"path": ["pulse"], "command": "to_inline"},
        {"path": ["pulse", "waveform"], "select": "Inline: gauss"},
        leaf(["pulse", "gain"], {"expr": "1 / 0"}),
        leaf(bad, 1),
        leaf(["gain"], 0.9),
    )

    assert (error["code"], error["reason"]) == ("invalid_params", "form_path")
    assert "ops[3]" in str(error["message"])
    assert error["data"] == {"path": bad, "form_path": bad, "edit_index": 3}
    pulse = draft.read("pulse")
    given, values = pulse["input"], pulse["values"]
    assert isinstance(given, dict) and isinstance(values, list)
    assert (given["freq"], given["gain"]) == (100.0, {"expr": "1 / 0"})
    assert given["waveform"]["style"] == "gauss"
    assert leaf(["pulse", "freq"], 100.0) in values
    assert ["pulse"] not in [row["path"] for row in values]
    assert draft.read("gain")["input"] == 0.1
    view.select_tab_pane.assert_called_once_with(draft.tab, "run")


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (leaf(["tones", 0, "name"], "C"), "readonly"),
        (leaf(["slots"], []), "form_structure"),
        ({"path": ["sweep"], "select": "no such label"}, None),
        ({"path": ["gain"], "value": 1, "select": "x"}, "form_structure"),
        ({"value": 1}, "form_structure"),
    ],
    ids=["readonly", "fixed-count", "unknown-label", "two-actions", "no-path"],
)
def test_refused_first_edit_leaves_the_draft_and_the_view_alone(
    draft: Draft, op: dict[str, object], reason: str | None
) -> None:
    view = draft.app.remote.render_view
    assert isinstance(view, MagicMock)
    view.select_tab_pane.reset_mock()
    before = draft.read()

    error = draft.refuse(op)

    assert error["code"] == "invalid_params"
    assert reason is None or error["reason"] == reason
    data = error["data"]
    assert isinstance(data, dict)
    assert (data["path"], data["edit_index"]) == (op.get("path"), 0)
    assert draft.read() == before
    assert draft.edit() == {"changed": False, "errors": MISSING}
    view.select_tab_pane.assert_not_called()


def test_sweep_can_be_replaced_whole_or_switched_by_its_label(draft: Draft) -> None:
    centre = {"kind": "center", "center": 10.0, "span": 2.0, "n": 3}
    assert draft.edit(leaf(["sweep"], centre)) == {"changed": True, "errors": MISSING}
    assert draft.read("sweep")["input"] == centre

    draft.edit({"path": ["sweep"], "select": "Start / Stop / Step"})
    switched = draft.read("sweep")["input"]
    assert isinstance(switched, dict)
    assert (switched["start"], switched["stop"], switched["step"]) == (9.0, 11.0, 1.0)


@pytest.mark.parametrize(
    ("path", "value", "error_path", "message"),
    [
        (["tones", 1, "freq"], -1, ["tones", 1, "freq"], "must be positive"),
        (["required"], "nan", ["required"], "finite"),
        (["mapping"], {"a.b": [1, "bad"]}, ["mapping", "a.b", 1], "integer"),
    ],
)
def test_unusable_value_stays_in_the_draft_with_its_error_and_stops_the_run(
    draft: Draft, path: Path, value: object, error_path: Path, message: str
) -> None:
    edited = draft.edit(leaf(["required"], 1.0), leaf(path, value))

    errors = draft.read(*path)["errors"]
    assert isinstance(errors, list)
    [error] = errors
    assert edited == {"changed": True, "errors": [error]}
    assert error["path"] == error_path and message in error["message"]
    assert draft.read(*path)["input"] == value
    if error_path != path:
        # The error points inside one input value, which is edited as a whole.
        params = {"target": draft.target, "path": error_path}
        refused = draft.app.refusal("draft.read", params)
        assert refused["data"] == {"form_path": error_path}
    assert draft.app.refusal("tab.run_start", {"tab_id": draft.tab})["code"] == (
        "precondition_failed"
    )
    assert draft.app.result("operation.active", {})["operations"] == []


@pytest.mark.parametrize(
    "path",
    [["gain", "x"], ["sweep", True], ["tones", "1"], ["tones", -1], ["tones", 2], "x"],
)
def test_path_that_names_no_field_is_returned_as_it_was_sent(
    draft: Draft, path: object
) -> None:
    for method in ("draft.read", "draft.describe"):
        error = draft.app.refusal(method, {"target": draft.target, "path": path})
        assert (error["code"], error["reason"]) == ("invalid_params", "form_path")
        assert error["data"] == {"form_path": path}


def test_address_that_names_no_draft_is_refused(draft: Draft) -> None:
    for target in (
        {"kind": "unknown"},
        {"kind": "tab"},
        {"kind": "tab", "tab_id": "missing"},
        {**draft.target, "form": "plan"},
        {"kind": "workflow", "tab_id": "missing", "form": "plan"},
        {"kind": "workflow", "tab_id": "missing", "form": "wrong"},
        {"kind": "writeback", "tab_id": draft.tab, "pane": "analysis"},
    ):
        error = draft.app.refusal("draft.read", {"target": target})
        assert error["code"] == "invalid_params", target


def test_busy_tab_or_lost_control_blocks_edits_but_not_reads(draft: Draft) -> None:
    before, described = draft.read(), draft.describe("gain")
    draft.app.state.set_tab_running(draft.tab, running=True)
    assert draft.refuse(leaf(["gain"], 0.5))["reason"] == "mutation_blocked"
    other = Draft(draft.app, draft.app.open_tab("draft"))
    assert other.edit(leaf(["gain"], 0.3))["changed"] is True
    draft.app.result("control.release", {})
    assert draft.refuse(leaf(["gain"], 0.5))["reason"] == "not_holder"
    assert (draft.read(), draft.describe("gain")) == (before, described)
    draft.app.state.set_tab_running(draft.tab, running=False)


def test_dangling_module_blocks_edits_of_other_fields(draft: Draft) -> None:
    owner = draft.app.controller.cfg_resources.lookup(draft.tab)
    gone: JsonValue = {"type": "ref", "name": "Q1.gone"}
    owner.restore_input(
        FormInput(owner.input.model, {**owner.input.data, "pulse": gone})
    )
    before = draft.read()
    assert "Q1.gone" in str(before["errors"])

    error = draft.refuse(leaf(["gain"], 0.75))

    assert (error["code"], error["reason"]) == ("invalid_params", "form_source")
    assert "'Q1.gone' is not in the captured library" in str(error["message"])
    assert draft.read() == before


def test_bug_in_a_form_is_not_reported_as_a_bad_path(
    draft: Draft, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(resource: TabFormResource, path: object) -> None:
        raise ValueError("bug in the form's own code")

    # Correct code has no input that reaches this failure.
    monkeypatch.setattr(TabFormResource, "read_recipe_field", fail)
    params = {"target": draft.target, "path": ["gain"]}
    assert draft.app.refusal("draft.describe", params) == {
        "code": "controller_error",
        "message": "bug in the form's own code",
    }
