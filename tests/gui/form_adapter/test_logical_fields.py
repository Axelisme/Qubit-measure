"""Logical edits and captured Spec observations through the public Form seam."""

from collections.abc import Mapping
from typing import Annotated, Self

import pytest
from pydantic import Field, JsonValue, create_model
from zcu_tools.cfg_model import (
    ArbWaveformCfg,
    ConfigBase,
    ConstWaveformCfg,
    PulseSpec,
    Template,
    TemplateDef,
)
from zcu_tools.gui import form_adapter as adapter
from zcu_tools.gui.form import (
    Display,
    FormEnv,
    FormErrors,
    FormInput,
    FormInputRejected,
    FormModel,
    FormPath,
    FormPathError,
    FormState,
    FormValue,
    InputConverter,
    Option,
    field_error,
)
from zcu_tools.program.v2.modules import PulseCfg
from zcu_tools.program.v2.sweep import SweepCfg
from zcu_tools.resources.context.library import (
    LibrarySnapshot,
    ModuleLibraryDocument,
)

from tests.gui._form_converters import RebuildingForm
from tests.gui.form_adapter._input_models import specialize_input


def test_logical_container_edit_replaces_exact_raw_value_without_merging_defaults():
    definition = adapter.Form(LogicalCfg, {"real": {"module": {"value": 7}}})
    env = FormEnv()
    input = definition.default_input(env)
    candidate = definition.prepare_logical_edits(
        input, (adapter.LogicalEdit(("real", "module"), {}),), env
    )
    assert candidate.input.data["real"] == {"module": {}}
    assert input.data["real"] == {"module": {"value": 7}}
    assert candidate.changed


class RealLeaf(ConfigBase):
    value: int = 2


class RealSection(ConfigBase):
    module: RealLeaf


class LogicalCfg(ConfigBase):
    drive: PulseCfg | None = None
    real: RealSection
    reps: int = Field(default=1, gt=0)
    samples: list[int] = Field(default_factory=list)


def captured() -> FormEnv:
    pulse = PulseSpec(ch=1, nqz=1, freq=4100, gain=0.3, waveform="Q.wave")
    return FormEnv(
        library=LibrarySnapshot(
            ModuleLibraryDocument(
                format="zcu.module-library",
                format_version="3.0",
                components={
                    "Q": {
                        "drive": pulse,
                        "wave": ConstWaveformCfg(length=0.08),
                    }
                },
            )
        )
    )


def object_at(
    data: Mapping[str, JsonValue], path: tuple[str, ...]
) -> dict[str, JsonValue]:
    """Narrow a public authored input subtree for its behavioral assertions."""
    value: JsonValue = dict(data)
    for name in path:
        assert isinstance(value, dict), path
        value = value[name]
    assert isinstance(value, dict), path
    return value


def authored_at(tree: JsonValue, path: FormPath) -> JsonValue:
    """Index authored JSON by a typed path, without splitting literal keys."""
    for part in path:
        match tree, part:
            case dict() as obj, str() as name:
                tree = obj[name]
            case list() as items, int() as index:
                tree = items[index]
            case _:
                raise KeyError(part)
    return tree


@pytest.mark.parametrize("handwritten", [False, True], ids=["measure", "handwritten"])
def test_logical_paths_index_wrapper_free_authored_input(handwritten: bool) -> None:
    env = captured()

    class Tone(ConfigBase):
        drive: PulseCfg | None = None
        iq: complex

    class Measure(ConfigBase):
        tones: list[Tone]
        sweep: SweepCfg
        real: RealSection
        mapping: dict[str, list[int]]

    if handwritten:
        field = adapter.ModuleInputField(PulseSpec, nullable=True)

        class HandTone(FormModel):
            iq: complex

            @classmethod
            def options(cls, env: FormEnv) -> Mapping[FormPath, tuple[Option, ...]]:
                return {("drive",): field.options(env)}

        tone = create_model(
            "DraftTone", __base__=HandTone, drive=(field.annotation, ...)
        )

        class Plan(FormModel):
            sweep: adapter.SweepInput
            real: RealSection
            mapping: dict[str, list[int]]

        model = create_model("DraftPlan", __base__=Plan, tones=(list[tone], ...))
    else:
        model = adapter.Form(Measure, {}).model

    waveform: JsonValue = {"style": "const", "length": 0.08}
    expr: JsonValue = {"expr": "4000 + 100"}
    iq: JsonValue = {"__complex__": [1.0, -2.0]}
    content: dict[str, JsonValue] = {
        "type": "pulse",
        "ch": 1,
        "nqz": 1,
        "freq": expr,
        "gain": "bad",
    }
    rest: dict[str, JsonValue] = {
        "sweep": {"kind": "linrange", "stop": 2.0, "n": 3},
        "real": {"module": {"value": 7}},
        "mapping": {"a.b": [1, "bad"]},
    }
    authored: dict[str, JsonValue] = {
        **rest,
        "tones": [
            {
                "drive": {
                    "kind": "inline",
                    "module": {
                        **content,
                        "waveform": {"kind": "inline", "module": waveform},
                    },
                },
                "iq": iq,
            },
            {"drive": {"kind": "ref", "name": "Q.drive"}, "iq": iq},
            {"drive": None, "iq": iq},
        ],
    }
    expected: JsonValue = {
        **rest,
        "tones": [
            {"drive": {**content, "waveform": waveform}, "iq": iq},
            {"drive": "Q.drive", "iq": iq},
            {"drive": None, "iq": iq},
        ],
    }
    input = FormInput(model, authored)
    projected = adapter.authored_view(input, env)
    assert projected == expected

    preview = FormState(input).preview(env)
    values = adapter.logical_paths(input, preview.values, env)
    errors = adapter.logical_errors(input, preview.errors, env)
    assert errors is not None
    assert values[("tones", 0, "drive", "freq")] == 4100
    assert values[("tones", 0, "iq")] == complex(1, -2)
    assert ("tones", 0, "drive", "gain") in errors.messages
    assert ("mapping", "a.b", 1) in errors.messages
    missing = ("sweep", "start")
    assert missing in errors.messages
    with pytest.raises(KeyError, match="start"):
        authored_at(projected, missing)
    for path in (values.keys() | errors.messages.keys()) - {missing}:
        assert authored_at(projected, path) == authored_at(expected, path)

    # Lower-level diagnostics may name a captured descendant without authored input.
    ref_failure = FormErrors({("tones", 1, "drive", "module", "freq"): "Unavailable"})
    translated = adapter.logical_errors(input, ref_failure, env)
    assert translated is not None
    ref_path = ("tones", 1, "drive")
    assert translated.messages == {(*ref_path, "freq"): "Unavailable"}
    assert authored_at(projected, ref_path) == "Q.drive"
    with pytest.raises(KeyError, match="freq"):
        authored_at(projected, (*ref_path, "freq"))


def ordinary_object(value: FormValue) -> dict[str, FormValue]:
    """Narrow an observed ordinary subtree, not a product implementation detail."""
    assert isinstance(value, dict)
    return value


def keyed(form: adapter.Form[LogicalCfg], env: FormEnv) -> FormInput[FormModel]:
    state = FormState(form.default_input(env))
    state.write({("drive",): {"kind": "ref", "name": "Q.drive"}}, env)
    return state.input


def test_ref_read_projects_nested_capture_without_authored_input_or_mutation() -> None:
    form = adapter.Form(LogicalCfg, {})
    env = captured()
    input = keyed(form, env)
    before = input.to_json()
    library = env.library.document().model_dump() if env.library is not None else None
    observed = form.read_logical_field(input, ("drive", "waveform", "length"), env)
    assert observed.value == 0.08 and observed.value_status == "available"
    assert observed.readonly and not observed.input_present and observed.input is None
    assert observed.selector is None and observed.errors is None
    assert observed.source == adapter.LogicalSource(
        ("drive", "waveform"), "Q.wave", "waveform", ("length",)
    )
    assert observed.description.path == ("drive", "waveform", "length")
    assert (
        observed.description.target is not None
        and not observed.description.target.fixed
    )
    assert input.to_json() == before
    assert env.library is not None and env.library.document().model_dump() == library
    with pytest.raises(adapter.LogicalEditError) as failure:
        form.prepare_logical_edits(
            input, [adapter.LogicalEdit(("drive", "freq"), 5)], env
        )
    assert (
        failure.value.reason_code == "ref_ancestor"
        and failure.value.selector_path == ("drive",)
    )


def test_copy_is_explicit_preserves_child_key_and_batch_keeps_expressions() -> None:
    form = adapter.Form(LogicalCfg, {})
    env = captured()
    input = keyed(form, env)
    candidate = form.prepare_logical_command(input, ("drive",), "to_inline", env)
    assert candidate.changed and input.data["drive"] == {
        "kind": "ref",
        "name": "Q.drive",
    }
    assert object_at(candidate.input.data, ("drive", "module"))["waveform"] == {
        "kind": "ref",
        "name": "Q.wave",
    }
    repeated = form.prepare_logical_command(
        candidate.input, ("drive",), "to_inline", env
    )
    assert not repeated.changed and repeated.input.same_as(candidate.input)
    child = form.prepare_logical_command(
        candidate.input, ("drive", "waveform"), "to_inline", env
    )
    edits = [
        adapter.LogicalEdit(("drive", "waveform", "length"), {"expr": "1 / 4"}),
        adapter.LogicalEdit(("real", "module", "value"), 9),
    ]
    result = form.prepare_logical_edits(child.input, edits, env)
    assert object_at(result.input.data, ("drive", "module", "waveform", "module"))[
        "length"
    ] == {"expr": "1 / 4"}
    leaf = form.read_logical_field(result.input, ("drive", "waveform", "length"), env)
    assert leaf.input_present and leaf.input == {"expr": "1 / 4"} and leaf.value == 0.25
    assert not leaf.readonly and leaf.source is None
    assert (
        form.read_logical_field(result.input, ("real", "module", "value"), env).value
        == 9
    )
    assert isinstance(
        FormState(
            form.prepare_logical_edits(
                result.input, [adapter.LogicalEdit(("reps",), -1)], env
            ).input
        ).result(env),
        FormErrors,
    )


@pytest.mark.parametrize(
    "paths,code,index",
    [
        ([("reps",), ("drive", "freq")], "ref_ancestor", 1),
        ([("reps",), ("unknown",)], "form_path", 1),
        ([("reps",), ("reps",)], "form_structure", 1),
        ([("drive",)], "module_selector", 0),
        ([("samples", "0")], "form_path", 0),
    ],
)
def test_batch_rejection_has_original_index_and_no_success_prefix(
    paths, code, index
) -> None:
    form = adapter.Form(LogicalCfg, {})
    env = captured()
    input = keyed(form, env)
    before = input.to_json()
    with pytest.raises(adapter.LogicalEditError) as failure:
        form.prepare_logical_edits(
            input, [adapter.LogicalEdit(path, 4) for path in paths], env
        )
    assert failure.value.reason_code == code and failure.value.edit_index == index
    assert input.to_json() == before


@pytest.mark.parametrize(
    ("op", "reason", "message"),
    [
        (
            adapter.LogicalEdit(("real",), 4),
            "form_structure",
            "expected a model object",
        ),
        (adapter.LogicalEdit(("name",), "missing"), "form_source", "Missing source"),
        (adapter.LogicalEdit(("locked",), 4), "readonly", "Readonly field"),
        (adapter.LogicalEdit(("drive", "freq"), 4), "ref_ancestor", "inline first"),
        (adapter.LogicalEdit(("drive",), None), "module_selector", "select or command"),
        (
            adapter.LogicalSelection(("unknown",), None),
            "form_path",
            "Unknown logical field",
        ),
        (adapter.LogicalCommand(("reps",), "unknown"), "form_option", "Unavailable"),
    ],
)
def test_refused_op_keeps_earlier_ops_and_skips_later_ones(
    op: adapter.DraftOp, reason: str, message: str
) -> None:
    class ExtraFields(FormModel):
        name: str = "available"
        locked: Annotated[int, Display(readonly=True)] = 1

        @classmethod
        def check_sources(cls, data: Mapping[str, JsonValue], env: FormEnv) -> None:
            del env
            if data.get("name") == "missing":
                raise field_error(("name",), "Missing source")

    form = adapter.Form(LogicalCfg, {})
    env = captured()
    start = keyed(form, env)
    input = FormInput(
        specialize_input(form, ExtraFields),
        {**start.data, **ExtraFields.default_input(env).data},
    )
    state = FormState(input)
    published: list[JsonValue] = []
    state.subscribe(lambda: published.append(state.input.data["reps"]))
    ops = [adapter.LogicalEdit(("reps",), value) for value in (7, 8, 9)]
    with pytest.raises(adapter.LogicalEditError) as failure:
        adapter.apply_ops(state, [*ops[:2], op, ops[2]], env)
    assert failure.value.reason_code == reason
    assert (failure.value.edit_index, failure.value.path) == (2, op.path)
    assert f"ops[2] at {op.path!r}" in str(failure.value)
    assert message in str(failure.value)
    assert "2 earlier applied, 1 later not run" in str(failure.value)
    assert state.input.data == {**input.data, "reps": 8}
    assert published == [8]


@pytest.mark.parametrize("value", [4])
def test_structure_rejection_reports_first_edit_without_changing_input(value) -> None:
    form = adapter.Form(LogicalCfg, {})
    env = FormEnv()
    input = form.default_input(env)
    before = input.to_json()
    with pytest.raises(adapter.LogicalEditError) as failure:
        form.prepare_logical_edits(
            input,
            [
                adapter.LogicalEdit(("real",), value),
                adapter.LogicalEdit(("reps",), 12),
            ],
            env,
        )
    assert failure.value.reason_code == "form_structure"
    assert (failure.value.path, failure.value.edit_index) == (("real",), 0)
    assert input.to_json() == before


def test_selector_metadata_selection_disable_and_unavailable_source_are_distinct() -> (
    None
):
    form = adapter.Form(LogicalCfg, {})
    env = captured()
    input = keyed(form, env)
    observed = form.read_logical_field(input, ("drive",), env)
    assert observed.selector == adapter.LogicalSelector("key", "Q.drive", ("Q.drive",))
    assert not observed.readonly and observed.source == adapter.LogicalSource(
        ("drive",), "Q.drive", "module", ()
    )
    assert "freq" in [field.name for field in observed.description.children]
    assert all(
        field.path == ("drive", field.name) for field in observed.description.children
    )
    assert ordinary_object(observed.value)["waveform"] == "Q.wave"
    unavailable = form.read_logical_field(input, ("drive",), FormEnv())
    assert (
        unavailable.selector is not None
        and unavailable.selector.mode == "key"
        and unavailable.value_status == "unavailable"
    )
    assert (
        unavailable.source is None
        and unavailable.errors is not None
        and not unavailable.description.children
    )
    with pytest.raises(adapter.LogicalSourceError) as failure:
        form.read_logical_field(input, ("drive", "freq"), FormEnv())
    assert failure.value.path == ("drive", "freq") and failure.value.selector_path == (
        "drive",
    )
    with pytest.raises(adapter.LogicalEditError) as rejected:
        form.prepare_logical_selection(input, ("drive",), "Q.wave", env)
    assert rejected.value.reason_code == "form_option"
    disabled = form.prepare_logical_selection(input, ("drive",), None, env)
    assert disabled.input.data["drive"] is None
    with pytest.raises(FormPathError):
        form.read_logical_field(disabled.input, ("drive", "freq"), env)


def test_spec_template_locks_and_handwritten_generated_fields_use_same_mapper() -> None:
    field = adapter.ModuleInputField(PulseSpec)
    from pydantic import create_model

    class CapturedExtras(FormModel):
        @classmethod
        def options(cls, env: FormEnv) -> Mapping[FormPath, tuple[Option, ...]]:
            return {("reference",): field.options(env)}

        @classmethod
        def converters(cls, env: FormEnv) -> Mapping[FormPath, InputConverter]:
            return {("reference",): field.converter(env)}

    extras = create_model(
        "Extras", __base__=CapturedExtras, reference=(field.annotation, ...)
    )
    form = adapter.Form(LogicalCfg, {})
    input_model = specialize_input(form, extras)
    env = captured()
    input = FormInput(input_model, {"reference": {"kind": "ref", "name": "Q.drive"}})
    assert form.read_logical_field(input, ("reference", "freq"), env).value == 4100
    copied = form.prepare_logical_command(input, ("reference",), "to_inline", env)
    assert object_at(copied.input.data, ("reference",))["kind"] == "inline"
    spec = adapter.module_form(PulseSpec)
    template = spec.template_input(
        Template("pulse", set={"freq": 42.0}),
        {
            "pulse": TemplateDef(
                PulseSpec,
                "Synthetic pulse",
                {
                    "ch": 1,
                    "nqz": 1,
                    "freq": 10.0,
                    "gain": 0.3,
                    "waveform.style": "const",
                    "waveform.length": 0.1,
                },
            )
        },
        env,
    )
    seeded = spec.read_logical_field(template, ("freq",), env)
    assert seeded.value == 42.0
    assert (
        spec.prepare_logical_edits(
            template, [adapter.LogicalEdit(("gain",), 0.5)], env
        ).input.model
        is template.model
    )


def test_logical_errors_hide_only_generated_wrappers_and_preserve_indexes() -> None:
    form = adapter.Form(LogicalCfg, {})
    env = captured()
    input = form.prepare_logical_command(
        keyed(form, env), ("drive",), "to_inline", env
    ).input
    errors = FormErrors(
        {
            ("drive", "module", "freq"): "frequency",
            ("drive", "module", "waveform", "name"): "key",
            ("real", "module", "value"): "real",
            ("samples", 2): "item",
        }
    )
    result = form.logical_errors(input, errors, env)
    assert result is not None and result.messages == {
        ("drive", "freq"): "frequency",
        ("drive", "waveform"): "key",
        ("real", "module", "value"): "real",
        ("samples", 2): "item",
    }


def test_root_observation_contains_logical_subtrees_and_scalar_failure_is_unavailable() -> (
    None
):
    form = adapter.Form(LogicalCfg, {})
    env = captured()
    input = form.prepare_logical_command(
        keyed(form, env), ("drive",), "to_inline", env
    ).input
    root = form.read_logical_field(input, (), env)
    assert isinstance(root.value, dict)
    drive = root.value["drive"]
    assert isinstance(drive, dict) and drive["freq"] == 4100
    assert drive["waveform"] == "Q.wave"
    invalid = FormState(input)
    invalid.write({("reps",): -1}, env)
    unrelated = form.read_logical_field(invalid.input, ("drive", "freq"), env)
    assert unrelated.value == 4100 and unrelated.errors is None
    leaf = form.read_logical_field(invalid.input, ("reps",), env)
    assert (
        leaf.value_status == "unavailable"
        and leaf.value is None
        and leaf.errors is not None
    )


def test_parent_model_errors_are_relevant_but_unrelated_sibling_errors_are_not() -> (
    None
):
    from pydantic import model_validator

    class RootError(FormModel):
        first: int = 1
        second: int = 2

        @model_validator(mode="after")
        def reject_pair(self) -> Self:
            if self.first == self.second:
                raise ValueError("Pair must differ")
            return self

    class Sections(FormModel):
        details: RootError

    form = adapter.Form(LogicalCfg, {})
    input_model = specialize_input(form, Sections)
    input = FormInput(input_model, {"details": {"first": 2, "second": 2}})
    observation = form.read_logical_field(input, ("details", "first"), FormEnv())
    assert (
        observation.errors is not None and ("details",) in observation.errors.messages
    )


def test_ref_source_with_missing_child_key_does_not_block_scalar_or_fallback() -> None:
    form = adapter.Form(LogicalCfg, {})
    env = captured()
    assert env.library is not None
    missing = env.library.replaced_waveform(
        "Q.wave", ArbWaveformCfg(data="not-an-asset")
    )
    env = FormEnv(library=missing)
    input = keyed(form, env)
    scalar = form.read_logical_field(input, ("drive", "freq"), env)
    assert scalar.value == 4100 and scalar.errors is None
    empty = FormEnv(library=missing.deleted("Q.wave", kind="waveform"))
    assert form.read_logical_field(input, ("drive", "freq"), empty).value == 4100
    with pytest.raises(adapter.LogicalSourceError) as failure:
        form.read_logical_field(input, ("drive", "waveform", "length"), empty)
    assert failure.value.selector_path == ("drive", "waveform")


def test_root_nested_sections_and_captured_inline_subtrees_never_expose_wrappers() -> (
    None
):
    from zcu_tools.cfg_model import FlatTopWaveformSpec

    class Container(ConfigBase):
        modules: LogicalCfg

    form = adapter.Form(Container, {})
    env = captured()
    assert env.library is not None
    pulse = PulseSpec(
        ch=1,
        nqz=1,
        freq=12,
        gain=0.2,
        waveform=FlatTopWaveformSpec(length=2, raise_waveform="Q.edge"),
    )
    env = FormEnv(library=env.library.replaced_module("Q.drive", pulse))
    input = FormInput(
        form.model, {"modules": {"drive": {"kind": "ref", "name": "Q.drive"}}}
    )
    copied = form.prepare_logical_command(
        input, ("modules", "drive"), "to_inline", env
    ).input
    root = ordinary_object(form.read_logical_field(copied, (), env).value)
    drive = ordinary_object(ordinary_object(root["modules"])["drive"])
    assert drive.get("freq") == 12
    assert "module" not in drive
    source = form.read_logical_field(input, ("modules", "drive"), env)
    waveform = ordinary_object(ordinary_object(source.value)["waveform"])
    assert waveform["raise_waveform"] == "Q.edge"
    assert source.errors is None


def test_readonly_admission_reports_the_rejected_edit_in_a_batch() -> None:
    class Plan(FormModel):
        first: int = 0
        serial: Annotated[int, Display(readonly=True)] = 42
        last: int = 0

    env = FormEnv()
    input = Plan.default_input(env)
    with pytest.raises((adapter.LogicalEditError, FormInputRejected)) as failure:
        adapter.prepare_logical_edits(
            input,
            [
                adapter.LogicalEdit(("first",), 1),
                adapter.LogicalEdit(("serial",), 43),
                adapter.LogicalEdit(("last",), 2),
            ],
            env,
        )

    error = failure.value
    assert isinstance(error, adapter.LogicalEditError)
    assert error.reason_code == "readonly"
    assert (error.edit_index, error.path) == (1, ("serial",))
    assert input.data == {"first": 0, "serial": 42, "last": 0}


def test_source_admission_reports_consuming_edit_not_later_batch_item() -> None:
    from zcu_tools.gui.form import field_error

    class Consumer(FormModel):
        name: str = "ok"

        @classmethod
        def check_sources(cls, data: Mapping[str, JsonValue], env: FormEnv) -> None:
            del env
            if data.get("name") == "missing":
                raise field_error(("name",), "Missing synthetic source")

    form = adapter.Form(LogicalCfg, {})
    input_model = specialize_input(form, Consumer)
    input = input_model.default_input(FormEnv())
    with pytest.raises(adapter.LogicalEditError) as failure:
        form.prepare_logical_edits(
            input,
            [
                adapter.LogicalEdit(("name",), "missing"),
                adapter.LogicalEdit(("reps",), 12),
            ],
            FormEnv(),
        )
    assert failure.value.reason_code == "form_source"
    assert failure.value.edit_index == 0 and failure.value.path == ("name",)
    assert input.data["reps"] == 1


def test_model_list_element_reports_its_authored_input() -> None:
    class Tone(FormModel):
        frequency: int

    class Plan(FormModel):
        tones: list[Tone]

    input = FormInput(Plan, {"tones": [{"frequency": 10}, {"frequency": 20}]})
    element = adapter.read_logical_field(input, ("tones", 1), FormEnv())

    assert element.input_present is True
    assert element.input == {"frequency": 20}
    assert element.value == {"frequency": 20}


def test_missing_null_and_failed_scalar_values_have_distinct_statuses() -> None:
    class Values(FormModel):
        missing: int
        explicit: int | None = None
        invalid: int = 1

    form = adapter.Form(LogicalCfg, {})
    input_model = specialize_input(form, Values)
    input = FormInput(input_model, {"explicit": None, "invalid": {"expr": "1 / 0"}})
    missing = form.read_logical_field(input, ("missing",), FormEnv())
    assert missing.value_status == "missing" and not missing.input_present
    explicit = form.read_logical_field(input, ("explicit",), FormEnv())
    assert (
        explicit.value_status == "available"
        and explicit.input_present
        and explicit.value is None
    )
    failed = form.read_logical_field(input, ("invalid",), FormEnv())
    assert (
        failed.value_status == "unavailable"
        and failed.input_present
        and failed.value is None
    )


def test_ordinary_union_write_keeps_only_authored_raw_and_initial_active_structure() -> (
    None
):
    from typing import Annotated, Literal

    class Flat(FormModel):
        kind: Literal["flat"] = "flat"
        length: float = 1.0

    class Ramp(FormModel):
        kind: Literal["ramp"] = "ramp"
        start: float = 0.0
        stop: float = 1.0

    class Extras(RebuildingForm):
        branch_models = {("shape",): (Flat, Ramp)}
        shape: Annotated[Flat | Ramp, Field(discriminator="kind")]

    form = adapter.Form(LogicalCfg, {})
    input_model = specialize_input(form, Extras)
    input = FormInput(
        input_model,
        {
            "real": {"module": {"value": 2}},
            "shape": {"kind": "flat", "length": 9.0},
        },
    )
    env = FormEnv()
    candidate = form.prepare_logical_edits(
        input,
        [adapter.LogicalEdit(("shape",), {"kind": "ramp", "start": 3.0})],
        env,
    )
    assert object_at(candidate.input.data, ("shape",)) == {
        "kind": "ramp",
        "start": 3.0,
    }
    result = FormState(candidate.input).result(env)
    assert isinstance(result, FormModel)
    assert result.model_dump()["shape"]["stop"] == 1.0
    with pytest.raises(adapter.LogicalEditError) as failure:
        form.prepare_logical_edits(
            input,
            [
                adapter.LogicalEdit(("reps",), 8),
                adapter.LogicalEdit(("shape", "start"), 3),
            ],
            env,
        )
    assert failure.value.reason_code == "form_path" and failure.value.edit_index == 1


def test_ref_selector_observation_keeps_affecting_ancestor_failure() -> None:
    from typing import Self

    from pydantic import create_model, model_validator

    class Parent(FormModel):
        @model_validator(mode="after")
        def fail(self) -> Self:
            raise ValueError("Ancestor failure")

    field = adapter.ModuleInputField(PulseSpec)
    extras = create_model(
        "InvalidParent", __base__=Parent, reference=(field.annotation, ...)
    )
    sections = create_model("Sections", __base__=FormModel, details=(extras, ...))
    form = adapter.Form(LogicalCfg, {})
    input_model = specialize_input(form, sections)
    input = FormInput(
        input_model,
        {"details": {"reference": {"kind": "ref", "name": "Q.drive"}}},
    )
    observed = form.read_logical_field(input, ("details", "reference"), captured())
    assert observed.errors is not None and ("details",) in observed.errors.messages


def test_logical_metadata_keeps_structural_tags_distinct_from_real_names() -> None:
    from typing import Annotated, Literal

    from zcu_tools.cfg_model import Range
    from zcu_tools.program.v2 import SweepCfg

    class Ordinary(FormModel):
        kind: str = "authored"
        module: int = 7

    class Flat(FormModel):
        kind: Literal["flat"] = "flat"
        amount: float = 1.0

    class Ramp(FormModel):
        kind: Literal["ramp"] = "ramp"
        amount: float = 2.0

    class Extras(FormModel):
        ordinary: Ordinary = Ordinary()
        shape: Annotated[Flat | Ramp, Field(discriminator="kind")] = Flat()

    class WithSweep(ConfigBase):
        sweep: SweepCfg

    env = FormEnv()
    form = adapter.Form(
        WithSweep,
        {"sweep": Range(1.0, 2.0, expts=3)},
    )
    input_model = specialize_input(form, Extras)
    input = FormInput(
        input_model, {**form.default_input(env).data, **Extras.default_input(env).data}
    )
    sweep = form.read_logical_field(input, ("sweep",), env)
    assert tuple(child.name for child in sweep.description.children) == (
        "start",
        "stop",
        "n",
    )
    tag = form.read_logical_field(input, ("sweep", "kind"), env)
    assert tag.description.target is not None and tag.description.target.hidden
    ordinary = form.read_logical_field(input, ("ordinary",), env)
    assert tuple(child.name for child in ordinary.description.children) == (
        "kind",
        "module",
    )
    kind = form.read_logical_field(input, ("ordinary", "kind"), env)
    assert kind.value == "authored"
    assert kind.description.target is not None and not kind.description.target.hidden
    shape = form.read_logical_field(input, ("shape",), env)
    assert shape.description.target is not None
    assert shape.description.target.kind == "model"
    assert not shape.description.target.selection_fixed
    assert tuple(child.name for child in shape.description.children) == ("amount",)
    branch_tag = form.read_logical_field(input, ("shape", "kind"), env)
    assert (
        branch_tag.description.target is not None
        and branch_tag.description.target.hidden
    )
