"""Execution module observations and guarded conversion through the Form owner."""

import pytest
from pydantic import JsonValue
from zcu_tools.cfg_model import (
    ConfigBase,
    ConstWaveformCfg,
    DeviceName,
    PulseCfg,
    PulseSpec,
)
from zcu_tools.gui.app.measure.services.form_contracts import (
    CfgPreconditionError,
    CfgPreconditionReason,
)
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource, TabFormSources
from zcu_tools.gui.form import FormEnv, FormInput, FormPathError
from zcu_tools.gui.form_adapter import Form, LogicalCommand, LogicalSelection
from zcu_tools.resources.context.library import (
    LibrarySnapshot,
    ModuleLibraryDocument,
)


class ModuleCore(ConfigBase):
    pulse: PulseCfg | None = None
    locked: PulseCfg | None = None
    amount: float = 1.0


def module_env(freq: float) -> FormEnv:
    return FormEnv(
        library=LibrarySnapshot(
            ModuleLibraryDocument(
                format="zcu.module-library",
                format_version="3.0",
                components={
                    "Q1": {
                        "pi": PulseSpec(
                            ch=0,
                            nqz=1,
                            freq=freq,
                            gain=0.2,
                            waveform=ConstWaveformCfg(length=0.1),
                        )
                    }
                },
            )
        )
    )


def test_module_read_and_conversion_use_capture_until_reset() -> None:
    latest = 100.0
    captures: list[float] = []

    def capture() -> TabFormSources:
        captures.append(latest)
        return TabFormSources(module_env(latest))

    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=capture,
        mutation_allowed=lambda: True,
    )
    resource.write({("pulse",): {"type": "ref", "name": "Q1.pi"}})
    before = resource.input.data
    latest = 200.0
    assert resource.read_recipe_field(("pulse", "freq")).value == 100.0
    assert resource.input.data == before
    resource.run_command(("pulse",), "to_inline")
    assert resource.read_recipe_field(("pulse", "freq")).value == 100.0
    assert captures == [100.0]
    resource.reset()
    resource.write({("pulse",): {"type": "ref", "name": "Q1.pi"}})
    assert resource.read_recipe_field(("pulse", "freq")).value == 200.0
    assert captures == [100.0, 200.0]


def test_a_saved_draft_with_wrapped_modules_resets_only_its_module_fields() -> None:
    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=lambda: TabFormSources(module_env(100.0)),
        mutation_allowed=lambda: True,
    )
    saved: dict[str, JsonValue] = {
        "pulse": {"kind": "ref", "name": "Q1.pi"},
        "locked": {"kind": "inline", "module": {"type": "pulse", "freq": 5.0}},
        "amount": 2.5,
    }
    fresh = resource.input.data
    dropped = resource.restore_input(FormInput(resource.input.model, saved))
    assert resource.input.data == {**fresh, "amount": 2.5}
    assert {path[0] for path in dropped} == {"pulse", "locked"}


def test_option_command_copies_fixed_capture_and_publishes_once() -> None:
    latest = 100.0
    captures: list[float] = []

    def capture() -> TabFormSources:
        captures.append(latest)
        return TabFormSources(module_env(latest))

    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=capture,
        mutation_allowed=lambda: True,
    )
    resource.write({("pulse",): {"type": "ref", "name": "Q1.pi"}})
    notifications: list[str] = []
    state_notifications: list[str] = []
    resource.subscribe(lambda: notifications.append("changed"))
    resource.editor_state.subscribe(lambda: state_notifications.append("changed"))
    latest = 200.0
    assert hasattr(resource, "run_command"), "Missing guarded option command host"
    resource.run_command(("pulse",), "to_inline")
    copied = resource.read_recipe_field(("pulse", "freq"))
    assert not copied.readonly and copied.value == 100.0
    assert notifications == ["changed"]
    assert state_notifications == ["changed"]
    assert captures == [100.0]
    resource.write({("pulse", "freq"): 125.0})
    assert resource.read_recipe_field(("pulse", "freq")).value == 125.0
    assert resource.accept().values["pulse"] is not None
    resource.reset()
    resource.write({("pulse",): {"type": "ref", "name": "Q1.pi"}})
    resource.run_command(("pulse",), "to_inline")
    assert resource.read_recipe_field(("pulse", "freq")).value == 200.0
    assert captures == [100.0, 200.0]


@pytest.mark.parametrize("recipe", [False, True], ids=["command", "ops"])
@pytest.mark.parametrize("nested", [False, True], ids=["module", "waveform"])
def test_inline_command_preserves_invalid_draft_without_capture_or_publication(
    recipe: bool, nested: bool
) -> None:
    captures: list[str] = []

    def capture() -> TabFormSources:
        captures.append("capture")
        return TabFormSources(FormEnv())

    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=capture,
        mutation_allowed=lambda: True,
    )
    resource.write(
        {
            ("pulse",): {
                "type": "pulse",
                "freq": {"expr": "invalid"},
                "waveform": {"style": "const", "length": -1},
            }
        }
    )
    before = resource.input
    notifications: list[str] = []
    resource.subscribe(lambda: notifications.append("changed"))
    resource.editor_state.subscribe(lambda: notifications.append("state changed"))
    path = ("pulse", "waveform") if nested else ("pulse",)

    for _ in range(2):
        if recipe:
            assert (
                resource.apply_draft_ops([LogicalCommand(path, "to_inline")]) is False
            )
        else:
            resource.run_command(path, "to_inline")

    assert resource.input.same_as(before)
    assert notifications == []
    assert captures == ["capture"]


def test_option_command_guards_busy_lifetime_and_peer_reentry() -> None:
    from zcu_tools.gui.app.measure.services.tab_form import TabFormResources

    allowed = True
    pool = TabFormResources(mutation_allowed=lambda _tab: allowed)
    form = Form(ModuleCore, {})

    def capture() -> TabFormSources:
        return TabFormSources(module_env(100.0))

    resource = pool.create("target", lambda _ctx: form, capture=capture)
    peer = pool.create("peer", lambda _ctx: form, capture=capture)
    resource.write({("pulse",): {"type": "ref", "name": "Q1.pi"}})
    assert hasattr(resource, "run_command"), "Missing guarded option command host"
    before = resource.input.data
    notifications: list[str] = []
    failures: list[CfgPreconditionReason] = []
    resource.subscribe(lambda: notifications.append("changed"))
    allowed = False
    with pytest.raises(CfgPreconditionError) as busy:
        resource.run_command(("pulse",), "to_inline")
    assert busy.value.reason is CfgPreconditionReason.MUTATION_BLOCKED
    allowed = True

    def reenter() -> None:
        try:
            resource.run_command(("pulse",), "to_inline")
        except CfgPreconditionError as error:
            failures.append(error.reason)

    peer.subscribe(reenter)
    peer.write({("amount",): 2.0})
    assert failures == [CfgPreconditionReason.REENTRANT_MUTATION]
    assert resource.input.data == before
    assert notifications == []
    resource.subscribe(reenter)
    resource.run_command(("pulse",), "to_inline")
    assert failures == [CfgPreconditionReason.REENTRANT_MUTATION] * 2
    assert notifications == ["changed"]
    pool.retire("target")
    with pytest.raises(CfgPreconditionError) as gone:
        resource.run_command(("pulse",), "to_inline")
    assert gone.value.reason is CfgPreconditionReason.RESOURCE_GONE


@pytest.mark.parametrize(
    ("path", "name"),
    [
        (("missing",), "to_inline"),
        (("amount",), "to_inline"),
        (("pulse",), "missing"),
        (("pulse", "freq"), "to_inline"),
    ],
)
def test_option_command_rejection_is_atomic(path: tuple[str, ...], name: str) -> None:
    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=lambda: TabFormSources(module_env(100.0)),
        mutation_allowed=lambda: True,
    )
    resource.write({("pulse",): {"type": "ref", "name": "Q1.pi"}})
    before = resource.input.data
    notifications: list[str] = []
    resource.subscribe(lambda: notifications.append("changed"))
    assert hasattr(resource, "run_command"), "Missing guarded option command host"
    if path in (("missing",), ("pulse", "freq")):
        with pytest.raises(FormPathError) as invalid_path:
            resource.run_command(path, name)
        assert invalid_path.value.path == path
    else:
        with pytest.raises(ValueError, match="Unavailable field command"):
            resource.run_command(path, name)
    assert resource.input.data == before
    assert notifications == []
    resource.run_command(("pulse",), "to_inline")
    before = resource.input.data
    resource.run_command(("pulse",), "to_inline")
    assert resource.input.data == before
    assert notifications == ["changed"]


def test_text_command_publishes_a_presentation_change_without_changing_input() -> None:
    class DeviceCore(ConfigBase):
        instrument: DeviceName = "offline-coil"

    resource = TabFormResource(
        lambda _ctx: Form(DeviceCore, {}),
        capture=lambda: TabFormSources(FormEnv()),
        mutation_allowed=lambda: True,
    )
    before = resource.input
    notifications: list[str] = []
    resource.subscribe(lambda: notifications.append("changed"))
    for selector in ("text", "dropdown"):
        resource.run_command(("instrument",), "toggle_text")
        target = resource.describe(("instrument",)).target
        assert target is not None and target.selector == selector
    assert notifications == ["changed", "changed"]
    assert resource.input.same_as(before)


def test_recipe_ref_read_is_detached_and_does_not_authorize_descendant_write() -> None:
    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=lambda: TabFormSources(module_env(100.0)),
        mutation_allowed=lambda: True,
    )
    resource.apply_draft_ops([LogicalSelection(("pulse",), "Q1.pi")])
    before = resource.input.data
    base = resource.editor_state.base.data
    notifications: list[str] = []
    resource.subscribe(lambda: notifications.append("changed"))
    observed = resource.read_recipe_field(("pulse", "waveform", "length"))
    assert observed.value_status == "available"
    assert observed.value == 0.1
    assert observed.input_present is False
    assert observed.input is None
    assert observed.readonly is True
    assert observed.selector is None
    assert observed.source is not None
    assert observed.source.selector_path == ("pulse",)
    assert observed.source.key == "Q1.pi"
    assert observed.source.spec_path == ("waveform", "length")
    assert resource.input.data == before
    assert resource.editor_state.base.data == base
    assert notifications == []
    from zcu_tools.gui.form_adapter import LogicalEdit, LogicalEditError

    with pytest.raises(LogicalEditError) as rejected:
        resource.apply_draft_ops(
            [
                LogicalEdit(("amount",), 2.0),
                LogicalEdit(("pulse", "freq"), 125.0),
            ]
        )
    assert rejected.value.reason_code == "ref_ancestor"
    assert rejected.value.edit_index == 1
    assert resource.input.data == {**before, "amount": 2.0}
    assert notifications == ["changed"]


def test_recipe_copy_and_batch_install_once_without_replacing_base() -> None:
    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=lambda: TabFormSources(module_env(100.0)),
        mutation_allowed=lambda: True,
    )
    from zcu_tools.gui.form_adapter import LogicalEdit

    base = resource.editor_state.base.data
    resource.apply_draft_ops([LogicalSelection(("pulse",), "Q1.pi")])
    assert resource.apply_draft_ops([LogicalCommand(("pulse",), "to_inline")]) is True
    notifications: list[str] = []
    state_notifications: list[str] = []
    resource.subscribe(lambda: notifications.append("changed"))
    resource.editor_state.subscribe(lambda: state_notifications.append("changed"))
    assert resource.apply_draft_ops([LogicalCommand(("pulse",), "to_inline")]) is False
    assert (
        resource.apply_draft_ops(
            [
                LogicalEdit(("amount",), 2.0),
                LogicalEdit(("pulse", "freq"), {"expr": "125 + 5"}),
            ]
        )
        is True
    )
    assert resource.read_recipe_field(("pulse", "freq")).value == 130.0
    assert resource.read_recipe_field(("pulse", "freq")).input == {"expr": "125 + 5"}
    assert resource.editor_state.base.data == base
    assert notifications == ["changed"]
    assert state_notifications == ["changed"]
    resource.apply_draft_ops([LogicalEdit(("amount",), {"expr": "1 / 0"})])
    invalid = resource.read_recipe_field(("amount",))
    assert invalid.value_status == "unavailable"
    assert invalid.errors is not None
    assert invalid.input == {"expr": "1 / 0"}


def test_recipe_inline_noop_still_takes_busy_notification_and_lifetime_guards() -> None:
    allowed = True
    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=lambda: TabFormSources(module_env(100.0)),
        mutation_allowed=lambda: allowed,
    )
    resource.apply_draft_ops([LogicalSelection(("pulse",), "Q1.pi")])
    resource.apply_draft_ops([LogicalCommand(("pulse",), "to_inline")])
    before = resource.input.data
    allowed = False
    with pytest.raises(CfgPreconditionError) as busy:
        resource.apply_draft_ops([LogicalCommand(("pulse",), "to_inline")])
    assert busy.value.reason is CfgPreconditionReason.MUTATION_BLOCKED
    assert resource.read_recipe_field(("pulse", "freq")).value == 100.0
    allowed = True
    failures: list[CfgPreconditionReason] = []

    def during_notification() -> None:
        assert resource.read_recipe_field(("pulse", "freq")).value == 100.0
        try:
            resource.apply_draft_ops([LogicalCommand(("pulse",), "to_inline")])
        except CfgPreconditionError as error:
            failures.append(error.reason)

    resource.editor_state.subscribe(during_notification)
    resource.write({("amount",): 2.0})
    assert failures == [CfgPreconditionReason.REENTRANT_MUTATION]
    assert resource.input.data["pulse"] == before["pulse"]
    resource.revoke()
    with pytest.raises(CfgPreconditionError) as gone:
        resource.apply_draft_ops([LogicalCommand(("pulse",), "to_inline")])
    assert gone.value.reason is CfgPreconditionReason.RESOURCE_GONE


def test_nested_selectors_require_explicit_ancestor_copies() -> None:
    from zcu_tools.gui.form_adapter import LogicalEdit, LogicalEditError

    library = LibrarySnapshot(
        ModuleLibraryDocument(
            format="zcu.module-library",
            format_version="3.0",
            components={
                "Q1": {
                    "pi": PulseSpec(
                        ch=0,
                        nqz=1,
                        freq=100.0,
                        gain=0.2,
                        waveform="Q1.const",
                    ),
                    "const": ConstWaveformCfg(length=0.1),
                },
            },
        )
    )
    library_before = library.module_spec("Q1.pi").model_dump()
    resource = TabFormResource(
        lambda _ctx: Form(ModuleCore, {}),
        capture=lambda: TabFormSources(FormEnv(library=library)),
        mutation_allowed=lambda: True,
    )
    resource.apply_draft_ops([LogicalSelection(("pulse",), "Q1.pi")])
    before = resource.input.data
    observed = resource.read_recipe_field(("pulse", "waveform", "length"))
    assert observed.value == 0.1 and observed.readonly
    assert observed.source is not None
    assert observed.source.key == "Q1.const"
    assert observed.source.selector_path == ("pulse", "waveform")
    assert observed.source.source_kind == "waveform"
    assert observed.source.spec_path == ("length",)
    with pytest.raises(LogicalEditError) as ancestor:
        resource.apply_draft_ops([LogicalCommand(("pulse", "waveform"), "to_inline")])
    assert ancestor.value.reason_code == "ref_ancestor"
    assert ancestor.value.selector_path == ("pulse",)
    assert resource.input.data == before
    resource.apply_draft_ops([LogicalCommand(("pulse",), "to_inline")])
    child = resource.read_recipe_field(("pulse", "waveform"))
    assert child.selector is not None
    assert child.selector.key == "Q1.const"
    resource.apply_draft_ops([LogicalCommand(("pulse", "waveform"), "to_inline")])
    resource.apply_draft_ops([LogicalEdit(("pulse", "waveform", "length"), 0.08)])
    assert resource.read_recipe_field(("pulse", "waveform", "length")).value == 0.08
    assert library.module_spec("Q1.pi").model_dump() == library_before
