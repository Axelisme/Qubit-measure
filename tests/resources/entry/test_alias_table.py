"""Authored alias changes and lazy reads through the public table interface."""

import pytest
from zcu_tools.resources.entry import ComponentSchema, RoleResolutionError
from zcu_tools.resources.entry.alias_table import AliasTable
from zcu_tools.resources.entry.aliases import AliasValue
from zcu_tools.resources.entry.errors import AliasSyntaxError
from zcu_tools.resources.entry.schema import (
    ParameterDocument,
    ParameterGeneral,
)


def test_invalid_alias_syntax_is_a_resources_value_error() -> None:
    with pytest.raises(
        ValueError, match="Alias 'qubit' must reference an earlier row's field"
    ) as caught:
        AliasTable({"qubit": "$qubit.partner"})

    assert isinstance(caught.value, AliasSyntaxError)


class LinkedComponent(ComponentSchema):
    frequency: float
    partner: str | int | None = None


@pytest.fixture
def point() -> ParameterDocument:
    # The alias reader accepts already validated snapshots, not resource handles.
    return ParameterDocument.model_construct(
        format="zcu.parameter-container",
        format_version="2.0",
        schema_version=1,
        general=ParameterGeneral(created_at="2026-10-09T00:00:00Z"),
        components={
            "Q1": LinkedComponent(kind="qubit/test", frequency=4.0, partner="R1"),
            "Q2": LinkedComponent(kind="qubit/test", frequency=5.0, partner="R2"),
            "R1": LinkedComponent(kind="resonator", frequency=6.0, partner="A1"),
            "R2": LinkedComponent(kind="resonator", frequency=7.0, partner="A2"),
            "A1": LinkedComponent(kind="amplifier", frequency=8.0),
            "A2": LinkedComponent(kind="amplifier", frequency=9.0),
            "qubit": LinkedComponent(kind="qubit/test", frequency=3.0),
        },
    )


def list_table(rows: dict[str, AliasValue]) -> AliasTable:
    """Lists are authored alias values, not malformed scalar inputs."""
    try:
        return AliasTable(rows)
    except (AttributeError, ValueError) as error:
        pytest.fail(f"Ordered alias lists must be accepted: {error}")


def test_ordered_list_resolves_links_and_scalar_reads_refuse_it(
    point: ParameterDocument,
) -> None:
    table = list_table({"qubit": "Q1", "participants": ["$qubit.partner", "Q2"]})
    assert table.names(point) == {"qubit": "Q1", "participants": ["R1", "Q2"]}
    with pytest.raises(RoleResolutionError, match="list"):
        table.resolve("participants", point)
    assert table.aliases["participants"] == ["$qubit.partner", "Q2"]


def test_empty_list_is_unbound_and_list_elements_do_not_fallback(
    point: ParameterDocument,
) -> None:
    table = list_table({"participants": []})
    assert table.names(point) == {}
    with pytest.raises(RoleResolutionError, match="not bound") as empty:
        table.resolve("participants", point)
    assert empty.value.reason == "Alias is not bound"
    table.replace({"unbound": "", "participants": ["$unbound.partner", "Q2"]})
    with pytest.raises(RoleResolutionError, match="unbound") as element:
        table.names(point)
    assert element.value.reason == "Alias list element is not bound"
    assert "$participants[0]" in str(element.value)
    assert "$unbound.partner" in str(element.value)


@pytest.mark.parametrize("value", [["bad.name"], ["$later.partner"], [""]])
def test_invalid_list_replacement_is_atomic(
    point: ParameterDocument, value: list[str]
) -> None:
    table = list_table({"participants": ["Q2", "Q1"]})
    with pytest.raises(AliasSyntaxError):
        table.replace({"participants": value})
    assert table.names(point) == {"participants": ["Q2", "Q1"]}


def test_alias_lists_are_detached_on_install_and_read(point: ParameterDocument) -> None:
    value = ["Q2", "Q1"]
    table = list_table({"participants": value})
    value.clear()
    shown = table.aliases["participants"]
    if isinstance(shown, list):
        shown.clear()
    assert table.names(point) == {"participants": ["Q2", "Q1"]}


def test_list_cannot_be_used_as_a_scalar_link_root(point: ParameterDocument) -> None:
    table = list_table({"participants": ["Q1"], "sense": "$participants.partner"})
    with pytest.raises(RoleResolutionError, match="list"):
        table.resolve("sense", point)


def test_global_alias_links_resolve_against_the_fixed_component_snapshot() -> None:
    global_document = ParameterDocument.model_construct(
        general=ParameterGeneral(
            created_at="2026-10-09T00:00:00Z",
        ),
        components={
            "R1": LinkedComponent(kind="resonator", frequency=6.0, partner="Q2"),
            "Q2": LinkedComponent(kind="qubit/fluxonium", frequency=4.0),
        },
    )
    table = AliasTable({"resonator": "R1", "qubit": "$resonator.partner"})
    assert table.resolve("qubit", global_document) == "Q2"
    assert table.names(global_document) == {"resonator": "R1", "qubit": "Q2"}


def test_links_follow_changed_earlier_rows_without_expanding_authored_values(
    point: ParameterDocument,
) -> None:
    table = AliasTable(
        {
            "qubit": "Q1",
            "resonator": "$qubit.partner",
            "amplifier": "$resonator.partner",
        }
    )
    assert table.resolve("amplifier", point) == "A1"
    table.replace({**table.aliases, "qubit": "Q2"})
    assert table.resolve("resonator", point) == "R2"
    assert table.resolve("amplifier", point) == "A2"
    assert list(table.aliases.items()) == [
        ("qubit", "Q2"),
        ("resonator", "$qubit.partner"),
        ("amplifier", "$resonator.partner"),
    ]


@pytest.mark.parametrize(
    "rows",
    [
        {"qubit": "$qubit.partner"},
        {"resonator": "$qubit.partner", "qubit": "Q1"},
        {"qubit": "Q1", "resonator": "$missing.partner"},
        {"qubit": "Q1", "resonator": "$qubit"},
        {"qubit": "Q1", "resonator": "$qubit..partner"},
        {"_private": "Q1"},
        {"qubit": "Q1.partner"},
    ],
)
def test_invalid_replacements_preserve_the_complete_old_table(
    point: ParameterDocument, rows: dict[str, AliasValue]
) -> None:
    table = AliasTable({"qubit": "Q1"})
    with pytest.raises(AliasSyntaxError):
        table.replace(rows)
    assert table.aliases == {"qubit": "Q1"}
    assert table.resolve("qubit", point) == "Q1"


def test_stored_list_selects_its_link_dependencies_without_validating_other_rows(
    point: ParameterDocument,
) -> None:
    table = AliasTable.from_content(
        {
            "qubit": "Q1",
            "unused": {"not": "a binding"},
            "resonator": "$qubit.partner",
            "participants": ["$resonator.partner", "$qubit.partner"],
        }
    )

    assert table.resolve_value("participants", point) == ["A1", "R1"]


def test_replace_installs_new_rows_in_a_stored_table(point: ParameterDocument) -> None:
    table = AliasTable.from_content({"qubit": "Q1", "unusable": {"bad": "row"}})
    with pytest.raises(AliasSyntaxError):
        table.replace({"qubit": "$missing.partner"})
    assert table.content() == {"qubit": "Q1", "unusable": {"bad": "row"}}

    table.replace({"qubit": "Q2"})

    assert table.content() == table.aliases == {"qubit": "Q2"}
    assert table.resolve("qubit", point) == "Q2"


@pytest.mark.parametrize(
    ("alias", "expected_rows", "resonator"),
    [
        ("qubit", ["qubit", "unusable", "resonator"], "R2"),
        ("auxiliary", ["qubit", "unusable", "resonator", "auxiliary"], "R1"),
    ],
)
def test_override_preserves_stored_order_and_leaves_unrelated_rows_opaque(
    point: ParameterDocument, alias: str, expected_rows: list[str], resonator: str
) -> None:
    original = AliasTable.from_content(
        {"qubit": "Q1", "unusable": {"bad": "row"}, "resonator": "$qubit.partner"}
    )

    overridden = original.with_override(alias, "Q2")

    content = overridden.content()
    assert isinstance(content, dict)
    assert list(content) == expected_rows
    assert content["unusable"] == {"bad": "row"}
    assert content["resonator"] == "$qubit.partner"
    assert overridden.resolve(alias, point) == "Q2"
    assert overridden.resolve("resonator", point) == resonator
    assert original.resolve("qubit", point) == "Q1"


def test_unused_unbound_or_bad_rows_do_not_prevent_other_alias_reads(
    point: ParameterDocument,
) -> None:
    table = AliasTable({"unbound": "", "qubit": "Q1", "resonator": "$qubit.partner"})
    assert table.resolve("resonator", point) == "R1"
    with pytest.raises(RoleResolutionError, match="unbound"):
        table.resolve("unbound", point)


def test_unbound_alias_never_falls_back_to_a_same_named_component(
    point: ParameterDocument,
) -> None:
    table = AliasTable({"qubit": "", "resonator": "$qubit.partner"})
    assert table.names(point) == {}
    with pytest.raises(RoleResolutionError) as caught:
        table.resolve("resonator", point)
    assert caught.value.role == "resonator"
    with pytest.raises(RoleResolutionError) as unknown:
        table.resolve("missing", point)
    assert unknown.value.reason == "Unknown alias"


@pytest.mark.parametrize("partner", [None, 7])
def test_invalid_link_targets_are_explicit_not_unbound(
    point: ParameterDocument, partner: int | None
) -> None:
    point.components["Q1"] = LinkedComponent(
        kind="qubit/test", frequency=4.0, partner=partner
    )
    table = AliasTable({"qubit": "Q1", "resonator": "$qubit.partner"})
    with pytest.raises(RoleResolutionError) as caught:
        table.names(point)
    assert caught.value.role == "resonator"


def test_missing_link_field_reports_the_requested_alias(
    point: ParameterDocument,
) -> None:
    table = AliasTable({"qubit": "Q1", "resonator": "$qubit.absent"})
    with pytest.raises(RoleResolutionError) as unreadable:
        table.resolve("resonator", point)
    assert unreadable.value.role == "resonator"
    assert "Unreadable link" in unreadable.value.reason


def test_linked_unbound_alias_names_the_empty_row_to_bind(
    point: ParameterDocument,
) -> None:
    table = AliasTable({"qubit": "", "resonator": "$qubit.partner"})
    with pytest.raises(RoleResolutionError) as caught:
        table.resolve("resonator", point)
    message = str(caught.value)
    assert caught.value.reason == "Alias is not bound"
    assert "$resonator" in message and "$qubit" in message
    assert "bind" in message and "Aliases" in message
    assert "None" not in message and "focus=" not in message


@pytest.mark.parametrize(
    ("partner", "named"),
    [
        (None, "Q1.absent"),
        (7, "Q1.partner"),
    ],
    ids=["missing-field", "non-name-target"],
)
def test_link_failures_name_the_alias_and_keep_their_reason(
    point: ParameterDocument, partner: int | None, named: str
) -> None:
    link = "$qubit.absent" if partner is None else "$qubit.partner"
    point.components["Q1"] = LinkedComponent(
        kind="qubit/test", frequency=4.0, partner=partner
    )
    table = AliasTable({"qubit": "Q1", "resonator": link})
    with pytest.raises(RoleResolutionError) as caught:
        table.resolve("resonator", point)
    message = str(caught.value)
    assert caught.value.role == "resonator"
    assert "$resonator" in message and named in message
    assert "None" not in message and "focus=" not in message


def test_one_use_override_rebinds_dependent_rows_without_mutating_the_table(
    point: ParameterDocument,
) -> None:
    table = AliasTable({"qubit": "", "resonator": "$qubit.partner"})
    temporary = table.with_override("qubit", "Q2")
    assert temporary.names(point) == {"qubit": "Q2", "resonator": "R2"}
    assert table.names(point) == {}
    assert table.aliases["qubit"] == ""
    temporary.replace({**temporary.aliases, "qubit": "Q1"})
    assert table.aliases["qubit"] == ""


@pytest.mark.parametrize("target", ["", "Q1.partner", " Q1", "_private"])
def test_invalid_override_is_rejected_without_changing_the_table(target: str) -> None:
    table = AliasTable({"qubit": "Q1"})
    with pytest.raises(AliasSyntaxError):
        table.with_override("qubit", target)
    assert table.aliases == {"qubit": "Q1"}


def test_capture_includes_custom_rows_and_omits_unbound_aliases(
    point: ParameterDocument,
) -> None:
    table = AliasTable(
        {
            "qubit": "Q1",
            "resonator": "R2",
            "custom_sensor": "$qubit.partner",
            "unused": "",
        }
    )
    assert table.names(point) == {
        "qubit": "Q1",
        "resonator": "R2",
        "custom_sensor": "R1",
    }
    assert table.with_override("absent", "R1").resolve("absent", point) == "R1"
