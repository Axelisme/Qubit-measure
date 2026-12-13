"""Authored alias roots and dotted paths through the public parser."""

import pytest
from zcu_tools.resources.entry import AliasReference
from zcu_tools.resources.entry.errors import AliasSyntaxError


@pytest.mark.parametrize(
    ("text", "alias", "path"),
    [
        ("$qubit", "qubit", ""),
        ("$qubit.resonator.port", "qubit", "resonator.port"),
        ("$量子.wiring.0._channel label", "量子", "wiring.0._channel label"),
        ("$components", "components", ""),
        ("$class", "class", ""),
    ],
)
def test_parse_returns_the_exact_alias_and_path(
    text: str, alias: str, path: str
) -> None:
    reference = AliasReference.parse(text)

    assert reference.alias == alias
    assert reference.path == path


@pytest.mark.parametrize(
    "text",
    [
        "qubit",
        "$",
        "$ qubit",
        "$9qubit",
        "$_qubit",
        "$.freq",
        "$qubit.",
        "$qubit..freq",
    ],
)
def test_parse_rejects_malformed_references(text: str) -> None:
    with pytest.raises(AliasSyntaxError):
        AliasReference.parse(text)
