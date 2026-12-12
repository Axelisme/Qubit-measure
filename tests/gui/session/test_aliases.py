"""Scalar alias admission at the session boundary."""

import pytest
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.session import aliases
from zcu_tools.gui.session.aliases import ResolvedAliasRow


@pytest.mark.parametrize(
    ("required", "expected", "message"),
    [
        ({"qubit"}, {"qubit": "Q1"}, None),
        (
            {"participants"},
            None,
            "Template aliases participants are lists; bind each to one name in Aliases",
        ),
        ({"unbound", "broken", "absent"}, None, "missing: absent, broken, unbound"),
        (
            {"qubit", "participants", "absent"},
            None,
            "Template aliases participants are lists; bind each to one name in Aliases",
        ),
    ],
)
def test_scalar_alias_admission_preserves_lists_and_missing_diagnostics(
    required: set[str], expected: dict[str, str] | None, message: str | None
) -> None:
    rows = (
        ResolvedAliasRow("qubit", "Q1", "Q1"),
        ResolvedAliasRow("participants", ["Q1", "Q2"], ["Q1", "Q2"]),
        ResolvedAliasRow("unbound", "", None, "Alias is not bound"),
        ResolvedAliasRow("broken", "$qubit.missing", None, "Unreadable field"),
    )
    missing_calls: list[set[str]] = []

    def missing_message(missing: set[str]) -> str:
        missing_calls.append(missing)
        return f"missing: {', '.join(sorted(missing))}"

    assert hasattr(aliases, "scalar_alias_bindings"), (
        "Alias owner must expose scalar admission"
    )
    if message is None:
        assert (
            aliases.scalar_alias_bindings(
                rows, required, missing_message=missing_message
            )
            == expected
        )
    else:
        with pytest.raises(InvalidInputError, match=message):
            aliases.scalar_alias_bindings(
                rows, required, missing_message=missing_message
            )
    assert missing_calls == (
        [required] if "absent" in required and "participants" not in required else []
    )
    assert rows[1].resolved == ["Q1", "Q2"]
