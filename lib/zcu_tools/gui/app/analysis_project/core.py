"""Component selection shared by analysis callers without GUI state (ADR-0072)."""

from zcu_tools.resources.entry.schema import ParameterDocument


# ADR-0072: analysis apps and scripts share one fluxonium kind rule.
def fluxonium_components(document: ParameterDocument) -> tuple[str, ...]:
    """Return component names in document order for the fluxonium kind family.

    Include the exact kind and its slash-delimited subkinds. Do not modify
    the supplied parameter document.
    """
    kind = "qubit/fluxonium"
    return tuple(
        name
        for name, model in document.components.items()
        if model.kind == kind or model.kind.startswith(f"{kind}/")
    )
