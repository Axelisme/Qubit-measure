"""Flux-dependence helpers independent of GUI state (ADR-0072)."""

from collections.abc import Callable

from zcu_tools.analysis.flux import ComponentFluxContext
from zcu_tools.resources.entry import ResultEntry, snapshot
from zcu_tools.resources.entry.schema import ComponentSchema

ComponentFluxProvider = Callable[[ComponentSchema], ComponentFluxContext]


def component_flux_context(
    entry: ResultEntry, component: str, provider: ComponentFluxProvider | None
) -> ComponentFluxContext:
    """Read the named global component from entry and call the injected provider.

    The provider interprets the schema; this helper does not filter by kind.
    An unknown component raises ValueError before the provider is called.
    Missing/rejecting providers raise ValueError identifying both component
    and kind. An uncalibrated offset remains frame=None.
    """
    model = snapshot(entry.parameters()).components.get(component)
    if model is None:
        raise ValueError(
            f"Component {component!r} does not exist in entry {entry.result_path.name!r}"
        )
    identity = f"component {component!r} (kind {model.kind!r})"
    if provider is None:
        raise ValueError(f"No component flux provider configured for {identity}")
    try:
        return provider(model)
    except ValueError as error:
        raise ValueError(f"Flux provider rejected {identity}: {error}") from error
