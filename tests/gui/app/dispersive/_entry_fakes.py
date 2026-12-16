"""Synthetic registered components for dispersive entry integration tests."""

from pydantic import ConfigDict, Field
from zcu_tools.format_version import YamlMap
from zcu_tools.resources.entry import ComponentSchema


class Fluxonium(ComponentSchema):
    """Fluxonium with no extension mapping."""

    model_config = ConfigDict(extra="forbid")
    EJ: float | None = None
    EC: float | None = None
    EL: float | None = None


class CoupledFluxonium(Fluxonium):
    """Fluxonium with ext and a separate, declared coupling field."""

    ext: YamlMap = Field(default_factory=dict)
    g: float | None = Field(default=None, gt=0)
