"""Local schemas for container behavior, independent of lab definitions."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from zcu_tools.format_version import YamlMap
from zcu_tools.resources.entry import (
    ComponentSchema,
    RoleSpec,
    component_registry,
    role_registry,
)
from zcu_tools.resources.entry.registry import RoleRegistry
from zcu_tools.resources.parameter_schema import ParameterSchemaPolicy

type Number = Annotated[float | None, Field(strict=True, allow_inf_nan=False)]


class Connections(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ch: int | None = Field(default=None, ge=0, strict=True)
    ro_ch: int | None = Field(default=None, ge=0, strict=True)
    bias_ch: int | None = Field(default=None, ge=0, strict=True)
    delay: Annotated[float | None, Field(ge=0, strict=True, allow_inf_nan=False)] = None

    @field_validator("ch", "ro_ch", "bias_ch", mode="before")
    @classmethod
    def reject_null_channels(cls, value: object) -> object:
        if value is None:
            raise ValueError("a supplied channel must be a non-negative integer")
        return value


class Connected(ComponentSchema):
    model_config = ConfigDict(extra="forbid")
    ext: YamlMap = Field(default_factory=dict)
    wiring: Connections = Field(default_factory=Connections)


class Sensor(Connected):
    rate: Number = None
    bandwidth: Number = None
    booster: str | None = None


class Driver(Connected):
    rate: Number = None
    energy_a: Number = None
    energy_b: Number = None
    energy_c: Number = None
    pulse_width: Number = None
    duration: Number = None
    coherence: Number = None
    strength: Number = None
    bias_half: Number = None
    bias_period: Number = None
    sense: str | None = None
    source: str | None = None


class Booster(Connected):
    rate: Number = None
    gain: Number = None
    level: Number = None


class Supply(Connected):
    level: Number = None


class ProfiledChannel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ch: int = Field(ge=0, strict=True, description="Channel index.")


class ProfiledRouting(BaseModel):
    model_config = ConfigDict(extra="forbid")

    main: ProfiledChannel | None = None
    bias: ProfiledChannel | None = Field(default=None, description="Bias line.")


class OpenLines(BaseModel):
    """Nested model that keeps undeclared keys, each one a non-negative int."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, Annotated[int, Field(ge=0, strict=True)]] = Field(
        init=False
    )

    ch: int | None = Field(default=None, ge=0, strict=True)


class Lined(ComponentSchema):
    """Fake whose groups accept added keys; tests register it themselves."""

    model_config = ConfigDict(extra="forbid")
    lines: OpenLines = Field(default_factory=OpenLines)
    spare: OpenLines | None = None


class Profiled(ComponentSchema):
    """Schema-projection fake: nested groups, required, unit, description, choices.

    Not registered by register_fakes; tests register it under their own kind.
    """

    model_config = ConfigDict(extra="forbid")
    label: str = Field(description="Required label.")
    routing: ProfiledRouting = Field(default_factory=ProfiledRouting)
    rate: float | None = Field(
        default=None,
        strict=True,
        allow_inf_nan=False,
        json_schema_extra={"unit": "MHz"},
        description="Sample rate.",
    )
    width: Number = None
    mode: Literal["A", "V"] | None = None
    enabled: bool | None = None
    count: int | None = Field(default=None, strict=True)
    tags: dict[str, str] = Field(default_factory=dict)
    ext: YamlMap = Field(default_factory=dict)
    points: list[float] | None = None


def register_fakes() -> None:
    component_registry.configure_schema(
        ParameterSchemaPolicy(1, ("synthetic-upgrade",))
    )
    component_registry.register("fake/sensor", Sensor)
    component_registry.register("fake/drive/a", Driver)
    component_registry.register("fake/drive/b", Driver)
    component_registry.register("fake/booster", Booster)
    component_registry.register("fake/supply", Supply)
    for name, kind in {
        "driver": "fake/drive/*",
        "sense": "fake/sensor",
        "control": "fake/drive/*",
        "target": "fake/drive/*",
        "coupler": "coupler/*",
    }.items():
        role_registry.register(name, RoleSpec(kind))


type RegistryState = tuple[
    tuple[tuple[str, type[ComponentSchema]], ...],
    tuple[tuple[str, RoleSpec], ...],
    RoleRegistry,
    ParameterSchemaPolicy | None,
]


def registry_state() -> RegistryState:
    """Capture component and role registrations, and the current schema policy."""
    return (
        tuple(
            (kind, component_registry.get(kind)) for kind in component_registry.kinds()
        ),
        tuple((name, role_registry.get(name)) for name in role_registry.names()),
        component_registry.roles,
        component_registry.schema_policy,
    )


def restore_registry(state: RegistryState) -> None:
    components, roles, bound_roles, policy = state
    component_registry.configure_schema(policy)
    component_registry.roles = bound_roles
    for kind in component_registry.kinds():
        component_registry.unregister(kind)
    for kind, model in components:
        component_registry.register(kind, model)
    for name in role_registry.names():
        role_registry.unregister(name)
    for name, spec in roles:
        role_registry.register(name, spec)
