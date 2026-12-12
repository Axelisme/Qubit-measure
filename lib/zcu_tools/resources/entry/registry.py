"""Component model declarations, independent of experiment definitions."""

from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path

from zcu_tools.resources.parameter_schema import ParameterSchemaPolicy

from .alias_reference import is_public_identifier
from .errors import UnknownKindError
from .schema import ComponentSchema


@dataclass(frozen=True)
class RoleSpec:
    """A component role whose candidate kinds match the fnmatch pattern kind."""

    kind: str


class RoleRegistry:
    """Register role names and kind patterns used by the component editor."""

    def __init__(self) -> None:
        self._roles: dict[str, RoleSpec] = {}

    def register(self, name: str, spec: RoleSpec) -> None:
        """Register a unique public role name; invalid declarations reserve nothing."""
        if not is_public_identifier(name) or name == "components":
            raise ValueError(f"Invalid role name {name!r}")
        if name in self._roles:
            raise ValueError(f"Role {name!r} is already registered")
        if not spec.kind:
            raise ValueError("A role kind pattern must not be empty")
        self._roles[name] = spec

    def unregister(self, name: str) -> None:
        """Remove a declaration; missing names raise KeyError."""
        del self._roles[name]

    def names(self) -> tuple[str, ...]:
        """Return registered role names in registration order; no validation."""
        return tuple(self._roles)

    def get(self, name: str) -> RoleSpec:
        """Return a registered declaration; unknown names raise ValueError."""
        try:
            return self._roles[name]
        except KeyError as cause:
            raise ValueError(f"Unknown role {name!r}") from cause


def _validate_component_model(model: object) -> None:
    if not isinstance(model, type) or not issubclass(model, ComponentSchema):
        raise TypeError("Registered models must derive from ComponentSchema")


class ComponentRegistry:
    """Map kind names to original models; roles belongs to this registry."""

    def __init__(self) -> None:
        self._models: dict[str, type[ComponentSchema]] = {}
        self.roles = RoleRegistry()
        self._schema_policy: ParameterSchemaPolicy | None = None

    @property
    def schema_policy(self) -> ParameterSchemaPolicy | None:
        """Return the configured version policy, or None before caller bootstrap."""
        return self._schema_policy

    def configure_schema(self, policy: ParameterSchemaPolicy | None) -> None:
        """Install the caller policy; None explicitly clears it for teardown.

        Configure before opening/creating component documents. Changing policy
        does not rewrite existing handles or files; subsequent validation uses
        the new policy. Model registration remains independent.
        """
        self._schema_policy = policy

    def require_schema_policy(self) -> ParameterSchemaPolicy:
        """Return the caller policy, or raise RuntimeError before document I/O.

        There is no framework default version. The composition root must install
        the policy alongside models before using runtime component documents.
        """
        if self._schema_policy is None:
            raise RuntimeError("ComponentRegistry schema policy is not configured")
        return self._schema_policy

    def register(self, kind: str, model: type[ComponentSchema]) -> None:
        """Register a unique kind and a ComponentSchema subclass.

        The model owns extra policy, defaults, validators and post-init hooks.
        No trial validation runs. Duplicates raise ValueError and invalid model
        types raise TypeError; either failure leaves the registry unchanged.
        """
        if kind in self._models:
            raise ValueError(f"Kind {kind!r} is already registered")
        _validate_component_model(model)
        self._models[kind] = model

    def unregister(self, kind: str) -> None:
        """Remove a kind; missing kinds raise KeyError."""
        del self._models[kind]

    def kinds(self) -> tuple[str, ...]:
        """Return an immutable registration-order snapshot without validating models.

        Unregistering and registering again places the name last. Previously
        returned tuples do not change; no factory or model hook runs.
        """
        return tuple(self._models)

    def get(
        self, kind: str, *, source: Path | None = None, component: str | None = None
    ) -> type[ComponentSchema]:
        """Look up kind or raise UnknownKindError with nearby names.

        source and component optionally locate the error in a document; neither
        changes lookup.
        """
        try:
            return self._models[kind]
        except KeyError as cause:
            raise UnknownKindError(
                source, component, kind, tuple(get_close_matches(kind, self._models))
            ) from cause


component_registry = ComponentRegistry()
role_registry = component_registry.roles
