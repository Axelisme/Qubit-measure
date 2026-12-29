"""Library references inside a draft; each stands in for the contents it names."""

from collections.abc import Mapping
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, Field, JsonValue

from zcu_tools.cfg_model import ConfigBase, ModuleSpec, WaveformSpec
from zcu_tools.gui.form import FormEnv, FormModel, FormPath, InputPolicy, field_error

from ._types import model_members


class LibraryRef(FormModel):
    """Key-only input that takes the place of a module's or waveform's contents.

    Use ModuleRef or WaveformRef. name is a literal LibrarySnapshot key, not a
    role or alias; Expr envelopes are invalid and never evaluated. The field
    named by tag holds "ref" here and the family tag in inline contents, so one
    tagged union offers both.

    specs lists the persistent families this reference accepts. checked decides
    whether an authored key must exist in the captured library: a missing or
    unreadable key then fails at name. References stored inside a Spec are
    unchecked, because that Spec keeps the key as written.
    """

    tag: ClassVar[Literal["type", "style"]]
    source_kind: ClassVar[Literal["module", "waveform"]]
    specs: ClassVar[tuple[type[ConfigBase], ...]]
    checked: ClassVar[bool] = True

    name: Annotated[str, InputPolicy(expression=False)]

    @classmethod
    def draft(cls, key: str) -> dict[str, JsonValue]:
        """Return the authored input that selects key, for example {type: ref, name: key}."""
        return {cls.tag: "ref", "name": key}

    @classmethod
    def keys(cls, env: FormEnv) -> tuple[str, ...]:
        """List captured keys of the accepted families in library order; none without a library."""
        library = env.library
        if library is None:
            return ()
        keys = (
            library.waveform_keys()
            if cls.source_kind == "waveform"
            else library.module_keys()
        )
        return tuple(key for key in keys if isinstance(cls.read(key, env), cls.specs))

    @classmethod
    def read(cls, key: str, env: FormEnv) -> ConfigBase:
        """Return the captured Spec under key without materializing it.

        The family is not checked. A missing library raises ValueError, a
        missing key KeyError, and an unreadable entry ValueError.
        """
        if env.library is None:
            raise ValueError("Missing captured library")
        if cls.source_kind == "waveform":
            return env.library.waveform_spec(key)
        return env.library.module_spec(key)

    @classmethod
    def choices(cls, env: FormEnv) -> Mapping[FormPath, tuple[JsonValue, ...]]:
        """Limit a checked reference to its captured keys."""
        return {("name",): cls.keys(env)} if cls.checked else {}

    @classmethod
    def check_sources(cls, data: Mapping[str, JsonValue], env: FormEnv) -> None:
        """Require the captured Spec of a checked literal name.

        Missing or non-string names remain ordinary validation errors.
        Unexpected source exceptions propagate.
        """
        name = data.get("name")
        if not cls.checked or not isinstance(name, str):
            return
        try:
            cls.read(name, env)
        except KeyError as exc:
            raise field_error(
                ("name",),
                f"{cls.source_kind.capitalize()} {name!r} is not in the captured library",
            ) from exc
        except ValueError as exc:
            raise field_error(("name",), str(exc)) from exc


class ModuleRef(LibraryRef):
    """Reference to a library module; authored as {type: ref, name: key}."""

    tag = "type"
    source_kind = "module"
    specs = model_members(ModuleSpec, ConfigBase)

    type: Literal["ref"] = "ref"


class WaveformRef(LibraryRef):
    """Reference to a library waveform; authored as {style: ref, name: key}."""

    tag = "style"
    source_kind = "waveform"
    specs = model_members(WaveformSpec, ConfigBase)

    style: Literal["ref"] = "ref"


type ModuleInput = Annotated[ModuleRef | ModuleSpec, Field(discriminator="type")]
"""A module field's value: a library reference, or the Spec itself."""


def ref_type(annotation: object) -> type[LibraryRef] | None:
    """Return the reference offered by a module or waveform field, or None elsewhere."""
    return next(iter(model_members(annotation, LibraryRef)), None)


def content_models(annotation: object) -> tuple[type[BaseModel], ...]:
    """Return a field's model alternatives, without its library reference."""
    return tuple(
        model
        for model in model_members(annotation, BaseModel)
        if not issubclass(model, LibraryRef)
    )
