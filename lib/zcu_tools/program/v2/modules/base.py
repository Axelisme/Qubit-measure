from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any

from pydantic import Field, ValidationInfo
from qick.asm_v2 import QickParam

from zcu_tools.cfg_model import ConfigBase, ModuleMetadata

if TYPE_CHECKING:
    from zcu_tools.program.v2.timeline import TimelineProgramV2
    from zcu_tools.resources.context import LibrarySnapshot


def resolve_module_ref(value: Any, info: ValidationInfo) -> Any:
    if isinstance(value, str):
        if info.context is None:
            raise ValueError("ModuleLibrary context not found")
        library: LibrarySnapshot = info.context["ml"]
        return library.get_module(value)
    return value


class AbsModuleCfg(ConfigBase, ABC):
    """Native module cfg with a family tag, optional prose and display metadata.

    An empty metadata mapping is omitted when serializing. Program execution
    does not read desc or metadata.
    """

    type: str
    desc: str | None = None
    metadata: ModuleMetadata = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    @abstractmethod
    def build(self, name: str) -> Module:
        """Build the runtime module represented by this cfg."""

    @abstractmethod
    def set_param(self, name: str, value: float | QickParam) -> None:
        """Update a sweep-tunable parameter by name."""


def apply_cfg_overrides(
    cfg: AbsModuleCfg | None,
    overrides: Mapping[str, object],
    allowed: Collection[str],
) -> None:
    """Apply allowed constructor knobs in place to an already detached cfg.

    overrides maps knob names to scalar numbers, QICK sweeps or None, which
    keeps cfg. allowed lists the selected constructor TypedDict keys. Pulse,
    readout and reset constructors share this runtime guard because Python
    callers can bypass their static keyword contract. Unknown keys, including
    keys with None values, and nonnumeric values raise TypeError. Non-None
    values with cfg=None raise ValueError. cfg.set_param errors propagate.
    """
    unknown = overrides.keys() - allowed
    if unknown:
        raise TypeError(f"Unknown override keywords: {sorted(unknown)}")
    for knob, value in overrides.items():
        if value is None:
            continue
        if cfg is None:
            raise ValueError("overrides require a module cfg")
        if not isinstance(value, (float, int, QickParam)):
            raise TypeError(f"{knob}: override must be numeric, a QICK sweep or None")
        cfg.set_param(knob, value)


class Module(ABC):
    name: str

    def declare(self, prog: TimelineProgramV2) -> None:
        """Declare resources on prog before emission.

        Only modules with a timeline lowering implement this interface.
        Unsupported module types raise NotImplementedError without emission.
        """
        raise NotImplementedError(f"{type(self).__name__} has no timeline declaration")

    def lower(
        self, prog: TimelineProgramV2, *, timeline: str | None, tag: str | None
    ) -> None:
        """Emit native macros and advance by this owner's blocking duration.

        Called by prog.emit after declaration. None selects the default timeline;
        other names require fork in _body. Events share that timeline's current
        end and the owner adds rule-a duration without moving reference.
        DelayAuto instead advances native reference and rejects explicit names.
        tag belongs to this emission, not the declaration. Unsupported modules
        raise NotImplementedError.
        """
        raise NotImplementedError(f"{type(self).__name__} has no timeline lowering")

    def register_shot_mask_sources(self, prog: TimelineProgramV2) -> None:
        """Optionally register this module's sources on the program after body assembly.

        Called once per declared module per compile, in declaration order.
        Inspect recorded emissions if needed and pass physical read indices
        and callbacks to prog.register_shot_mask_source. The default adds no
        sources. Raise ValueError for unsupported source read placement.
        """
        del prog
