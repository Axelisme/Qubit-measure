"""Public artifact handover, Save manager, save commands and save-center entry points.

State and application composition use this package, not its implementation files.
Qt widgets and save commands load only when requested; adapter handover does not
construct the app, a writer or a widget.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .handover import ArtifactHandover
from .manager import (
    ArtifactSnapshot,
    OutputSnapshot,
    SaveManager,
    SaveStatus,
    has_unsaved_data,
)

if TYPE_CHECKING:
    from .control import SaveControlFacet, SaveControlPort, SavedRunInfo
    from .save_center import ArtifactSaveCenter

__all__ = [
    "ArtifactHandover",
    "ArtifactSnapshot",
    "OutputSnapshot",
    "SaveStatus",
    "SaveManager",
    "has_unsaved_data",
    "SaveControlFacet",
    "SaveControlPort",
    "SavedRunInfo",
    "ArtifactSaveCenter",
]

_EXPORT_MODULES = {
    "SaveControlFacet": ".control",
    "SaveControlPort": ".control",
    "SavedRunInfo": ".control",
    "ArtifactSaveCenter": ".save_center",
}


def __getattr__(name: str) -> object:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
