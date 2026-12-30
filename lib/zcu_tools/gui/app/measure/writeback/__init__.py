"""Writeback proposals, opaque drafts, app controls and the Qt review widget.

Proposal imports do not load app services or Qt. Controls and views load only
when requested, so adapter authors can use the proposal interface independently.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .items import (
    ArbAssetWriteback,
    ModuleWriteback,
    ParameterWriteback,
    RecordWriteback,
    WritebackItem,
    WritebackUnavailableError,
    writeback_kind,
)

if TYPE_CHECKING:
    from .contracts import (
        PaneWrite,
        Submission,
        WritebackEdit,
        WritebackPane,
        WritebackValues,
        WrittenItem,
    )
    from .control import WritebackControlFacet, WritebackControlPort
    from .proposal import calibrated_module_writeback, require_run_settings
    from .service import WritebackDraft, WritebackService
    from .widget import WritebackWidget

__all__ = [
    "ArbAssetWriteback",
    "ModuleWriteback",
    "calibrated_module_writeback",
    "require_run_settings",
    "ParameterWriteback",
    "RecordWriteback",
    "WritebackItem",
    "WritebackUnavailableError",
    "WritebackControlFacet",
    "WritebackControlPort",
    "WritebackPane",
    "WritebackDraft",
    "WritebackEdit",
    "PaneWrite",
    "Submission",
    "WrittenItem",
    "WritebackService",
    "WritebackValues",
    "WritebackWidget",
    "writeback_kind",
]

_EXPORT_MODULES = {
    "calibrated_module_writeback": ".proposal",
    "require_run_settings": ".proposal",
    "WritebackControlFacet": ".control",
    "WritebackControlPort": ".control",
    "WritebackPane": ".contracts",
    "PaneWrite": ".contracts",
    "Submission": ".contracts",
    "WrittenItem": ".contracts",
    "WritebackDraft": ".service",
    "WritebackEdit": ".contracts",
    "WritebackService": ".service",
    "WritebackValues": ".contracts",
    "WritebackWidget": ".widget",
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
