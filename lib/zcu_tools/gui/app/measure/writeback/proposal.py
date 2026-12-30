"""Construct complete library proposals from the module settings a Run used."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from zcu_tools.cfg_model import CfgInputValue, module_spec_from_raw
from zcu_tools.gui.session.context_types import ContextSourceUnavailableError
from zcu_tools.gui.session.parameters import ModuleSlotError
from zcu_tools.program.v2.modules import ModuleCfgFactory
from zcu_tools.resources.context.library import LibraryFormatError
from zcu_tools.resources.entry import RoleResolutionError
from zcu_tools.resources.parameter_fields import set_model_value

from .items import ModuleWriteback, WritebackUnavailableError

if TYPE_CHECKING:
    from zcu_tools.gui.session.parameters import DocumentSetCapture
    from zcu_tools.program.v2.modules import AbsModuleCfg


def require_run_settings[C](
    cfg: C | None, parameters: DocumentSetCapture | None
) -> tuple[C, DocumentSetCapture]:
    """Return the Run's cfg and captured parameters once both are present.

    cfg is RunRecord.cfg or a module taken from it; parameters is ctx.parameters.
    WritebackUnavailableError names the missing one. Let it propagate, so the
    analysis stays and the pane shows the reason.
    """
    if cfg is None:
        raise WritebackUnavailableError(
            "the settings saved with this Run are unreadable"
        )
    if parameters is None:
        raise WritebackUnavailableError("this Run has no captured parameters")
    return cfg, parameters


def calibrated_module_writeback(
    parameters: DocumentSetCapture,
    tested_module: AbsModuleCfg,
    *,
    target: str,
    description: str,
    field_updates: Mapping[str, CfgInputValue],
) -> ModuleWriteback:
    """Propose the module the Run used, with the calibrated fields replaced.

    tested_module is the module from the Run cfg and is not modified. Its
    settings replace the whole library module, whatever that module holds now;
    referenced waveforms become inline Specs. target is a library key or module
    slot (including scalar aliases), resolved in parameters, the Run/Load
    capture. field_updates maps exact dotted Spec paths to new values. A path
    beginning with metadata. sets the literal key after that prefix to a finite
    JSON value, keeping the other metadata keys of the Run.

    WritebackUnavailableError means the capture names no module to write: the
    alias or slot in target is unbound or dangling, or the captured documents
    are unreadable or of another format major. Let it propagate, so the analysis
    stays and the pane shows the reason. An invalid update value raises
    ValueError; an unknown update path raises the field owner's error.
    No files, live selection, provenance, draft or apply state are modified.
    """
    try:
        key = parameters.library_key(target)
    except (
        ContextSourceUnavailableError,
        LibraryFormatError,
        ModuleSlotError,
        RoleResolutionError,
    ) as exc:
        raise WritebackUnavailableError(str(exc)) from exc
    candidate = ModuleCfgFactory.to_spec(tested_module)
    metadata_updates: dict[str, CfgInputValue] = {}
    for path, value in field_updates.items():
        if path.startswith("metadata."):
            metadata_updates[path.removeprefix("metadata.")] = value
        else:
            set_model_value(candidate, path, value)
    raw = candidate.to_dict()
    if metadata_updates:
        raw["metadata"] = candidate.metadata | metadata_updates
    return ModuleWriteback(
        target_name=key,
        description=description,
        proposal=module_spec_from_raw(raw),
    )
