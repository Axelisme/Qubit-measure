"""Construct complete library proposals without replacing referenced children."""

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


def calibrated_module_writeback(
    parameters: DocumentSetCapture,
    tested_module: AbsModuleCfg,
    *,
    target: str,
    description: str,
    field_updates: Mapping[str, CfgInputValue],
) -> ModuleWriteback:
    """Build a complete replacement from captured library Spec and exact updates.

    parameters is the Run/Load read-only capture. target is a library key or
    module slot (including scalar aliases). tested_module is its materialized
    native Run cfg. field_updates maps exact dotted Spec paths to new values.
    A path beginning with metadata. sets the literal key after that prefix to
    a finite JSON value, keeping the other captured keys. The tested cfg may
    differ at updated paths or in module metadata.

    WritebackUnavailableError means this Run has no captured module to update:
    the tested settings differ elsewhere, the alias or slot in target is unbound
    or dangling, or the captured documents are unreadable or of another format
    major. Let it propagate, so the analysis stays and the pane shows the reason.
    An invalid update value or materialization raises ValueError. Missing keys may
    raise KeyError, native asset I/O may raise OSError, and non-metadata update
    paths can also raise the field owner's AttributeError.
    The proposal retains untouched child keys and starts from captured metadata.
    No files, live selection, provenance, draft or apply state are modified.
    """
    try:
        key = parameters.library_key(target)
        library_module = ModuleCfgFactory.from_core(
            parameters.library.get_module(key),
            context=parameters.library.validation_context(),
        )
    except (
        ContextSourceUnavailableError,
        LibraryFormatError,
        ModuleSlotError,
        RoleResolutionError,
    ) as exc:
        raise WritebackUnavailableError(str(exc)) from exc
    differences = _differing_fields(
        library_module.to_dict(),
        tested_module.to_dict(),
        (),
        {tuple(path.split(".")) for path in field_updates},
    )
    if differences:
        raise WritebackUnavailableError(
            f"this Run used other settings than library module {key!r} "
            f"({', '.join(differences)}). To write back, save the settings to that "
            "module and Run again."
        )
    candidate = parameters.library.module_spec(key)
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


def _differing_fields(
    expected: object,
    actual: object,
    path: tuple[str, ...],
    ignored: set[tuple[str, ...]],
) -> list[str]:
    if path in ignored:
        return []
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        differences: list[str] = []
        for name in sorted(expected.keys() | actual.keys()):
            child_path = (*path, name)
            if name == "metadata" or child_path in ignored:
                continue
            if name not in expected or name not in actual:
                differences.append(".".join(child_path))
            else:
                differences.extend(
                    _differing_fields(expected[name], actual[name], child_path, ignored)
                )
        return differences
    if (
        isinstance(expected, list)
        and isinstance(actual, list)
        and len(expected) == len(actual)
    ):
        return [
            field
            for i, (left, right) in enumerate(zip(expected, actual, strict=True))
            for field in _differing_fields(left, right, (*path, str(i)), ignored)
        ]
    return [] if expected == actual else [".".join(path)]
