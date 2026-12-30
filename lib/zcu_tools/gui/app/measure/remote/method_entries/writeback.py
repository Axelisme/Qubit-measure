"""Writeback remote method entries."""

from __future__ import annotations

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ._params import (
    optional_integer,
    optional_string,
    required_string,
)
from ._registry import RemoteMethodEntry, method_entry

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "tab.writeback_apply",
        "writeback:h_tab_writeback_apply",
        MethodSpec(
            10.0,
            "Write draft items once. Choose either names (target_name values; omitted or "
            "null takes all, [] none; subtab_id limits the pane) or "
            "stages=[{subtab_id,ids,edits?}], analysis before post_analysis, with ids "
            "from tab.writeback_preview. Checkboxes are ignored. Each edit is "
            "{id,target?,value?,edits?} for an ID listed in ids: value replaces a "
            "parameter (null sets null), edits are ordered value/select/command ops at "
            "module Spec paths. Every item is checked before the first write; a refusal "
            "is an error and writes nothing, but edits before it stay in the draft. An "
            "invalid module form is invalid_params, reason form_errors, with data.errors "
            "[{path, message}]. Then writes the active entry's global or point documents "
            "and stops at the first failure without rollback. Returns "
            "{status:completed|failed, items:[{subtab_id,id,kind,target,value,"
            "destination:{entry_name,point}}], error}; items lists only confirmed writes "
            "with their stored values. A timeout does not say whether it wrote: read "
            "tab.writeback_preview before writing again.",
            (
                required_string("tab_id"),
                ParamSpec("stages", JsonType.JSON, required=False),
                ParamSpec("names", JsonType.JSON, required=False),
                optional_string("subtab_id", "Pane: analysis|post_analysis"),
            ),
        ),
    ),
    method_entry(
        "tab.writeback_preview",
        "writeback:h_tab_writeback_preview",
        MethodSpec(
            5.0,
            "List a pane's persistent writeback draft (pure read — not a dry-run; the "
            "draft was computed once at analyze time). Requires (tab_id, subtab_id) "
            "with closed values analysis|post_analysis. Returns "
            "{has_draft, items, destination_context}; has_draft is false before any "
            "analyze produced a draft; unavailable_reasons appears only when proposals "
            "were omitted and says why; destination_context is {entry_name, point} at "
            "reply time. Global has point=null; no entry has both null. Preview "
            "does not authorize Apply. Each item: id "
            "(<kind>-<n>, prefix param|ml|record|arb), target_name (apply destination), "
            "kind (parameter|module|record|arb_asset), description, selected; "
            "arb_asset targets and samples cannot be edited. "
            "selected starts from the adapter proposal and remains manually editable. "
            "note is the adapter's plain-text explanation, or null when omitted; "
            "edits and Apply retain it without reevaluating quality. "
            "Every item includes complete "
            "current/proposed values (parameter values, or module Spec dictionaries "
            "in the same shape for current and proposed). Current is read from "
            "the active context at preview time and is null for a missing target; "
            "proposed module Specs come from the shared GUI form evaluated at the "
            "draft's capture. An invalid module form (invalid_params, reason "
            "form_errors, data.errors) fails instead of reporting an empty preview. "
            "Arb assets use current=absent|identical|different, with an Apply warning "
            "when different. Their proposed gives sample_count, "
            "duration_us and peak_abs without arrays. "
            "Without an entry, current values are null. Module items may include role_id when the proposal "
            "corresponds to a ModuleLibrary role. A complex parameter proposed "
            "is carried as "
            '{"__complex__": [re, im]} (JSON has no complex). Edit an item via '
            "draft.edit with a writeback target; the user's Edit dialog uses the same "
            "model (WYSIWYG). Optional operation_id requires that analysis result "
            "before reading the draft; replaced results are rejected.",
            (
                required_string("tab_id"),
                required_string("subtab_id", "Pane: analysis|post_analysis"),
                optional_integer("operation_id"),
            ),
            readonly=True,
        ),
    ),
)
