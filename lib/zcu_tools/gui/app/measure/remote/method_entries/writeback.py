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
        "tab.writeback_begin",
        "writeback:h_tab_writeback_begin",
        MethodSpec(
            5.0,
            "Reserve a once-only submission_id for tab_id without writing or granting "
            "admission. Supply it to writeback_write or writeback_accept. Begin does "
            "not mean any item was written. IDs last for this GUI lifetime only.",
            (required_string("tab_id"),),
        ),
    ),
    method_entry(
        "tab.writeback_receipt",
        "writeback:h_tab_writeback_receipt",
        MethodSpec(
            5.0,
            "Query submission_id: returns status pending|completed|failed, tab_id, "
            "completed [{subtab_id,item:{id,kind,target,value,destination}}] and error. "
            "Destination identifies the fixed entry_name/point. Values are retained "
            "confirmed writes, not a fresh preview. Pending means reserved or still "
            "running, not that no writes occurred. After a timeout, check this status "
            "before deciding whether to resubmit. No retry or rollback.",
            (required_string("submission_id"),),
            readonly=True,
        ),
    ),
    method_entry(
        "tab.writeback_accept",
        "writeback:h_tab_writeback_accept",
        MethodSpec(
            10.0,
            "Accept stages=[{subtab_id,ids,edits?}] in Primary then Post order. "
            "Each edit uses the tab.writeback_write item format for a selected ID. "
            "The owner checks IDs and applies draft edits before any context write, "
            "then uses the resulting values and current destinations. Returns "
            "{status,written:[{subtab_id,ids}],error}, retaining only confirmed successful "
            "prefixes on write failure, without retry or rollback. Confirmed IDs are not "
            "written-value snapshots. A reserved submission_id "
            "retains actual confirmed values via tab.writeback_receipt. Duplicate "
            "submissions are rejected. Timeout is not a failed-write outcome.",
            (
                required_string("tab_id"),
                ParamSpec("stages", JsonType.JSON, required=True),
                optional_string("submission_id", "Reserved once-only writeback ID"),
            ),
        ),
    ),
    method_entry(
        "tab.writeback_write",
        "writeback:h_tab_writeback_write",
        MethodSpec(
            10.0,
            "Edit write=[{id,target?,value?,edits?}] sequentially in the shared draft. "
            "Module edits use ordered value/select/command ops at Spec paths, without "
            "generated wrappers. An edit failure, "
            "including a listed module whose form is invalid, preserves the draft "
            "prefix and starts no context write; an invalid module form fails with "
            "invalid_params, reason form_errors and data.errors [{path, message}]. "
            "After all edits succeed, apply only the listed IDs once without changing "
            "GUI selection. Returns {written:[{id,kind,target,before,after}]} with "
            "complete actual destination values. Kinds are parameter|module|record|arb_asset; "
            "cross-kind names may coincide. Empty write is a no-op. Explicit null "
            "value sets an md value to null; omission keeps its proposal. "
            "Requires an open entry; Apply uses its then-active global or point documents. "
            "Context apply retains existing failure semantics, not cross-file atomicity. "
            "A reserved submission_id retains confirmed values via tab.writeback_receipt; "
            "duplicate submission is rejected. Check status before resubmitting on timeout.",
            (
                required_string("tab_id"),
                required_string("subtab_id", "Pane: analysis|post_analysis"),
                ParamSpec("write", JsonType.JSON, required=True),
                optional_string("submission_id", "Reserved once-only writeback ID"),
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
