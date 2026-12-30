"""Measure-gui versions reported by the no-auth ``wire.version`` handshake.

Each app owns its wire contract and GUI code revision. MCP pins and compares
WIRE_VERSION; it reports GUI_VERSION without comparing it.
"""

from __future__ import annotations

# Workflow Ask answers require the exact request ID; records expose commit directories.
# Writeback previews include adapter-authored initial selection and notes.
# Library/recipe diagnostics, explicit raw-save observations and predictor files.
# Async recipe declarations use request-scoped answers and script/run cancellation.
# Writeback acceptance checks all pane IDs, then writes current owner drafts.
# Scope status/cancel replies include live_paths and ambiguous candidates.
# Analyze errors use the same failed/error completion as every other operation.
# result_state.stop_requested records frontend Stop and selector cancel requests.
# Writeback receipts, validated recipe batches, all-tone diagnostics and analysis recovery.
# value.read identifies unregistered sources with a structured reason and path.
# Record writeback uses record IDs/kinds and written.records; no sample aliases.
# Workflow records expose executor operations without program acquisition observations.
# Predictor queries require device_values and explicit v2 flux; calibration returns Phi0 correction.
# Tab admission shares domain-first reasons before wire source checks.
# Results list exposes named item issues for unenumerable Database paths.
# point.list includes parameter-only availability and per-point error diagnostics.
# Context snapshots no longer include library provenance.
# Entry info, point bindings and writeback targets use folder names, without UUIDs.
# Loaded Runs expose recorded parameter content independently of live storage.
# Point library revisions may be null; library writers accept an explicit null base.
# Point file paths use the shared parameters.yaml/library.yaml document names.
# Global/point readiness, active three files, installed-file reload and point creation.
# Writeback destinations report entry_name/nullable point without a kind field.
# Workflow Pause/Resume controls are removed; Ask uses waiting in workflow/recipe status.
# Workflow operation facts carry control evidence; device snapshots live in RunRecord metadata.
# Parameter previews expose optional registered create_kind for upsert on Apply.
# Context targets use entry_name/nullable point; global sources report kind="global".
# Named Entry windows now report their "entry" identifier in open_dialogs.
# Arb asset writeback previews and receipts expose the arb_asset kind.
# Primary analysis presentations include optional adapter-authored summary lines.
# Captured writeback can edit selected IDs across panes before Apply.
# Named figure reads bind to a committed analysis operation.
# Holder-gated open and capture methods use the named dialog registry.
# SoC connection and info replies report board data without a mock flag.
# Read-only ml_render_role returns saveable content and field errors; set_parameter, aliases_set, ml_edit and ml_create_from_role give way to file edits and reload (same revisions). Snapshot and recipe overrides use array paths (literal keys or list indices) in requests, snapshot replies and override errors.
# Results list reports native metadata identity and start time; no registration field.
# Tab cfg drafts support logical reads, descriptions and ordered atomic edits.
# Shared drafts replace legacy tab cfg RPCs; Reset and Refresh return logical input.
# Workflow drafts use draft methods; Start and Apply batches take logical draft ops.
# Writeback item drafts and submission edits use ordered ops at logical Spec paths.
# Draft replies omit wrapper tag leaves, report authored list items and preserve JSON boolean changes; writeback submission errors use Spec paths.
# operation.active reports all live handles with by, doing and elapsed_s.
# workflow.cancel defaults to the workflow root; workflow.answer requires answer.
# Scope positions are live_paths only; cancel receipts use accepted and carry no position.
# Replies drop constant and duplicated fields; last_exchange is null while an Ask waits.
# operation.await answers completed or pending at once and takes no timeout.
# operation.await no longer carries feedback for a cancelled operation.
# results.list takes entry, experiment, search and limit; replies add total and drop search_text and figure_paths.
# tab.interact is gone and analysis start replies carry no interactive flag.
# ml_render_role drops partition; library keys and snapshot paths are component.name.
# tab.writeback_preview adds unavailable_reasons when proposals were omitted.
# draft.read drops seed diagnostics; tab.describe_cfg, tab.edit_cfg and tab.run_cfg_command are gone.
# Edit lists keep the ops before a refused one; workflow.start takes no batches; workflow.refresh_sources and reset_cfg are new; tab Reset, Refresh and Run take no aliases.
# A library reference is one level: option values are {type: ref, name} or {type: kind}, and error paths have no module segment.
# tab.writeback_apply replaces writeback_begin, writeback_write, writeback_accept and writeback_receipt.
# workflow.start takes only tab_id and returns the run_id it generated.
# tab.save_artifacts is the only Save, rewrites everything by default and selects artifacts by name; replies list files per artifact.
# Workflow status reads finishing from the script's end until its tab is released.
# resources.versions and view.snapshot are gone.
# state.readiness replaces state.has_* and context.active; context.labels is gone; soc.connect drops kind; unknown tabs carry reason unknown_tab.
# Analyze and Post starts are refused with reason analysis_options_failed when their options could not be prepared.
# predictor.calibrate is readonly, so observers can call it.
WIRE_VERSION = 173

# Bump for meaningful GUI code changes that need a reload signal.
# Wire-contract changes bump both versions.
GUI_VERSION = 206
