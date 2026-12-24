"""Context remote method entries."""

from __future__ import annotations

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ._params import (
    optional_string,
    required_string,
)
from ._registry import AgentMethodPolicy, RemoteMethodEntry, method_entry

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "context.reload",
        "context_reload:h_context_reload",
        MethodSpec(
            10.0,
            "Reload one edited file belonging to any installed document set. "
            "path must be an absolute parameters, library or aliases owner path. "
            "entry.info.files lists only the active set; switch to global before editing global files. expected_revision must be explicitly supplied "
            "and match the installed base, not the edited disk hash. Null expects "
            "a missing library or aliases base. Read/validate/install/publish once without "
            "writing or repairing disk. Return {document, path, revision}. "
            "Invalid path/contents return invalid_params with path and cause; "
            "stale base returns precondition_failed/revision_mismatch; non-holder "
            "returns not_holder through dispatch. Failures retain installed state. "
            "No hidden retry, selection change or refresh of fixed tab captures.",
            (
                required_string("path", "Absolute installed owner file path"),
                ParamSpec(
                    "expected_revision",
                    JsonType.STRING,
                    required=True,
                    nullable=True,
                    description="Required installed base SHA-256, or null for a missing library or aliases base",
                ),
            ),
        ),
    ),
    method_entry(
        "context.labels",
        "context:h_context_labels",
        MethodSpec(
            5.0,
            "List context labels",
            readonly=True,
        ),
    ),
    method_entry(
        "context.active",
        "context:h_context_active",
        MethodSpec(
            5.0,
            "Active context label",
            readonly=True,
        ),
        agent=AgentMethodPolicy(exposure="internal"),
    ),
    method_entry(
        "context.snapshot",
        "context:h_context_snapshot",
        MethodSpec(
            15.0,
            "Read the published parameter context: {target, point, library, aliases}. "
            "aliases contains ordered {alias, value, resolved} rows; failed rows have "
            "resolved=null and error. All come from one fixed capture without kind checks. "
            "target is a global or point document-set locator: entry_name and point=null for global, or a point label. "
            "point and library are complete working-unit native documents: point includes "
            "components and metadata; library contains Specs without asset "
            "materialization. "
            "Complex numbers use {__complex__: [real, imag]}. May return large or sensitive data; "
            "summaries=true preserves dict trees and scalars and describes array/list leaves. "
            "path selects a complete subtree, takes priority over summaries, and returns "
            "{target, aliases, path, value}. Pass a path array starting with target, point, library or aliases. "
            "Strings are literal keys; nonnegative integers index lists. Invalid paths name the first bad segment. "
            "Full reads validate every schema and wire value. Path reads validate only the "
            "selected subtree; summaries validate emitted fields and described sequence structure, "
            "not hidden elements. Unsupported or nonfinite values actually emitted fail the read.",
            (
                ParamSpec("summaries", JsonType.BOOLEAN, required=False, default=False),
                ParamSpec(
                    "path",
                    JsonType.ARRAY,
                    required=False,
                    omit_when_missing=True,
                    array_item_type="path_segment",
                ),
            ),
            readonly=True,
        ),
    ),
    method_entry(
        "value.list",
        "context:h_value_list",
        MethodSpec(
            5.0,
            "List registered read-only value sources. Returns "
            "{values: [{key, type, owner, description}]}. These are escape-hatch "
            "resolve-once sources for rare defaults and agent reads; prefer typed "
            "RPCs when a stable API exists.",
            readonly=True,
        ),
    ),
    method_entry(
        "value.read",
        "context:h_value_read",
        MethodSpec(
            5.0,
            "Resolve one registered value source immediately. Returns "
            "{key, type, owner, description, value}. Optional 'type' is one of "
            "int|float|str|bool and must match the registered source type. "
            "An unregistered key returns invalid_params with reason=unregistered_source "
            "and data.path naming the missing source.",
            (
                required_string(
                    "key", "Registered value source key, e.g. device.flux.value"
                ),
                optional_string(
                    "type", "Optional expected type: int, float, str, or bool"
                ),
            ),
            readonly=True,
        ),
    ),
    method_entry(
        "context.ml_list_roles",
        "context:h_context_ml_list_roles",
        MethodSpec(
            5.0,
            "List library templates for context.ml_render_role. Returns "
            "{roles: [{role_id, label, item_kind, default_name}]}. "
            "default_name may contain {alias} placeholders, as in {qubit}.pi_amp. "
            "Render a role to get its saved content and any fields to complete.",
            readonly=True,
        ),
    ),
    method_entry(
        "context.ml_render_role",
        "context:h_context_ml_render_role",
        MethodSpec(
            10.0,
            "Render one role from context.ml_list_roles using a fixed focused capture. "
            "Returns {kind, default_name, content, errors}. "
            "default_name is a library key, or empty when the role suggests none "
            "or one of its aliases is unset. "
            "Fill every field named in errors before saving: each error has "
            "an array path in saved content and a message. An empty list means "
            "content is a valid Spec. Insert it under "
            "components.<component>.<name> in library.yaml, then reload. "
            "Missing required alias bindings, unknown roles, and Slots bound to "
            "incompatible module families return invalid_params. "
            "Does not write or change focus or existing captures.",
            (required_string("role_id", "Role id from context.ml_list_roles"),),
            readonly=True,
        ),
    ),
)
