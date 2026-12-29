"""Shared draft remote method entries."""

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ._params import required_object
from ._registry import AgentMethodPolicy, RemoteMethodEntry, method_entry

_TARGET = required_object(
    "target",
    "Draft address: {kind: 'tab', tab_id}, "
    "{kind: 'workflow', tab_id, form: 'plan'|'tunables'}, or "
    "{kind: 'writeback', tab_id, pane: 'analysis'|'post_analysis', id}.",
)

# Handlers keep the original path in structured errors, including malformed JSON.
_PATH = ParamSpec(
    "path", JsonType.JSON, nullable=True, description="Logical path array."
)
_READ_PATH = ParamSpec(
    "path",
    JsonType.JSON,
    required=False,
    default=[],
    nullable=True,
    description="Logical path array. Omit for the root.",
)

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "draft.read",
        "draft:h_draft_read",
        MethodSpec(
            5.0,
            "Read authored input, ordinary leaf values, and errors at a logical "
            "path. Omit path for the root.",
            (_TARGET, _READ_PATH),
            readonly=True,
        ),
        agent=AgentMethodPolicy("tool", ("draft_read",)),
    ),
    method_entry(
        "draft.describe",
        "draft:h_draft_describe",
        MethodSpec(
            5.0,
            "Describe one active logical field and its direct children, with "
            "authored input, preview status, source, and readonly observations.",
            (_TARGET, _PATH),
            readonly=True,
        ),
        agent=AgentMethodPolicy("tool", ("draft_describe",)),
    ),
    method_entry(
        "draft.edit",
        "draft:h_draft_edit",
        MethodSpec(
            5.0,
            "Install ordered value, select, or command operations. The first "
            "refused one stops the list; those before it stay in the draft and the "
            "error names its index. "
            "Ordinary invalid values remain; returns changed and full errors.",
            (
                _TARGET,
                ParamSpec(
                    "ops",
                    JsonType.JSON,
                    description="Ordered array of {path, value|select|command} objects.",
                ),
            ),
        ),
        agent=AgentMethodPolicy("tool", ("draft_edit",)),
    ),
)
