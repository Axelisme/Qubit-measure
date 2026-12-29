"""Fixed workflow namespace, independent of view mode and selected tab."""

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ._params import default_integer, optional_integer, optional_string, required_string
from ._registry import AgentMethodPolicy, RemoteMethodEntry, method_entry

_TAB = required_string(
    "tab_id", "Opened workflow owner, independent of current selection"
)
_RUN = required_string(
    "run_id",
    "Native workflow root: 32 lowercase hexadecimal characters ([0-9a-f]{32}), not an operation handle",
)
_REQUIRED_BATCH = ParamSpec(
    "batch", JsonType.JSON, description="Ordered logical draft operations."
)

_FORMS_REPLY = (
    "Returns {plan, tunables}, each with logical input, values and errors. A running "
    "workflow, a busy device or a failed device read is refused and leaves both drafts unchanged."
)


def _entry(
    name: str,
    description: str,
    params: tuple[ParamSpec, ...],
    *,
    readonly: bool = False,
    operation: bool = False,
) -> RemoteMethodEntry:
    return method_entry(
        f"workflow.{name}",
        f"workflow:h_workflow_{name}",
        MethodSpec(30.0, description, params, readonly=readonly),
        agent=AgentMethodPolicy(
            exposure="tool",
            tool_names=(f"workflow_{name}",),
            operation_key="workflow:{run_id}" if operation else None,
        ),
    )


METHODS: tuple[RemoteMethodEntry, ...] = (
    _entry(
        "open",
        "Open independent headless drafts for an explicit workflow name. Returns the new tab as workflow.status lists it. No GUI mode or selection prerequisite; a mounted GUI selects the new tab and switches to Workflow mode.",
        (required_string("name"),),
    ),
    _entry(
        "close",
        "Close an idle workflow owner. Returns closed=false while busy; never cancels, drains or disconnects.",
        (_TAB,),
    ),
    _entry(
        "status",
        "Read a native run snapshot, or catalog names and all opened tabs when run_id is omitted/null. Does not render figures.",
        (optional_string("run_id"),),
        readonly=True,
    ),
    _entry(
        "start",
        "Submit workflow Start under a lease exclusive with Run and other workflows. run_id is required and must be 32 lowercase hexadecimal characters (e.g. uuid4().hex); local GUI Start generates it. Invalid IDs are rejected before operation admission or hardware access. Runs both current drafts with the sources the tab already holds, like tab.run_start; edit them with draft.edit first, and call workflow.refresh_sources or workflow.reset_cfg to replace the sources. Returns pending operation_id, not native acceptance. No retry.",
        (_TAB, _RUN),
        operation=True,
    ),
    method_entry(
        "workflow.refresh_sources",
        "workflow:h_workflow_refresh_sources",
        MethodSpec(
            30.0,
            "Same as the GUI Refresh: read connected devices, recapture parameter/library/alias sources and keep both drafts. "
            + _FORMS_REPLY,
            (_TAB,),
        ),
    ),
    method_entry(
        "workflow.reset_cfg",
        "workflow:h_workflow_reset_cfg",
        MethodSpec(
            30.0,
            "Same as the GUI Defaults: read connected devices, recapture sources and replace both drafts with fresh defaults. "
            + _FORMS_REPLY,
            (_TAB,),
        ),
    ),
    method_entry(
        "workflow.cancel",
        "workflow:h_workflow_cancel",
        MethodSpec(
            30.0,
            "Match a live label or label#N and stop only that scope; omitted scope stops the whole workflow. Acknowledgement is not drain.",
            (
                _RUN,
                ParamSpec("scope", JsonType.STRING, required=False, default="workflow"),
                optional_integer("expected"),
            ),
        ),
        agent=AgentMethodPolicy(exposure="tool", tool_names=("cancel",)),
    ),
    _entry(
        "stop",
        "Request Stop. Completion and lease release wait for terminal owner delivery.",
        (_RUN,),
    ),
    _entry(
        "tunables",
        "Apply ordered logical draft ops to the run's shared tunables draft, then submit it. A refused op keeps the ones before it in the draft and submits nothing. [] submits current draft, never defaults. Returns native revision/values.",
        (_RUN, _REQUIRED_BATCH),
    ),
    _entry(
        "records",
        "Read native committed records with commit_seq strictly greater than since; terminal records remain readable.",
        (_RUN, default_integer("since", 0)),
        readonly=True,
    ),
    _entry(
        "figures",
        "List retained native figure names without rendering, including after terminal delivery.",
        (_RUN,),
        readonly=True,
    ),
    _entry(
        "figure",
        "Render an exact retained figure as png_b64 on the owner; MCP validates and delivers image content instead of base64 text.",
        (_RUN, required_string("name")),
        readonly=True,
    ),
    _entry(
        "answer",
        "Answer the exact pending_question.request_id using its answer_schema. Returns the original pending operation_id; the worker retains its lease through terminal owner delivery. Invalid answers preserve the waiting question.",
        (
            _RUN,
            required_string("request_id"),
            ParamSpec("answer", JsonType.JSON, nullable=True),
        ),
        operation=True,
    ),
)
