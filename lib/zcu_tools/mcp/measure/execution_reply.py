"""MCP projections of captured facts; queries never read the live GUI."""

from copy import deepcopy
from typing import Any, Literal

from pydantic import TypeAdapter
from pydantic_core import to_jsonable_python

from zcu_tools.core.element import ElementIdentity
from zcu_tools.format_version import YamlValue
from zcu_tools.mcp.core.reply import ToolReply

ReplyDetail = Literal["summary", "full"]


def project_control(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Return stop acknowledgement, not proof of operation completion."""
    return deepcopy(
        {
            key: snapshot[key]
            for key in (
                "execution",
                "status",
                "phase",
                "cancel_requested",
                "op",
                "gui_cancel",
                "accepted",
                "reason",
                "candidates",
            )
            if key in snapshot
        }
    )


def _pane(execution: dict[str, Any]) -> dict[str, Any]:
    result = execution.get("result") or {}
    return {
        "params": result.get("params", execution.get("params")),
        "summary": result.get("summary"),
        "invalid": result.get("invalid", []),
        "presentation": result.get("presentation"),
    }


def _step(status: str, outcome: dict[str, Any] | None = None) -> dict[str, Any]:
    step: dict[str, Any] = {"status": status}
    if outcome and outcome.get("reason") is not None:
        step["reason"] = outcome["reason"]
    return step


def _module_summary(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("A module proposal must be an object")
    summary = {
        key: deepcopy(value[key])
        for key in (
            "type",
            "freq",
            "gain",
            "phase",
            "cloned_from",
            "ro_length",
            "trig_offset",
        )
        if key in value
    }
    waveform = value.get("waveform")
    if isinstance(waveform, dict):
        summary["waveform"] = {
            key: item
            for key, item in waveform.items()
            if not isinstance(item, (dict, list))
        }
    for key in ("pulse_cfg",):
        if key in value:
            summary[key] = _module_summary(value[key])
    return summary


def _changed_paths(
    proposed: dict[str, Any], current: dict[str, Any], prefix: str = ""
) -> list[str]:
    paths = []
    for key in sorted(proposed.keys() | current.keys()):
        path = f"{prefix}.{key}" if prefix else key
        before, after = current.get(key), proposed.get(key)
        if isinstance(before, dict) and isinstance(after, dict):
            paths.extend(_changed_paths(after, before, path))
        elif key not in current or key not in proposed or before != after:
            paths.append(path)
    return paths


def _candidate(item: dict[str, Any]) -> dict[str, Any]:
    candidate: dict[str, Any] = {
        "id": item["id"],
        "kind": item.get("kind"),
        "target": item.get("target_name"),
        "proposed": deepcopy(item["proposed"]),
        "current": deepcopy(item.get("current")),
    }
    if item.get("element") is not None:
        candidate["element"] = TypeAdapter(ElementIdentity).validate_python(
            item["element"], strict=True
        )
    if item.get("kind") == "module":
        proposed = candidate["proposed"]
        current = candidate["current"]
        candidate.update(
            proposed=_module_summary(proposed),
            current=_module_summary(current),
            changes=_changed_paths(proposed, current)
            if current is not None
            else ["create"],
        )
    return candidate


def _destination(native: dict[str, Any] | None) -> dict[str, Any]:
    if not native:
        return {}
    return {"entry_name": native["entry_name"], "point": native["point"]}


def _writeback(stage: str, preview: dict[str, Any] | None) -> dict[str, Any]:
    """Project the analyzed stage's preview; no preview means no candidates."""
    context = None if preview is None else preview["destination_context"]
    items = [] if preview is None else preview["items"]
    return {
        "destination": _destination(context),
        "stages": {stage: [_candidate(item) for item in items]},
    }


def _analysis_step(execution: dict[str, Any]) -> dict[str, Any]:
    outcome = execution.get("operation_outcome")
    if outcome is not None:
        return _step(outcome["status"], outcome)
    receipt = execution["start"]
    return _step(
        "interactive"
        if execution["op"] is not None and execution["status"] == "interactive"
        else receipt["status"],
        receipt,
    )


def _script_execution(
    snapshot: dict[str, YamlValue], detail: ReplyDetail
) -> dict[str, YamlValue]:
    projected = TypeAdapter(dict[str, YamlValue]).validate_python(snapshot)
    status = projected["status"]
    preflight_runs = projected.pop("preflight_runs")
    source: dict[str, YamlValue] = {
        key: projected[key] for key in ("execution", "recipe", "path")
    }
    failure: dict[str, YamlValue] = {}
    recovery: dict[str, YamlValue] = {}
    if status == "failed":
        error = projected["error"]
        if not isinstance(error, dict):
            raise ValueError("Failed recipe is missing its error diagnostic")
        failure["failure"] = {"phase": error["phase"], "reason": error["message"]}
        if error.get("recovery") is not None:
            recovery["recovery"] = error["recovery"]
        if projected["input_schema"] is not None:
            failure["input_schema"] = projected["input_schema"]
    outcome = projected["outcome"]
    if detail == "full":
        if isinstance(outcome, dict):
            # status is already at the top level.
            projected["outcome"] = {key: outcome[key] for key in ("report", "runs")}
        return {
            **projected,
            **recovery,
            **({"runs": preflight_runs} if status == "needs_parameters" else {}),
        }
    if status == "needs_parameters":
        return {
            "status": status,
            **source,
            "runs": preflight_runs,
            "missing": projected["missing"],
            **(
                {"parameter_errors": projected["parameter_errors"]}
                if projected.get("parameter_errors")
                else {}
            ),
        }
    if isinstance(outcome, dict):
        return {
            **{key: outcome[key] for key in ("status", "report", "runs")},
            **source,
            **failure,
            **recovery,
        }
    result: dict[str, YamlValue] = {"status": status, **source}
    if projected.get("pending_question") is not None:
        result["pending_question"] = projected["pending_question"]
    if projected.get("pending_analysis") is not None:
        result["pending"] = projected["pending_analysis"]
    return result


def project_execution(
    snapshot: dict[str, Any],
    *,
    detail: ReplyDetail = "summary",
) -> dict[str, Any]:
    """Project a recipe outcome or standalone analysis without external reads.

    Every recipe reply names its recipe and the path of the file it runs. Inputs
    rejected by the recipe add input_schema to the failed reply.
    Recipe terminal summaries contain status/report/runs/execution; failed
    replies also contain failure with attempted phase and human reason, without
    a formatted traceback. Nonterminal replies retain execution and explicit
    pending question/analysis. Missing parameters retain execution, runs
    and missing. Full replies retain the complete snapshot with status at the top
    level only; their error holds the failure's phase and message. They include
    detached per-Run conditions, native analysis
    estimates/invalid paths, explicit writeback candidates and errors.
    Estimates remain at each stage\'s owner-native summary, with original values,
    stderr, units and element identities only when supplied by that owner.
    Standalone analysis retains the same native summary without recipe labels.
    """
    if "pending_question" in snapshot:
        encoded = TypeAdapter(dict[str, YamlValue]).validate_python(
            to_jsonable_python(snapshot)
        )
        return _script_execution(encoded, detail)
    return _analysis_execution(snapshot, detail=detail)


def execution_reply(waited: ToolReply) -> ToolReply:
    """Project an execution.wait result's data to its summary; keep images and is_error."""
    return ToolReply(project_execution(waited.data), waited.images, waited.is_error)


def _analysis_execution(
    snapshot: dict[str, Any], *, detail: ReplyDetail
) -> dict[str, Any]:
    """Project one standalone analysis, keyed by the only stage it runs."""
    if detail == "full":
        return deepcopy(snapshot)
    stage = snapshot["stage"]
    report = snapshot["save_report"]
    return deepcopy(
        {
            "execution": snapshot["execution"],
            "run_id": None if report is None else report["run_id"],
            "raw_data": snapshot["raw_data"],
            "tab": snapshot["tab"],
            "op": snapshot["op"],
            "status": snapshot["status"],
            "phase": snapshot["phase"],
            "cancel_requested": snapshot["cancel_requested"],
            "steps": {
                "analysis": {stage: _analysis_step(snapshot)},
                "analysis_save": {stage: _step(snapshot["save_status"])},
            },
            "analysis": {"stage": stage, stage: _pane(snapshot)},
            "artifacts": {} if report is None else report["artifacts"],
            "writeback": _writeback(stage, snapshot["writeback"]),
            "interaction": snapshot["interaction"],
            "error": snapshot["error"],
            "recovery": snapshot["recovery"],
        }
    )
