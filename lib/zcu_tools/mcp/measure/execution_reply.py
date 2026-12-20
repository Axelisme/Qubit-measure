"""MCP projections of captured facts; queries never read the live GUI."""

from copy import deepcopy
from typing import Any, Literal

from pydantic import TypeAdapter
from pydantic_core import to_jsonable_python

from zcu_tools.core.element import ElementIdentity
from zcu_tools.format_version import YamlValue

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


def _pane(execution: dict[str, Any] | None) -> dict[str, Any] | None:
    if execution is None:
        return None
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
        "resolved_target": item.get("resolved_target"),
        "proposed": deepcopy(item.get("proposed", item.get("proposed_value"))),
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


def _writeback(
    primary_execution: dict[str, Any] | None, post_execution: dict[str, Any] | None
) -> dict[str, Any]:
    primary = (primary_execution or {}).get("writeback") or {}
    post = (post_execution or {}).get("writeback") or {}
    return {
        "destination": _destination(
            primary.get("destination_context") or post.get("destination_context")
        ),
        "stages": {
            "primary": [_candidate(item) for item in primary.get("items", [])],
            "post": [_candidate(item) for item in post.get("items", [])],
        },
        "requires": primary.get("requires", []) + post.get("requires", []),
        "receipts": (),
    }


def _analysis_step(execution: dict[str, Any] | None) -> dict[str, Any]:
    if execution is None:
        return _step("not_started")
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


def _analysis_save_step(execution: dict[str, Any] | None) -> dict[str, Any]:
    return _step(execution["save_status"] if execution else "not_started")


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
    if status == "failed":
        error = projected["error"]
        if not isinstance(error, dict):
            raise ValueError("Failed recipe is missing its error diagnostic")
        failure["failure"] = {"phase": error["phase"], "reason": error["message"]}
        if error.get("recovery") is not None:
            failure["recovery"] = error["recovery"]
        if projected["input_schema"] is not None:
            failure["input_schema"] = projected["input_schema"]
    if detail == "full":
        return {
            **projected,
            **failure,
            **({"runs": preflight_runs} if status == "needs_parameters" else {}),
        }
    if status == "needs_parameters":
        return {
            "status": status,
            **source,
            "runs": preflight_runs,
            "missing": projected["missing"],
            "outcome": None,
            **(
                {"parameter_errors": projected["parameter_errors"]}
                if projected.get("parameter_errors")
                else {}
            ),
        }
    outcome = projected.get("outcome")
    if isinstance(outcome, dict):
        return {
            **{key: outcome[key] for key in ("status", "report", "runs")},
            **source,
            **failure,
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
    pending question/analysis. Missing parameters retain execution, runs,
    missing and outcome=None. Full replies retain
    the complete snapshot, including detached per-Run conditions, native analysis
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


def _analysis_execution(
    snapshot: dict[str, Any], *, detail: ReplyDetail
) -> dict[str, Any]:
    """Project one standalone analysis; the stage that did not run stays empty."""
    if detail == "full":
        return deepcopy(snapshot)
    stage = snapshot["stage"]
    primary = snapshot if stage == "primary" else None
    post = snapshot if stage == "post" else None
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
                "analysis": {
                    "primary": _analysis_step(primary),
                    "post": _analysis_step(post),
                },
                "analysis_save": {
                    "primary": _analysis_save_step(primary),
                    "post": _analysis_save_step(post),
                },
            },
            "analysis": {
                "stage": stage,
                "primary": _pane(primary),
                "post": _pane(post),
            },
            "artifacts": {} if report is None else report["artifacts"],
            "writeback": _writeback(primary, post),
            "interaction": snapshot["interaction"],
            "invalid": (snapshot["result"] or {}).get("invalid", []),
            "error": snapshot["error"],
            "recovery": snapshot["recovery"],
        }
    )
