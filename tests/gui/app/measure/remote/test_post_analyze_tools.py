"""Post-analysis dispatch handlers (Phase 4 dual-end RPC).

Drives tab.post_analyze and tab.get_post_analyze_result against a mock Controller. The success path spies start_post_analyze without a full
run+analyze pipeline; the gate path asserts the same fast-fail the carrier layer
enforces (no primary analyze result -> precondition_failed).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from zcu_tools.gui.app.measure.adapter import Adapter, PostAnalysis
from zcu_tools.gui.app.measure.services import AdmissionDecision
from zcu_tools.gui.app.measure.state import PaneTransitionPreview
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

from tests.gui.app.measure._synthetic import EmptyParams, SampleAdapter, SampleParams

from ._helpers import await_operation, call, open_client
from ._helpers import dispatch_handler as _dispatch


def _snapshot(*, has_analyze_result: bool, post_params: object) -> SimpleNamespace:
    """Minimal pane-qualified snapshot consumed by the post handlers."""
    return SimpleNamespace(
        analysis=SimpleNamespace(
            result=object() if has_analyze_result else None,
            has_result=has_analyze_result,
        ),
        post_analysis=SimpleNamespace(
            params=post_params, has_writeback_draft=False, result=None, has_result=False
        ),
    )


_DEFAULT = object()


def _ctrl(*, has_analyze_result: bool = True, post_params: object = _DEFAULT):
    if post_params is _DEFAULT:
        post_params = EmptyParams()
    ctrl = MagicMock()
    ctrl.has_tab.return_value = True
    ctrl.preview_pane_transition.return_value = PaneTransitionPreview(
        analysis_result=False,
        analysis_writeback=False,
        post_analysis_result=False,
        post_analysis_writeback=False,
    )
    ctrl.admit.return_value = (
        AdmissionDecision(True, None, "")
        if has_analyze_result
        else AdmissionDecision(False, "no_analyze_result", "No primary result")
    )
    ctrl.get_tab_snapshot.return_value = _snapshot(
        has_analyze_result=has_analyze_result, post_params=post_params
    )
    ctrl.start_post_analyze.return_value = 77
    ctrl.analysis_result_read_timeout_seconds.return_value = 5.0
    return ctrl


# ---------------------------------------------------------------------------
# tab.post_analyze
# ---------------------------------------------------------------------------


def test_start_with_primary_result_starts_op():
    """A primary analyze result starts post-analysis with its zero-field params."""
    ctrl = _ctrl()
    res = _dispatch(ctrl, "tab.post_analyze", {"tab_id": "t", "updates": {}})
    assert res == {
        "operation_id": 77,
        "result_read_timeout_seconds": 5.0,
        "recovery": {
            "rpc": "tab.get_post_analyze_result",
            "params": {"tab_id": "t", "operation_id": 77},
            "stage": "post",
        },
        "params": {},
        "invalidated_on_success": [],
    }
    ctrl.start_post_analyze.assert_called_once()
    args, _ = ctrl.start_post_analyze.call_args
    assert args == ("t", EmptyParams())


def test_start_without_primary_result_fast_fails():
    """No primary analyze result -> precondition_failed with the true reason,
    before the downstream 'no post params' check (mirrors tab.analyze)."""
    ctrl = _ctrl(has_analyze_result=False)
    with pytest.raises(RemoteError) as excinfo:
        _dispatch(ctrl, "tab.post_analyze", {"tab_id": "t", "updates": {}})
    assert excinfo.value.code is ErrorCode.PRECONDITION_FAILED
    assert excinfo.value.reason == "no_analyze_result"
    ctrl.start_post_analyze.assert_not_called()


def test_start_unknown_tab_rejected():
    ctrl = _ctrl()
    ctrl.admit.return_value = AdmissionDecision(False, "unknown_tab", "Unknown tab")
    with pytest.raises(RemoteError) as excinfo:
        _dispatch(ctrl, "tab.post_analyze", {"tab_id": "nope", "updates": {}})
    assert excinfo.value.code is ErrorCode.INVALID_PARAMS


def test_start_invalid_update_field_rejected():
    """An update key the param dataclass does not have -> invalid_params (the
    dataclasses.replace TypeError is translated, not leaked)."""
    ctrl = _ctrl()
    with pytest.raises(RemoteError) as excinfo:
        _dispatch(ctrl, "tab.post_analyze", {"tab_id": "t", "updates": {"nope": 1}})
    assert excinfo.value.code is ErrorCode.INVALID_PARAMS
    ctrl.start_post_analyze.assert_not_called()


# ---------------------------------------------------------------------------
# Post-analysis result
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tab.get_post_analyze_result
# ---------------------------------------------------------------------------


def test_get_result_summarizes():
    ctrl = _ctrl()
    result = {
        "ge_radius": 0.37,
        "confusion": [[1.0, 0.0], [0.0, 1.0]],
    }
    ctrl.get_post_analyze_result.return_value = result
    ctrl.get_tab_snapshot.return_value.post_analysis.result = result
    ctrl.get_tab_snapshot.return_value.post_analysis.has_result = True
    res = _dispatch(ctrl, "tab.get_post_analyze_result", {"tab_id": "t"})
    assert res == {
        "summary": {
            "ge_radius": 0.37,
            "confusion": [[1.0, 0.0], [0.0, 1.0]],
        },
        "invalid": [],
    }


def test_get_result_none_when_absent():
    ctrl = _ctrl()
    ctrl.get_post_analyze_result.return_value = None
    res = _dispatch(ctrl, "tab.get_post_analyze_result", {"tab_id": "t"})
    assert res == {"summary": None, "invalid": []}


def _completed_run(fx, sock, tab_id):
    operation_id = fx.ctrl.run_analyze_control.start_run(tab_id)
    terminal = await_operation(sock, operation_id)["result"]
    assert terminal["status"] == "finished"
    return operation_id


@pytest.mark.parametrize("source", ["primary", "run"])
def test_post_control_rejects_replaced_source_without_starting(fx, source):
    fx.registry.register(
        "with-post",
        Adapter(
            spec=SampleAdapter.spec,
            make_form=SampleAdapter.make_form,
            run=SampleAdapter.run,
            guide=None,
            analysis=SampleAdapter.analysis,
            post_analysis=PostAnalysis(fn=lambda req, *, plots: req.analyze_result),
        ),
    )
    tab = fx.ctrl.tab_control.new_tab("with-post")
    with open_client(fx.service.port) as sock:
        run = _completed_run(fx, sock, tab)
        primary = call(sock, "tab.analyze", {"tab_id": tab})["result"]["operation_id"]
        assert await_operation(sock, primary)["result"]["status"] == "finished"
        before = call(sock, "tab.snapshot", {"tab_id": tab})["result"]
        with pytest.raises(FailedPreconditionError) as rejected:
            fx.ctrl.run_analyze_control.start_post_analyze(
                tab,
                SampleParams(),
                operation_id=primary + 1000 if source == "primary" else primary,
                run_operation_id=run + 1000 if source == "run" else run,
            )
        assert rejected.value.reason_code == "result_superseded"
        assert call(sock, "tab.snapshot", {"tab_id": tab})["result"] == before


@pytest.mark.parametrize("source", ["primary", "run", "matching", "omitted"])
def test_post_analysis_uses_requested_sources_before_following_the_pane(
    fx, monkeypatch, source
):
    tab = fx.ctrl.tab_control.new_tab("fake")
    with open_client(fx.service.port) as sock:
        run = _completed_run(fx, sock, tab)
        primary = call(sock, "tab.analyze", {"tab_id": tab})["result"]["operation_id"]
        assert await_operation(sock, primary)["result"]["status"] == "finished"
        fx.state.get_tab(tab).adapter = Adapter(
            spec=SampleAdapter.spec,
            make_form=SampleAdapter.make_form,
            run=SampleAdapter.run,
            guide=None,
            analysis=SampleAdapter.analysis,
            post_analysis=PostAnalysis(fn=lambda req, *, plots: req.analyze_result),
        )
        fx.state.update_tab_post_analyze_param_instance(tab, SampleParams())
        before = call(sock, "tab.snapshot", {"tab_id": tab})["result"]
        fx.view.select_tab_pane.reset_mock()
        params = {"tab_id": tab}
        if source != "omitted":
            params.update(
                operation_id=primary + 1000 if source == "primary" else primary,
                run_operation_id=run + 1000 if source == "run" else run,
            )
        reply = call(sock, "tab.post_analyze", params)
        terminal = {}
        if reply["ok"]:
            terminal = await_operation(sock, reply["result"]["operation_id"])
        if source in ("primary", "run"):
            assert reply["ok"] is False, reply
            assert reply["error"]["reason"] == "result_superseded"
            assert call(sock, "tab.snapshot", {"tab_id": tab})["result"] == before
            fx.view.select_tab_pane.assert_not_called()
        else:
            assert reply["ok"] is True, reply
            assert terminal["result"]["status"] == "finished", terminal
            result = call(sock, "tab.get_post_analyze_result", {"tab_id": tab})[
                "result"
            ]
            assert result["summary"]["peak"] > 0
            fx.view.select_tab_pane.assert_called_with(tab, "post_analysis")
