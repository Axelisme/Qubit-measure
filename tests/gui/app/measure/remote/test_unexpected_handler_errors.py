from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from zcu_tools.gui.app.measure.remote.handlers.analysis import h_tab_analyze
from zcu_tools.gui.app.measure.remote.handlers.connection_device import (
    h_soc_connect,
)
from zcu_tools.gui.app.measure.remote.handlers.context import h_value_read
from zcu_tools.gui.app.measure.remote.handlers.run_save import (
    h_tab_load_data,
    h_tab_run_start,
    h_tab_save_artifacts,
)
from zcu_tools.gui.app.measure.remote.handlers.view import (
    h_tab_get_figure,
)
from zcu_tools.gui.app.measure.services import AdmissionDecision
from zcu_tools.gui.session.value_lookup import ProviderError


@dataclass(frozen=True)
class _AnalyzeParams:
    repetitions: int = 1


def _assert_escapes_unchanged(call: Any, error: BaseException) -> None:
    with pytest.raises(type(error)) as exc_info:
        call()
    assert exc_info.value is error


def test_run_and_analyze_runtime_errors_escape_handlers_unchanged() -> None:
    ctrl = MagicMock()
    ctrl.admit.return_value = AdmissionDecision(True, None, "")
    run_error = RuntimeError("run programmer bug")
    run_control = MagicMock()
    run_control.has_tab.return_value = True
    run_control.start_run.side_effect = run_error
    _assert_escapes_unchanged(
        lambda: h_tab_run_start(
            # tolerated(cast): This namespace supplies admission, run control and render_view, not a nominal adapter.
            cast(
                Any,
                SimpleNamespace(
                    ctrl=ctrl, run_analyze_control=run_control, render_view=MagicMock()
                ),
            ),
            {"tab_id": "t1", "expected": {"cfg_id": "cfg-t1", "revision": "0"}},
        ),
        run_error,
    )

    analyze_error = RuntimeError("analyze programmer bug")
    analyze_control = MagicMock()
    analyze_control.has_tab.return_value = True
    analyze_control.get_tab_snapshot.return_value = SimpleNamespace(
        interaction=SimpleNamespace(has_run_result=True),
        artifacts=(),
        run=None,
        analysis=SimpleNamespace(params=_AnalyzeParams(), has_writeback_draft=False),
        post_analysis=None,
        capabilities=SimpleNamespace(analysis=None),
    )
    analyze_control.analyze.side_effect = analyze_error
    _assert_escapes_unchanged(
        lambda: h_tab_analyze(
            # tolerated(cast): This namespace supplies admission, analysis control and render_view, not a nominal adapter.
            cast(
                Any,
                SimpleNamespace(
                    ctrl=ctrl,
                    run_analyze_control=analyze_control,
                    render_view=MagicMock(),
                ),
            ),
            {"tab_id": "t1", "updates": {}},
        ),
        analyze_error,
    )


def test_provider_error_escapes_value_handler_unchanged() -> None:
    error = ProviderError("ctx.value", "provider", RuntimeError("provider bug"))
    control = MagicMock()
    control.read_value_source.side_effect = error
    _assert_escapes_unchanged(
        lambda: h_value_read(
            # tolerated(cast): Value read requires RemoteControlAdapter but this provider failure uses only context_control.
            cast(Any, SimpleNamespace(context_control=control)),
            {"key": "ctx.value", "type": None},
        ),
        error,
    )


def test_load_and_save_runtime_errors_escape_handlers_unchanged() -> None:
    ctrl = MagicMock()
    ctrl.admit.return_value = AdmissionDecision(True, None, "")
    load_error = RuntimeError("load programmer bug")
    load_control = MagicMock()
    load_control.has_tab.return_value = True
    load_control.load_tab_result.side_effect = load_error
    _assert_escapes_unchanged(
        lambda: h_tab_load_data(
            # tolerated(cast): This namespace supplies admission and load control, not a nominal adapter.
            cast(Any, SimpleNamespace(ctrl=ctrl, run_analyze_control=load_control)),
            {"tab_id": "t1", "data_path": "result.hdf5"},
        ),
        load_error,
    )

    save_error = OSError("save disk failed")
    save_control = MagicMock()
    save_control.save_artifacts.side_effect = save_error
    _assert_escapes_unchanged(
        lambda: h_tab_save_artifacts(
            # tolerated(cast): Save requires RemoteControlAdapter; this fake supplies its tab lookup and save_control.
            cast(
                Any,
                SimpleNamespace(
                    save_control=save_control,
                    tab_control=MagicMock(),
                    render_view=MagicMock(),
                ),
            ),
            {
                "tab_id": "t1",
                "artifacts": None,
                "comment": "",
                "run_operation_id": None,
                "operation_id": None,
            },
        ),
        save_error,
    )


def test_figure_runtime_error_escapes_handler_unchanged() -> None:
    error = RuntimeError("canvas invariant")
    render_view = MagicMock()
    render_view.take_figure_screenshot_for_subtab.side_effect = error
    tab_control = MagicMock()
    tab_control.has_tab.return_value = True
    _assert_escapes_unchanged(
        lambda: h_tab_get_figure(
            # tolerated(cast): Figure capture requires RemoteControlAdapter; this fake supplies tab_control and render_view.
            cast(
                Any, SimpleNamespace(render_view=render_view, tab_control=tab_control)
            ),
            {"tab_id": "t1", "subtab_id": "run", "out_path": None},
        ),
        error,
    )


def test_soc_connect_runtime_error_escapes_handler_unchanged() -> None:
    error = RuntimeError("SoC connection failed")
    ctrl = MagicMock()
    ctrl.connect_sync.side_effect = error
    _assert_escapes_unchanged(
        lambda: h_soc_connect(
            # tolerated(cast): SoC connect requires RemoteControlAdapter but this failure uses only ctrl.connect_sync.
            cast(Any, SimpleNamespace(ctrl=ctrl)),
            {"ip": "192.0.2.1", "port": 8888},
        ),
        error,
    )
