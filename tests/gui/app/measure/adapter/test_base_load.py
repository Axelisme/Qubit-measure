from __future__ import annotations

from pathlib import Path

import numpy as np
from qtpy.QtWidgets import QApplication
from zcu_tools.datafile import load
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.services.load import LoadService
from zcu_tools.gui.app.measure.services.results_index import scan_results

from tests.experiment._saving_support import NamedSavingCore, SavingCfg, SavingResult
from tests.gui.app.measure._native_save_support import (
    AnalysisSavingAdapter,
    native_save_session,
)
from tests.gui.app.measure._record_support import require_record


def test_named_run_save_listing_index_and_load_keep_the_same_identity(
    tmp_path: Path, qapp: QApplication
) -> None:
    adapter = Adapter(
        spec=NamedSavingCore.RUN_SPEC,
        make_form=AnalysisSavingAdapter.make_form,
        run=AnalysisSavingAdapter.run,
        analysis=AnalysisSavingAdapter.analysis,
        post_analysis=AnalysisSavingAdapter.post_analysis,
        guide=None,
    )
    with native_save_session(tmp_path, qapp, adapter=adapter) as session:
        session.save()
        path = session.native_data_path
        (listed,) = session.control.list_saved_runs()
        assert listed.experiment == "test/named-saving"
        index = scan_results(tmp_path)
        (run,) = index.runs
        assert run.experiment == listed.experiment
        assert index.read_cfg(run.key)["values"] == SavingCfg().model_dump(mode="json")
        assert index.read_metadata(run.key)["run_id"] == session.metadata.run_id

        session.context.clear_context()
        loaded = LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        ).load_result("tab", str(path))
        assert loaded.cfg_issue is None
        record = require_record(session.state.get_tab("tab").run)
        assert record.cfg == SavingCfg()
        assert record.metadata["experiment"] == listed.experiment
        np.testing.assert_array_equal(record.result.frequency, [1000, 1001, 1002])


def test_base_adapter_load_reads_native_record_and_full_history(
    tmp_path: Path, qapp: QApplication
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        session.save()
        path = session.native_data_path

        restored = AnalysisSavingAdapter.restore(load(path))
        record = restored.record

        assert isinstance(record, RunRecord)
        assert isinstance(record.cfg, SavingCfg)
        assert isinstance(record.result, SavingResult)
        np.testing.assert_array_equal(record.result.frequency, [1000, 1001, 1002])
        assert restored.cfg_issue is None
