"""Historical analysis documents for adapters that produce figures only."""

import pytest

from tests.gui.app.measure._native_save_support import SavingAdapter


@pytest.mark.parametrize("pane", ["analysis", "post_analysis"])
def test_none_result_has_empty_summary_and_inputs(pane):
    document = SavingAdapter.analysis_document(None, None, pane=pane)
    assert document.model_dump() == {"pane": pane, "parameters": {}, "summary": {}}
