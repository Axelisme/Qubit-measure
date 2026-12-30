"""An experiment declaration is a fixed value that says which stages exist."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any, Literal

import pytest
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalysisMode,
    PostAnalysis,
)

from tests.gui.app.measure._native_save_support import SavingAdapter
from tests.gui.app.measure._offline_app import experiment


def _nothing(req: Any, *, plots: Any) -> None:
    return None


@pytest.mark.parametrize("has_post", [False, True])
@pytest.mark.parametrize("has_primary", [False, True])
def test_the_declared_stages_are_the_offered_ones(
    has_primary: bool, has_post: bool
) -> None:
    offered = experiment(
        analysis=Analysis(fn=_nothing) if has_primary else None,
        post_analysis=PostAnalysis(fn=_nothing) if has_post else None,
    ).capabilities
    assert offered.analysis is (AnalysisMode.FIT if has_primary else AnalysisMode.NONE)
    assert offered.post_analysis is has_post
    assert offered.load_data


@pytest.mark.parametrize("pane", ["analysis", "post_analysis"])
def test_a_result_without_numbers_or_options_has_an_empty_document(
    pane: Literal["analysis", "post_analysis"],
) -> None:
    document = experiment().analysis_document(None, None, pane=pane)
    assert (document.pane, document.parameters, document.summary) == (pane, {}, {})


@pytest.mark.parametrize("missing", ["spec", "make_form", "run"])
def test_a_declaration_needs_every_part_and_cannot_change(missing: str) -> None:
    parts: dict[str, Any] = {
        "spec": SavingAdapter.spec,
        "make_form": SavingAdapter.make_form,
        "run": SavingAdapter.run,
    }
    declare: Any = Adapter
    with pytest.raises(TypeError, match=f"Adapter {missing} is required"):
        declare(guide=None, **{**parts, missing: None})
    with pytest.raises(FrozenInstanceError):
        setattr(SavingAdapter, missing, parts[missing])
