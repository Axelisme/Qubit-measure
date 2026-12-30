"""Reading an experiment's guide over RPC."""

from pathlib import Path

import pytest
from zcu_tools.gui.app.measure.adapter import Adapter, Guide
from zcu_tools.gui.app.measure.registry import RegisteredAdapter

from ._point_application import PointAdapter, PointApplication

MARKDOWN = "# 自由 guide\n\n![pulse](not-read.png)\n" + "長篇說明。\n" * 10_000


@pytest.fixture
def application_adapters() -> dict[str, RegisteredAdapter]:
    guided = Adapter(
        spec=PointAdapter.spec,
        make_form=PointAdapter.make_form,
        run=PointAdapter.run,
        guide=Guide(markdown=Path("guide.md")),
    )
    return {"guided": guided, "plain": PointAdapter}


def test_guide_is_the_file_as_written_with_an_absolute_resource_directory(
    application: PointApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "guide.md").write_text(MARKDOWN, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert application.result("adapter.list", {}) == {"adapters": ["guided", "plain"]}
    guided = application.result("adapter.guide", {"adapter_name": "guided"})
    assert guided["guide"] == {"markdown": MARKDOWN, "resource_dir": str(tmp_path)}
    plain = application.result("adapter.guide", {"adapter_name": "plain"})
    assert plain["guide"] == {
        "markdown": "(no guide written yet)",
        "resource_dir": None,
    }
    for method in ("adapter.guide", "tab.new"):
        error = application.refusal(method, {"adapter_name": "missing"})
        assert error["code"] == "invalid_params"
        assert "'missing'" in str(error["message"])
