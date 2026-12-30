"""Which figure stays selected while an operation adds more."""

from __future__ import annotations

from threading import Event

from zcu_tools.plotting.plots import Plots

from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._offline_app import draw, experiment, offline_app


def test_a_figure_added_during_the_run_keeps_the_selected_one_and_its_page(
    qapp, tmp_path
) -> None:
    add, finish = Event(), Event()

    def figures(plots: Plots) -> None:
        draw(plots, *(f"tone {i}" for i in range(1, 7)))
        add.wait(20)
        draw(plots, "tone 7")
        finish.wait(20)

    with offline_app(qapp, tmp_path, experiment(run_figures=figures)) as (
        app,
        flow,
        tab_id,
    ):
        flow.click("Run")
        try:
            qt_until(
                lambda: any(w.text == "1 / 2" for w in flow.visible().widgets),
                label="six figures",
            )
            flow.click("Next page")
            flow.click(object_name="figures.tile.run.5")
            first = flow.legends().texts
            selected = app.window.take_figure_screenshot_for_subtab(tab_id, "run")
            add.set()
            qt_until(lambda: flow.legends().texts != first, label="seventh figure")
            assert flow.legends().texts == ("tone 5", "tone 6", "tone 7")
            assert flow.observe("2 / 2").visible
            assert (
                app.window.take_figure_screenshot_for_subtab(tab_id, "run") == selected
            )
        finally:
            add.set()
            finish.set()
