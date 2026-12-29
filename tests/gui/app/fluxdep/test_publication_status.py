from collections.abc import Callable, Iterator
from typing import Literal

import pytest
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.interactive import (
    FluxDepInteractiveOwner,
    FluxDepInteractivePorts,
)
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


class PublicationPort:
    """Gate publication without replacing the real application writer."""

    reject = False

    def wrap[**P](self, publish: Callable[P, list[str]]) -> Callable[P, list[str]]:
        def write(*args: P.args, **kwargs: P.kwargs) -> list[str]:
            if self.reject:
                raise ValueError("State rejected the result")
            return publish(*args, **kwargs)

        return write


@pytest.fixture
def publication_port() -> PublicationPort:
    return PublicationPort()


@pytest.fixture
def publishing_owner(
    page: Literal["align", "sample", "filter"],
    onetone_controller: Controller,
    cross_controller: Controller,
    publication_port: PublicationPort,
) -> Iterator[tuple[FluxDepInteractiveOwner, Controller]]:
    ctrl = cross_controller if page == "filter" else onetone_controller
    owner = FluxDepInteractiveOwner(
        ctrl.state,
        ctrl.bus,
        ManualOwnerScheduler(),
        ports=FluxDepInteractivePorts(
            background=None,
            publish_alignment=publication_port.wrap(ctrl.set_alignment),
            link_alignment=ctrl.link_alignment,
            publish_points=publication_port.wrap(ctrl.set_points),
            cross_selection_inputs=ctrl.cross_selection_inputs,
            publish_selection=publication_port.wrap(ctrl.set_selection),
        ),
    )
    try:
        yield owner, ctrl
    finally:
        owner.dispose()


def _edits(
    owner: FluxDepInteractiveOwner, page: Literal["align", "sample", "filter"]
) -> tuple[Callable[[], object], Callable[[], object]]:
    match page:
        case "align":
            line = owner.begin_line_pick("one")
            set_lines = line.plugin.actions.set_lines
            return (
                lambda: set_lines.execute(line.session, (0.3, 0.7)),
                lambda: set_lines.execute(line.session, (0.4, 0.7)),
            )
        case "sample":
            point = owner.begin_onetone_pick("one")
            threshold = point.plugin.set_threshold
            return (
                lambda: threshold.execute(point.session, 99.0),
                lambda: threshold.execute(point.session, 100.0),
            )
        case "filter":
            selection = owner.begin_cross_selection()
            return (
                lambda: selection.plugin.erase_all.execute(
                    selection.session, ("a", "b")
                ),
                lambda: selection.plugin.restore_all.execute(selection.session, ("a",)),
            )


@pytest.mark.parametrize("page", ["align", "sample", "filter"])
def test_write_failure_stays_unpublished_until_next_success(
    publishing_owner,
    publication_port: PublicationPort,
    page: Literal["align", "sample", "filter"],
):
    owner, ctrl = publishing_owner
    name = None if page == "filter" else "one"
    edit, retry = _edits(owner, page)
    assert owner.page_status(name, page=page).unpublished_reason is None
    previous = ctrl.state.pipeline_snapshot()
    publication_port.reject = True
    edit()
    status = owner.page_status(name, page=page)
    assert not status.computing
    assert status.unpublished_reason == "State rejected the result"
    assert ctrl.state.pipeline_snapshot() == previous
    publication_port.reject = False
    assert owner.page_status(name, page=page) == status
    retry()
    assert owner.page_status(name, page=page).unpublished_reason is None
    assert ctrl.state.pipeline_snapshot() != previous
    if page == "align":
        assert ctrl.state.get_spectrum("one").flux_half == 0.4
    elif page == "sample":
        assert ctrl.state.get_spectrum("one").point_count == 0
    else:
        assert ctrl.selected_pointcloud()[0].size == 3
