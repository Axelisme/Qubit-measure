from collections.abc import Generator
from contextlib import contextmanager

import numpy as np
from matplotlib.image import AxesImage
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.processing import cast2real_and_norm
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.ui.interactive.base import InteractiveMplWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import ResultPreviewWidget


@contextmanager
def _background(view: InteractiveMplWidget) -> Generator[AxesImage]:
    try:
        yield view.figure.axes[0].get_images()[0]
    finally:
        if isinstance(view, (LinePickerWidget, OneToneWidget)):
            view.teardown()
        view.close()
        view.deleteLater()
        QApplication.processEvents()


def test_onetone_align_sample_and_preview_share_dip_background(
    qapp, onetone_controller: Controller
):
    owner = onetone_controller.interactive
    entry = onetone_controller.state.get_spectrum("one")
    with (
        _background(
            LinePickerWidget(owner.begin_line_pick("one"), onetone=True)
        ) as align,
        _background(OneToneWidget(owner.begin_onetone_pick("one"))) as sample,
        _background(ResultPreviewWidget(entry)) as preview,
    ):
        dip = np.asarray(sample.get_array())
        assert int(np.unravel_index(dip.argmax(), dip.shape)[0]) == 10
        assert dip.max() > 0.8
        assert np.median(dip) < 0.1
        np.testing.assert_allclose(np.asarray(align.get_array()), dip)
        # Preview uses the scan order, while NonUniformImage uses ascending bins.
        np.testing.assert_allclose(np.asarray(preview.get_array())[:, ::-1], dip)
        assert align.get_clim() == sample.get_clim() == preview.get_clim()
        assert (
            align.get_cmap().name
            == sample.get_cmap().name
            == preview.get_cmap().name
            == "gray_r"
        )


def test_twotone_align_matches_preview_phase_projection_in_native_order(
    qapp, twotone_line_controller: Controller
):
    owner = twotone_line_controller.interactive
    entry = twotone_line_controller.state.get_spectrum("two")
    with (
        _background(
            LinePickerWidget(owner.begin_line_pick("two"), onetone=False)
        ) as align,
        _background(ResultPreviewWidget(entry)) as preview,
    ):
        projection = np.asarray(preview.get_array())
        magnitude = cast2real_and_norm(entry.raw["signals"], use_phase=False).T
        assert not np.allclose(projection, magnitude)
        np.testing.assert_allclose(np.asarray(align.get_array()), projection[:, ::-1])
        assert align.get_cmap().name == preview.get_cmap().name == "gray_r"
