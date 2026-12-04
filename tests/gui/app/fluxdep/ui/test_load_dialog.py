"""Headless tests for LoadSpectrumDialog (preview + transpose + inherit)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QDialogButtonBox, QFileDialog, QPushButton
from zcu_tools.gui.app.fluxdep.ui.load_dialog import LoadSpectrumDialog
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver


@pytest.fixture
def dialog(qapp):
    d = LoadSpectrumDialog({"existing.hdf5": (0.5, 1.5)})
    yield d
    # Retire focus/signals while the Python dialog is still owned by this fixture.
    d.close()
    d.deleteLater()


@pytest.fixture
def preview_dialog(qapp, spectrum_hdf5, monkeypatch):
    """Open Browse at the visible fixture directory used to resolve driver input."""
    with (
        TemporaryDirectory(prefix="spectrum-chooser-", dir=Path.cwd()) as directory,
        monkeypatch.context() as context,
    ):
        context.chdir(directory)
        filename = Path("spectrum with spaces.hdf5")
        copyfile(spectrum_hdf5[0], filename)
        d = LoadSpectrumDialog({"existing.hdf5": (0.5, 1.5)}, start_dir=directory)
        try:
            yield d, filename
        finally:
            d.close()
            d.deleteLater()
            qapp.processEvents()


@pytest.mark.parametrize("final_transposed", [False, True])
def test_preview_axis_labels_follow_transpose_and_restore(
    preview_dialog, qapp, tmp_path: Path, final_transposed: bool
):
    dialog, filename = preview_dialog
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    driver.resize_window(1100, 700)
    driver.screenshot(tmp_path / "initial.png")
    driver.choose_file(
        "Browse…",
        filename,
        chooser_title="Load spectrum",
        evidence=tmp_path / "chooser.png",
    )
    driver.screenshot(tmp_path / "original.png")
    original = driver.plots().axes[0]
    assert (original.xlabel, original.ylabel) == ("Device value (flux)", "Frequency")
    assert original.xlim == pytest.approx((-5.0, 5.0))
    assert original.ylim == pytest.approx((5e9, 6e9))

    assert driver.observe("Axis: X=Flux, Y=Frequency").checked is False
    driver.click("Axis: X=Flux, Y=Frequency")
    assert driver.observe("Axis: X=Frequency, Y=Flux").checked is True
    driver.screenshot(tmp_path / "transposed.png")
    transposed = driver.plots().axes[0]
    assert (transposed.xlabel, transposed.ylabel) == (
        "Frequency",
        "Device value (flux)",
    )
    assert transposed.xlim == pytest.approx(original.ylim)
    assert transposed.ylim == pytest.approx(original.xlim)

    driver.click("Axis: X=Frequency, Y=Flux")
    assert driver.observe("Axis: X=Flux, Y=Frequency").checked is False
    driver.screenshot(tmp_path / "restored.png")
    restored = driver.plots().axes[0]
    # Restore the displayed content, not tight_layout's floating-point pixel bounds.
    assert (restored.xlabel, restored.ylabel) == (original.xlabel, original.ylabel)
    assert restored.visible_curves == original.visible_curves
    assert restored.annotations == original.annotations
    assert restored.xlim == pytest.approx(original.xlim)
    assert restored.ylim == pytest.approx(original.ylim)

    if final_transposed:
        driver.click("Axis: X=Flux, Y=Frequency")
        driver.screenshot(tmp_path / "final-transposed.png")
    driver.click("OK")
    # The accepted dialog has no visible pixels to capture.
    assert not driver.visible().widgets
    request = dialog.result_request()
    assert request is not None
    assert request.transpose_axes is final_transposed


@pytest.fixture
def inheritance_window(qapp, cross_controller):
    # Include aligned-only, seeded-only and fresh identity-default sources.
    for name, aligned, seeded in (
        ("a", True, False),
        ("b", False, True),
        ("empty", False, False),
    ):
        cross_controller.state.put_spectrum(
            replace(
                cross_controller.state.get_spectrum(name),
                aligned=aligned,
                alignment_seeded=seeded,
            )
        )
    window = MainWindow(cross_controller)
    window.show()
    yield window
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_add_spectrum_offers_only_aligned_or_seeded_inheritance(
    inheritance_window, tmp_path
):
    driver = ComponentDriver(inheritance_window)
    driver.click("Add spectrum…")
    try:
        driver.screenshot(tmp_path / "inheritance-none.png")
        driver.choose_option("(none)", "a")
        assert driver.observe("a").text == "a"
        driver.screenshot(tmp_path / "inheritance-aligned.png")
        driver.choose_option("a", "b")
        assert driver.observe("b").text == "b"
        driver.screenshot(tmp_path / "inheritance-seeded.png")
        driver.click("b")
        driver.screenshot(tmp_path / "inheritance-options.png")
        driver.press_key(Qt.Key.Key_Escape)
        with pytest.raises(LookupError):
            driver.choose_option("b", "empty")
        assert driver.observe("b").text == "b"
    finally:
        driver.click("Cancel")


def test_builds_with_no_file(dialog):
    # no file chosen → OK disabled, no request
    assert dialog.result_request() is None
    boxes = dialog.findChildren(QDialogButtonBox)
    ok = next(
        b.button(QDialogButtonBox.StandardButton.Ok)
        for b in boxes
        if b.button(QDialogButtonBox.StandardButton.Ok) is not None
    )
    assert ok is not None and not ok.isEnabled()


def test_inherit_dropdown_lists_loaded_names(dialog):
    inherit = next(
        c for c in dialog.findChildren(QComboBox) if c.findText("existing.hdf5") >= 0
    )
    items = [inherit.itemText(i) for i in range(inherit.count())]
    assert items == ["(none)", "existing.hdf5"]
    # default selection is (none) → None
    assert inherit.currentData() is None


def test_result_request_reflects_choices(dialog, qapp, spectrum_hdf5, monkeypatch):
    filepath = spectrum_hdf5[0]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (filepath, ""))
    buttons = dialog.findChildren(QPushButton)
    next(b for b in buttons if b.text() == "Browse…").click()
    for combo in dialog.findChildren(QComboBox):
        combo.setCurrentText(
            "TwoTone" if combo.findText("TwoTone") >= 0 else "existing.hdf5"
        )
    dialog.show()
    qapp.processEvents()
    ComponentDriver(dialog).click("Axis: X=Flux, Y=Frequency")

    req = dialog.result_request()
    assert req is not None
    assert req.filepath == filepath
    assert req.spec_type == "TwoTone"
    assert req.transpose_axes is True
    assert req.inherit_from == "existing.hdf5"
