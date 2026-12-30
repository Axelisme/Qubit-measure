"""Replay a standalone-envelope editor using visible keyboard and mouse input."""

from collections.abc import Generator
from contextlib import contextmanager

from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtWidgets import QApplication, QVBoxLayout, QWidget
from zcu_tools.gui.form import FormState
from zcu_tools.gui.widgets.form import FormEditor

from tests.gui._user_input import ComponentDriver

from ._waveform_models import envelope_env, envelope_form


@contextmanager
def envelope_editor(app: QApplication) -> Generator[ComponentDriver]:
    """Own a source-backed synthetic editor and detach it before Qt deletion."""
    form, env = envelope_form(), envelope_env()
    window = QWidget()
    window.setWindowTitle("Independent envelope inputs")
    layout = QVBoxLayout(window)
    editor = FormEditor(FormState(form.default_input(env)), env, window)
    layout.addWidget(editor)
    window.resize(1000, 750)
    window.show()
    app.processEvents()
    try:
        yield ComponentDriver(window)
    finally:
        editor.detach()
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def run_scenario(app: QApplication) -> None:
    """Select a library envelope, edit another shape and retain independent values."""
    with envelope_editor(app) as driver:
        assert driver.observe(object_name="form.input.first").text == "Inline: gauss"
        assert driver.observe(object_name="form.input.second").text == "Inline: gauss"
        driver.choose_option(object_name="form.input.first", value="Q.shaped")
        assert driver.observe(object_name="form.input.first").text == "Q.shaped"
        driver.choose_option(object_name="form.input.second", value="Inline: cosine")
        driver.click(object_name="form.fold.second")
        driver.enter_text(object_name="form.input.second.length", value="0.24")
        assert (
            float(driver.observe(object_name="form.input.second.length").text) == 0.24
        )
        assert driver.observe(object_name="form.input.first").text == "Q.shaped"
        driver.choose_option(object_name="form.input.first", value="Inline: drag")
        driver.click(object_name="form.fold.first")
        assert float(driver.observe(object_name="form.input.first.length").text) == 0.48
        assert float(driver.observe(object_name="form.input.first.sigma").text) == 0.08
        assert (
            float(driver.observe(object_name="form.input.second.length").text) == 0.24
        )
