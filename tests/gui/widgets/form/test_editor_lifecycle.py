"""A host may detach its FormEditor while handling a committed user edit."""

import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import TracebackType
from typing import Annotated, Literal

import pytest
from pydantic import Field, JsonValue
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
from zcu_tools.gui.form import (
    FormCommandError,
    FormEnv,
    FormModel,
    FormPath,
    FormState,
    FormWritePath,
    Option,
    OptionCommand,
    WriteRejected,
)
from zcu_tools.gui.widgets.form import FormEditor, FormHostCommands, FormHostFeedback

from tests.gui._user_input import ComponentDriver


class AmountForm(FormModel):
    amount: float = 1.0


class Primary(FormModel):
    kind: Literal["primary"] = "primary"


class Alternate(FormModel):
    kind: Literal["alternate"] = "alternate"


class HostForm(AmountForm):
    mode: Annotated[Primary | Alternate, Field(discriminator="kind")] = Field(
        default_factory=Primary
    )

    @classmethod
    def options(cls, _env: FormEnv, /) -> Mapping[FormPath, tuple[Option, ...]]:
        """Give the current branch an action that only the host may run."""
        activate = OptionCommand(
            "activate", "Activate", lambda *_args: pytest.fail("Command bypassed host")
        )
        return {
            ("mode",): (
                Option("primary", {"kind": "primary"}, Primary, (activate,)),
                Option("alternate", {"kind": "alternate"}, Alternate),
            )
        }


@pytest.fixture(
    params=["accept write", "reject write", "reject select", "reject command"]
)
def detaching_host(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[tuple[ComponentDriver, ComponentDriver, str]]:
    """Show a replacement before the old editor's owner callback returns."""
    operation = str(request.param)
    env = FormEnv()
    state = FormState(HostForm.default_input(env))
    replacement = QWidget()
    layout = QVBoxLayout(replacement)
    status = QLabel("Waiting for edit", replacement)
    status.setObjectName("lifecycle.status")
    layout.addWidget(status)
    layout.addWidget(FormEditor(FormState(AmountForm.default_input(env)), env))

    def replace_editor() -> None:
        editor.detach()
        status.setText("Detached without late callbacks")
        replacement.show()
        replacement.activateWindow()

    def write(_batch: Mapping[FormWritePath, JsonValue]) -> None:
        replace_editor()
        if operation == "reject write":
            raise WriteRejected("Old write refused")

    def select(_path: FormWritePath, _value: JsonValue) -> None:
        replace_editor()
        raise WriteRejected("Old selection refused")

    def command(_path: FormWritePath, _name: str) -> None:
        replace_editor()
        raise FormCommandError("Old command refused")

    # Report failures at Qt's exception boundary instead of letting PyQt abort.
    def exception(
        _kind: type[BaseException], error: BaseException, _trace: TracebackType | None
    ) -> None:
        status.setText(f"Callback error: {error}")

    monkeypatch.setattr(sys, "excepthook", exception)
    editor = FormEditor(
        state,
        env,
        commands=FormHostCommands(
            write=write,
            select=select,
            run_command=command,
        ),
        feedback=FormHostFeedback(
            validation_errors=lambda: state.preview(env).errors,
            report_rejection=lambda message: status.setText(f"Late notice: {message}"),
        ),
    )
    editor.resize(700, 300)
    replacement.resize(700, 300)
    editor.show()
    editor.activateWindow()
    qapp.processEvents()
    yield ComponentDriver(editor), ComponentDriver(replacement), operation
    editor.close()
    replacement.close()
    editor.deleteLater()
    replacement.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("pending", ["7", "invalid"])
def test_focus_loss_from_host_detach_discards_pending_text(
    qapp: QApplication, tmp_path: Path, pending: str
) -> None:
    env = FormEnv()
    state = FormState(AmountForm.default_input(env))
    host = QWidget()
    layout = QVBoxLayout(host)
    status = QLabel("No commits", host)
    status.setObjectName("lifetime.status")

    def write(batch: Mapping[FormWritePath, JsonValue]) -> None:
        state.write(batch, env)
        status.setText("Committed")

    editor = FormEditor(
        state,
        env,
        commands=FormHostCommands(
            write=write,
            select=lambda path, value: state.select(path, value, env),
            run_command=lambda path, name: state.run_command(path, name, env),
        ),
    )
    detach = QPushButton("Detach", host)
    # The host retires its form before disabling it causes FocusOut.
    detach.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    detach.clicked.connect(editor.detach)
    layout.addWidget(editor)
    layout.addWidget(detach)
    layout.addWidget(status)
    host.resize(700, 300)
    host.show()
    host.activateWindow()
    qapp.processEvents()
    driver = ComponentDriver(host)
    try:
        driver.enter_text(object_name="form.input.amount", value=pending, commit=False)
        driver.screenshot(tmp_path / "01-pending-text.png")
        driver.click("Detach")
        driver.screenshot(tmp_path / "02-after-focus-out.png")
        assert not driver.observe(object_name="form.input.amount").enabled
        assert driver.observe(object_name="lifetime.status").text == "No commits"
    finally:
        editor.detach()
        host.close()
        host.deleteLater()
        qapp.processEvents()


def test_host_detach_during_commit_leaves_the_replacement_usable(
    detaching_host: tuple[ComponentDriver, ComponentDriver, str], tmp_path: Path
) -> None:
    old, replacement, operation = detaching_host
    old.screenshot(tmp_path / "01-active-editor.png")
    if operation == "reject select":
        old.choose_option(object_name="form.input.mode", value="alternate")
    elif operation == "reject command":
        old.invoke_context_action(object_name="form.input.mode", action="Activate")
    else:
        old.enter_text(object_name="form.input.amount", value="7")
    old.screenshot(tmp_path / "02-detached-editor.png")
    replacement.screenshot(tmp_path / "03-replacement.png")
    assert not old.observe(object_name="form.input.amount").enabled
    assert replacement.observe(object_name="lifecycle.status").text == (
        "Detached without late callbacks"
    )
    replacement.enter_text(object_name="form.input.amount", value="9")
    replacement.screenshot(tmp_path / "04-replacement-edited.png")
    assert replacement.observe(object_name="form.input.amount").text == "9"
