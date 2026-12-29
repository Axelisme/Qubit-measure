from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLineEdit,
    QPushButton,
    QWidget,
)
from zcu_tools.gui.app.analysis_project.export_fields import (
    EntryQubitFields,
    SavePathField,
    SavePathLabels,
)
from zcu_tools.gui.widgets.dialog_presenter import (
    DestructiveConfirmation,
    QtDialogPresenter,
)
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.entry.schema import ComponentSchema


@pytest.fixture
def form(qapp) -> Iterator[tuple[QWidget, QFormLayout]]:
    parent = QWidget()
    try:
        yield parent, QFormLayout(parent)
    finally:
        parent.deleteLater()


@pytest.fixture
def entry(tmp_path: Path) -> Iterator[ResultEntry]:
    with ExitStack() as scope:
        for kind in ("qubit/fluxonium", "resonator"):
            component_registry.register(kind, ComponentSchema)
            scope.callback(component_registry.unregister, kind)
        entry = ResultEntry.create(
            "entry", result_root=tmp_path / "result", database_root=tmp_path / "unused"
        )
        params = entry.parameters()
        params.add_component("Q2", kind="qubit/fluxonium")
        params.add_component("R1", kind="resonator")
        params.add_component("Q1", kind="qubit/fluxonium")
        yield entry


def test_entry_expands_home_and_uses_a_valid_alias(
    form: tuple[QWidget, QFormLayout],
    entry: ResultEntry,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent, layout = form
    entry.aliases().save(EntryAliases(aliases={"qubit": "Q1"}))
    monkeypatch.setenv("HOME", str(tmp_path))
    changes: list[None] = []
    fields = EntryQubitFields(layout, on_changed=lambda: changes.append(None))
    try:
        path = parent.findChild(QLineEdit, "analysis.export.entry_path")
        assert path is not None
        assert fields.export_target() is None
        path.setText(f"~/{entry.result_path.relative_to(tmp_path)}")
        assert fields.blocking_reason == ""
        target = fields.export_target()
        assert target is not None
        assert (
            target.entry.result_path == entry.result_path and target.component == "Q1"
        )
        assert changes == [None]
        path.clear()
        assert (
            fields.blocking_reason
            == "Enter an entry directory or clear the qubit selection."
        )
    finally:
        fields.dispose()


@pytest.mark.parametrize("alias", [None, "R1", "missing"])
def test_unusable_alias_requires_manual_fluxonium_choice(
    form: tuple[QWidget, QFormLayout], entry: ResultEntry, alias: str | None
) -> None:
    parent, layout = form
    if alias is not None:
        entry.aliases().save(EntryAliases(aliases={"qubit": alias}))
    fields = EntryQubitFields(layout, on_changed=lambda: None)
    try:
        path = parent.findChild(QLineEdit, "analysis.export.entry_path")
        qubit = parent.findChild(QComboBox, "analysis.export.qubit")
        assert path is not None and qubit is not None
        path.setText(str(entry.result_path))
        assert qubit.currentText() == ""
        assert [qubit.itemText(i) for i in range(qubit.count())] == ["", "Q2", "Q1"]
        with pytest.raises(ValueError, match="Select a qubit"):
            fields.export_target()
        qubit.setCurrentText("Q2")
        target = fields.export_target()
        assert target is not None and target.component == "Q2"
    finally:
        fields.dispose()


@pytest.fixture
def save_path(
    form: tuple[QWidget, QFormLayout],
) -> Iterator[tuple[SavePathField, QLineEdit, QPushButton]]:
    parent, layout = form
    field = SavePathField(
        layout,
        SavePathLabels(
            label="Predictor",
            path_name="path",
            browse_name="browse",
            chooser_title="Save predictor",
            replace_title="Replace predictor?",
        ),
        default_name=lambda: "suggestion.json",
        on_changed=lambda: None,
    )
    editor = parent.findChild(QLineEdit, "path")
    browse = parent.findChild(QPushButton, "browse")
    assert editor is not None and browse is not None
    try:
        yield field, editor, browse
    finally:
        field.dispose()


@pytest.fixture
def chooser_sink(monkeypatch: pytest.MonkeyPatch) -> list[QFileDialog]:
    dialogs: list[QFileDialog] = []
    # Let the actual chooser pick paths without opening a window.
    monkeypatch.setattr(QFileDialog, "open", lambda chooser: dialogs.append(chooser))
    return dialogs


def test_predictor_browse_expands_home_without_rewriting_typed_value(
    save_path: tuple[SavePathField, QLineEdit, QPushButton],
    chooser_sink: list[QFileDialog],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    field, editor, browse = save_path
    (tmp_path / "predictors").mkdir()
    monkeypatch.chdir(tmp_path / "predictors")
    monkeypatch.setenv("HOME", str(tmp_path))
    editor.setText("  ~/predictor.json  ")
    browse.click()
    (chooser,) = chooser_sink
    assert Path(chooser.directory().absolutePath()) == tmp_path
    assert chooser.selectedFiles() == [str(tmp_path / "predictor.json")]
    chooser.finished.emit(QDialog.DialogCode.Rejected.value)
    assert field.text == "~/predictor.json"


@pytest.mark.parametrize("confirm", [False, True])
def test_dangling_symlink_requires_replacement_confirmation(
    save_path: tuple[SavePathField, QLineEdit, QPushButton],
    chooser_sink: list[QFileDialog],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    confirm: bool,
) -> None:
    field, _, browse = save_path
    monkeypatch.chdir(tmp_path)
    link = tmp_path / "link.json"
    link.symlink_to(tmp_path / "missing.json")
    decisions: list[DestructiveConfirmation] = []

    def answer(
        presenter: QtDialogPresenter,
        parent: QWidget,
        spec: DestructiveConfirmation,
        *,
        on_decision: Callable[[bool], None],
    ) -> None:
        decisions.append(spec)
        on_decision(confirm)

    # SavePathField builds its own presenter, so the answer cannot be injected.
    monkeypatch.setattr(QtDialogPresenter, "destructive_confirm", answer)
    browse.click()
    (chooser,) = chooser_sink
    chooser.selectFile(link.name)
    chooser.finished.emit(QDialog.DialogCode.Accepted.value)
    assert len(decisions) == 1
    (decision,) = decisions
    assert decision.title == "Replace predictor?" and str(link) in decision.message
    assert field.text == (str(link) if confirm else "")
    assert link.is_symlink() and not link.exists()
