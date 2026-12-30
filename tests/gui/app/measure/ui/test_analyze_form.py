"""The options form: what it shows, what it reads back, and when it reports edits."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Annotated, Literal, Self

import pytest
from pydantic import Field, model_validator
from pydantic.dataclasses import dataclass as validated_dataclass
from qtpy.QtWidgets import QApplication
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.gui.app.measure.ui.analyze_form import AnalyzeFormWidget

from tests.gui._user_input import ComponentDriver

ERROR = "analysisParameterError"


@dataclass(frozen=True)
class _Fit:
    signal: Annotated[
        Literal["iq", "magnitude"],
        FieldMeta(label="Align on", choice_labels=("Complex IQ", "Magnitude")),
    ] = "iq"
    cutoff: Annotated[
        float | None,
        FieldMeta(label="Cutoff", unit="a.u.", description="Blank keeps every gain."),
    ] = None
    skip: Annotated[int, FieldMeta(label="Skip points")] = 2


@validated_dataclass(frozen=True)
class _Window:
    guess: Annotated[
        float | None, FieldMeta(label="Guess"), Field(allow_inf_nan=False)
    ] = None
    low: Annotated[
        float | None,
        FieldMeta(label="Start", description="Left edge."),
        Field(ge=0),
    ] = None
    high: Annotated[float | None, FieldMeta(label="End")] = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low is not None and self.high is not None and self.low >= self.high:
            raise ValueError("Start must be below End")
        return self


@dataclass
class _Shown:
    """A visible form, its user, and every edit it has reported."""

    form: AnalyzeFormWidget
    user: ComponentDriver
    edits: list[object]

    def texts(self, *kinds: str) -> list[str | None]:
        return [w.text for w in self.user.visible().widgets if w.kind in kinds]


@pytest.fixture
def show(qapp: QApplication) -> Iterator[Callable[[object], _Shown]]:
    form = AnalyzeFormWidget()
    edits: list[object] = []
    form.params_changed.connect(edits.append)

    def open_with(params: object) -> _Shown:
        form.sync(params)
        form.resize(480, 220)
        form.show()
        form.activateWindow()
        qapp.processEvents()
        return _Shown(form, ComponentDriver(form), edits)

    yield open_with
    form.close()
    form.deleteLater()


def test_fields_show_their_declaration_and_read_back_typed_options(show) -> None:
    shown = show(_Fit())
    assert shown.texts("QLabel") == ["Align on:", "Cutoff:", "a.u.", "Skip points:"]
    assert shown.texts("QComboBox", "QLineEdit") == ["Complex IQ", "", "2"]
    assert shown.user.hover("Cutoff:") == "Blank keeps every gain."

    shown.user.choose_option("Align on:", "Magnitude")
    assert shown.edits == [_Fit(signal="magnitude")]
    shown.user.enter_text("Cutoff:", "0.25")
    assert shown.form.read_params() == _Fit(signal="magnitude", cutoff=0.25)
    assert shown.edits[-1] == shown.form.read_params()


def test_an_analysis_without_options_says_so(show) -> None:
    @dataclass
    class NoOptions:
        pass

    shown = show(NoOptions())
    assert shown.texts("QLabel") == ["This analysis has no parameters."]
    shown.form.sync(_Fit())
    assert "This analysis has no parameters." not in shown.texts("QLabel")


@pytest.mark.parametrize(
    ("entries", "reasons"),
    [
        ({"Guess:": "inf"}, {"Guess:": "Guess: Input should be a finite number"}),
        (
            {"Guess:": "inf", "Start:": "-1"},
            {
                "Guess:": "Guess: Input should be a finite number",
                "Start:": "Start: Input should be greater than or equal to 0",
            },
        ),
        ({"Start:": "2", "End:": "1"}, {None: "Start must be below End"}),
    ],
    ids=["one-field", "two-fields", "across-fields"],
)
def test_rejected_options_name_each_reason_and_withhold_the_options(
    show, entries: dict[str, str], reasons: dict[str | None, str]
) -> None:
    """reasons maps the field whose tooltip repeats the line, or None, to the line."""
    shown = show(_Window())
    for label, value in entries.items():
        shown.user.enter_text(label, value)
    lines = shown.user.observe(object_name=ERROR).text.splitlines()
    assert lines == list(reasons.values())
    for label, description in (("Guess:", ""), ("Start:", "Left edge."), ("End:", "")):
        parts = [part for part in (reasons.get(label), description) if part]
        assert shown.user.observe(label).tooltip == "\n\n".join(parts)
    assert not shown.form.is_valid()
    with pytest.raises(ValueError, match=lines[0].rpartition(": ")[2]):
        shown.form.read_params()
    accepted = list(shown.edits)

    for label in entries:
        shown.user.enter_text(label, "")
    assert shown.form.read_params() == _Window()
    assert not shown.user.observe(object_name=ERROR).visible
    assert shown.edits[len(accepted) :] and shown.edits[-1] == _Window()


def test_a_blank_optional_is_none_and_a_bad_entry_is_never_reported(show) -> None:
    shown = show(_Fit(cutoff=2.0))
    shown.user.enter_text("Cutoff:", "-")
    assert shown.edits == []
    assert not shown.form.is_valid()
    assert shown.user.hover("Cutoff:") == (
        "Cutoff: Enter a valid float number.\n\nBlank keeps every gain."
    )
    shown.user.enter_text("Cutoff:", "1.5")
    shown.user.enter_text("Cutoff:", "")
    assert [edit.cutoff for edit in shown.edits] == [1.5, None]


def test_new_values_from_a_result_are_not_edits(show) -> None:
    shown = show(_Fit(cutoff=2.0))
    # The user's cursor stays put only if the same class keeps its widgets.
    shown.user.click(object_name="qt_spinbox_lineedit")
    focused = QApplication.focusWidget()
    assert focused is not None
    show(_Fit(signal="magnitude"))
    assert shown.form.read_params() == _Fit(signal="magnitude")
    assert shown.texts("QComboBox", "QLineEdit") == ["Magnitude", "", "2"]
    assert QApplication.focusWidget() is focused

    show(_Window(low=1.0))
    assert shown.form.read_params() == _Window(low=1.0)
    assert shown.texts("QLabel") == ["Guess:", "Start:", "End:"]
    shown.form.clear()
    with pytest.raises(RuntimeError, match="not been populated"):
        shown.form.read_params()
    assert shown.edits == []
