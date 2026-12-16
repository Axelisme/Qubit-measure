"""Search form controls and publication of v3-compatible form edits."""

from __future__ import annotations

import os

from PyQt6.QtCore import pyqtSignal
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from zcu_tools.analysis.fluxdep.models import TransitionDict, transitions_with_freqs
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import (
    FitState,
    transitions_need_r_f,
    transitions_need_sample_f,
)
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.spinbox import FiniteFloatSpinBox
from zcu_tools.resources.fluxdep_session_file import FluxdepSearchSettings

from .frequency_field import FrequencyField
from .paths import database_dir, default_database_file
from .transitions_form import TransitionsForm

# (EJb, ECb, ELb) bound presets — the notebook's named fitting ranges (GHz),
# in the order the Bounds preset combo lists them.
_BOUND_PRESETS: dict[str, tuple[tuple[float, float], ...]] = {
    "general": ((2.0, 15.0), (0.2, 2.0), (0.1, 2.0)),
    "integer": ((3.0, 6.0), (0.8, 2.0), (0.08, 0.2)),
    "all": ((1.0, 20.0), (0.1, 4.0), (0.01, 3.0)),
}
# Preset combo entry shown while the bounds match no preset; choosing it keeps them.
_CUSTOM_PRESET = "custom"


def bound_spinbox(value: float, hi: float = 1000.0) -> QDoubleSpinBox:
    """Create a three-decimal control with initial value and range [-hi, hi]."""
    box = QDoubleSpinBox()
    box.setRange(-hi, hi)
    box.setDecimals(3)
    box.setSingleStep(0.1)
    box.setValue(value)
    return box


def _search_bound(value: float) -> FiniteFloatSpinBox:
    box = FiniteFloatSpinBox(single_step=0.1)
    box.setValue(value)
    return box


def bound_row(lo: QAbstractSpinBox, hi: QAbstractSpinBox) -> QWidget:
    """Place a lower and upper bound in one form row, separated by a dash."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(lo)
    row.addWidget(QLabel("–"))
    row.addWidget(hi)
    holder = QWidget()
    holder.setLayout(row)
    return holder


class SearchSettingsForm(QGroupBox):
    """Edit and remember J4 settings without submitting a search.

    Valid edits update the controller's persisted form. readiness_changed
    reports changes to the required frequency hints. The caller owns Search
    and its actions and calls dispose before replacing the form.
    """

    readiness_changed = pyqtSignal()

    def __init__(self, ctrl: Controller) -> None:
        """Bind to the controller on the Qt owner thread."""
        super().__init__("Search parameters")
        self._ctrl = ctrl
        self._scope = LifetimeScope(self)
        self._loading_form = False
        self._db_chooser: QFileDialog | None = None
        self._needs_frequency = False
        form = self._form = QFormLayout(self)
        self._db_edit = QLineEdit()
        self._db_edit.setObjectName("fluxdep.fit.search_db")
        self._scope.connect(self._db_edit.textChanged, self._publish_search_settings)
        browse = QPushButton("Browse…")
        self._scope.connect(browse.clicked, self._on_browse_db)
        db_row = QHBoxLayout()
        db_row.setContentsMargins(0, 0, 0, 0)
        db_row.addWidget(self._db_edit, stretch=1)
        db_row.addWidget(browse)
        db_holder = QWidget()
        db_holder.setLayout(db_row)
        form.addRow("Search DB", db_holder)

        self._preset = QComboBox()
        self._preset.setObjectName("fluxdep.fit.bounds_preset")
        self._preset.addItems([*_BOUND_PRESETS, _CUSTOM_PRESET])
        self._scope.connect(self._preset.activated, self._on_preset_selected)
        form.addRow("Bounds preset", self._preset)

        self._ej_lo, self._ej_hi = _search_bound(2.0), _search_bound(15.0)
        self._ec_lo, self._ec_hi = _search_bound(0.2), _search_bound(2.0)
        self._el_lo, self._el_hi = _search_bound(0.1), _search_bound(2.0)
        form.addRow("EJ (GHz)", bound_row(self._ej_lo, self._ej_hi))
        form.addRow("EC (GHz)", bound_row(self._ec_lo, self._ec_hi))
        form.addRow("EL (GHz)", bound_row(self._el_lo, self._el_hi))
        for box in self._bound_boxes():
            self._scope.connect(box.valueChanged, self._sync_preset)
            self._scope.connect(box.valueChanged, self._publish_search_settings)

        self._add_frequency_rows(form)

        self._transitions_form = TransitionsForm(name_prefix="fluxdep.fit.transitions")
        form.addRow(QLabel("Transitions"))
        form.addRow(self._transitions_form)
        self._scope.connect(self._transitions_form.changed, self._on_transition_edit)
        for field in (self._r_f, self._sample_f):
            field.on_change(self._scope.callback(self._on_transition_edit))

        self._input_items = form.count()

    def set_inputs_enabled(self, *, enabled: bool) -> None:
        """Enable or disable form inputs without disabling appended actions."""
        for index in range(self._input_items):
            item = self._form.itemAt(index)
            if item is not None and (widget := item.widget()) is not None:
                widget.setEnabled(enabled)

    def add_control(self, widget: QWidget) -> None:
        """Append an action or indicator in a full-width row."""
        self._form.addRow(widget)

    @property
    def database(self) -> str:
        """Current database path with surrounding whitespace removed."""
        return self._db_edit.text().strip()

    @property
    def frequencies_ready(self) -> bool:
        """Whether the entered transitions have all required frequencies."""
        return not self._needs_frequency

    def submit_inputs(self) -> None:
        """Replace active inputs, clearing the fit; do not start Search.

        Raises ValueError for unreadable form values, InvalidInputError for
        invalid transition choices, or OSError for unavailable database metadata.
        """
        self._ctrl.set_fit_params(
            search_db=self.database,
            bounds=self._form_bounds(),
            transitions=self._transitions_form.get_transitions(),
            r_f=self._r_f.value(strict=True),
            sample_f=self._sample_f.value(strict=True),
        )

    def dispose(self) -> None:
        """Disconnect form callbacks and close any outstanding file chooser."""
        self._scope.close()
        if self._db_chooser is not None:
            self._db_chooser.close()
            self._db_chooser = None

    def load_fit(self, fit: FitState) -> None:
        """Show the submitted or restored inputs without publishing form edits."""
        # Seed the database path: the prior fit's path, else a bundled default so
        # the user usually doesn't have to browse at all.
        self._loading_form = True
        try:
            self._db_edit.setText(
                fit.search_db
                or default_database_file(
                    self._ctrl.state.project, self._ctrl.get_project_root()
                )
            )
            for box, value in zip(
                self._bound_boxes(), (*fit.EJb, *fit.ECb, *fit.ELb), strict=True
            ):
                box.setValue(value)
            self._r_f.set_value(fit.r_f)
            self._sample_f.set_value(fit.sample_f)
            self._transitions_form.set_transitions(fit.transitions)
        finally:
            self._loading_form = False
        self._sync_preset()
        self._refresh_frequency_marks()

    def _add_frequency_rows(self, form: QFormLayout) -> None:
        """Add the r_f / sample_f fields, each with its hidden required mark.

        Both are optional (blank = unset). A field is marked while the entered
        transitions need it, and Search stays disabled until it is filled; a
        submitted search still leaves validation to the Controller.
        """
        self._r_f = FrequencyField(
            "fluxdep.fit.r_f", "Needed by the sideband transitions."
        )
        self._sample_f = FrequencyField(
            "fluxdep.fit.sample_f", "Needed by the mirror transitions."
        )
        form.addRow("r_f (GHz)", self._r_f)
        form.addRow("sample_f (GHz)", self._sample_f)

    def _bound_boxes(self) -> tuple[FiniteFloatSpinBox, ...]:
        """The Search EJ/EC/EL lower and upper bound boxes, in that order."""
        return (
            self._ej_lo,
            self._ej_hi,
            self._ec_lo,
            self._ec_hi,
            self._el_lo,
            self._el_hi,
        )

    def _form_bounds(self) -> ParamBounds:
        return ParamBounds(
            EJ=(self._ej_lo.value(), self._ej_hi.value()),
            EC=(self._ec_lo.value(), self._ec_hi.value()),
            EL=(self._el_lo.value(), self._el_hi.value()),
        )

    def _on_transition_edit(self) -> None:
        self._refresh_frequency_marks()
        self._publish_search_settings()

    def _publish_search_settings(self) -> None:
        if self._loading_form:
            return
        try:
            self._ctrl.set_search_settings(
                FluxdepSearchSettings(
                    database=self.database,
                    bounds=self._form_bounds(),
                    transitions=transitions_with_freqs(
                        self._transitions_form.get_transitions(),
                        self._r_f.value(strict=True),
                        self._sample_f.value(strict=True),
                    ),
                )
            )
        except ValueError:
            # Ignore incomplete keystrokes; the last valid settings remain saveable.
            return

    def _on_preset_selected(self, index: int) -> None:
        """Fill the bound boxes from the chosen preset; custom keeps them."""
        preset = _BOUND_PRESETS.get(self._preset.itemText(index))
        if preset is None:
            self._sync_preset()
            return
        values = [bound for pair in preset for bound in pair]
        self._loading_form = True
        try:
            for box, value in zip(self._bound_boxes(), values, strict=True):
                box.setValue(value)
        finally:
            self._loading_form = False
        self._publish_search_settings()

    def _sync_preset(self) -> None:
        """Name the preset the bound boxes hold exactly, else custom."""
        lo_hi = [box.value() for box in self._bound_boxes()]
        shown = (
            (lo_hi[0], lo_hi[1]),
            (lo_hi[2], lo_hi[3]),
            (lo_hi[4], lo_hi[5]),
        )
        name = next(
            (name for name, preset in _BOUND_PRESETS.items() if preset == shown),
            _CUSTOM_PRESET,
        )
        self._preset.setCurrentText(name)

    def _refresh_frequency_marks(self) -> None:
        """Mark r_f / sample_f while the entered transitions need a blank one.

        A shown mark also disables Search: that search could only be rejected,
        and its parameter replacement would clear the recorded result.
        """
        try:
            transitions = self._transitions_form.get_transitions()
        except ValueError:
            # Malformed pairs are reported when Search parses them; until then
            # no category counts as entered.
            transitions = TransitionDict()
        needs_r_f = self._r_f.mark_needed(needed=transitions_need_r_f(transitions))
        needs_sample_f = self._sample_f.mark_needed(
            needed=transitions_need_sample_f(transitions)
        )
        self._needs_frequency = needs_r_f or needs_sample_f
        self.readiness_changed.emit()

    def _on_browse_db(self) -> None:
        # Start in the current path's folder if set, else the project / bundled
        # simulation database directory.
        current = self.database
        start = os.path.dirname(current) if current else ""
        if not start or not os.path.isdir(start):
            start = database_dir(
                self._ctrl.state.project, self._ctrl.get_project_root()
            )
        chooser = QFileDialog(
            self, "Select search DB", start, "HDF5 (*.h5 *.hdf5);;All files (*)"
        )
        chooser.setOption(QFileDialog.Option.DontUseNativeDialog)
        chooser.setFileMode(QFileDialog.FileMode.ExistingFile)
        # Deliver the chosen path on fileSelected without a nested event loop.
        chooser.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._scope.connect(chooser.fileSelected, self._show_database_path)
        # Hold a reference so open()'s immediate return doesn't let it be GC'd.
        self._db_chooser = chooser
        self._scope.connect(chooser.finished, self._on_browse_finished)
        chooser.open()

    def _show_database_path(self, path: str) -> None:
        self._db_edit.setText(path)

    def _on_browse_finished(self) -> None:
        self._db_chooser = None
