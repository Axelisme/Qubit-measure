"""Shared Source controls and preview for the two spectrum Load dialogs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.experiment.metadata import RunMetadata
from zcu_tools.experiment.native_persistence import read_run_metadata
from zcu_tools.gui.lifetime import LifetimeScope

from .file_dialog import nearest_existing


@dataclass(frozen=True)
class LoadLocation:
    """Where the Load dialog stood when it last closed (OK or Cancel).

    folder is the folder-mode root, or None in single-file mode. filepath is
    the file at that position, or None if none was shown. The choosers start
    from folder, otherwise filepath's parent, otherwise the working directory.
    """

    folder: str | None
    filepath: str | None


def _spectrum_files(folder: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(folder.iterdir(), key=lambda child: child.name):
        if path.is_dir() and not path.is_symlink():
            files.extend(_spectrum_files(path))
        elif path.suffix.lower() in (".h5", ".hdf5") and path.is_file():
            files.append(path)
    return files


class LoadDataDialog(QDialog):
    """Pick an HDF5 file directly or browse a folder and preview its spectra.

    The subclass supplies the source reader, Spectrum controls and request.
    Experiment names are case-sensitive native metadata values used only for
    the optional folder filter; a direct file pick bypasses that filter.
    """

    def __init__(
        self,
        experiments: frozenset[str],
        parent: QWidget | None = None,
        *,
        location: LoadLocation | None = None,
    ) -> None:
        super().__init__(parent)
        self._scope = LifetimeScope(self)
        self.setWindowTitle("Load spectrum")
        self.resize(860, 640)
        self._preview_notice = ""
        self._experiments = experiments
        self._filepath = ""
        self._transpose = False
        self._current_path = (
            Path(location.filepath) if location and location.filepath else None
        )
        self._folder: Path | None = None
        self._files: list[Path] = []
        self._index: int | None = None
        self._metadata: dict[Path, RunMetadata | None] = {}
        self._raw: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._build_ui()
        if location is not None and location.folder is not None:
            self._restore_folder(Path(location.folder))

    def load_location(self) -> LoadLocation:
        """Return the location to pass to the next dialog after OK or Cancel."""
        return LoadLocation(
            str(self._folder) if self._folder is not None else None,
            str(self._current_path) if self._current_path is not None else None,
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.addWidget(self._build_source())
        self._info = QLabel("Choose a file or a folder.")
        self._info.setObjectName("load.info")
        self._info.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self._info)
        self._hint = QLabel()
        self._hint.setObjectName("load.hint")
        self._hint.setTextFormat(Qt.TextFormat.PlainText)
        self._hint.setWordWrap(True)
        self._hint.hide()
        root.addWidget(self._hint)

        self._figure = Figure(figsize=(5, 3))
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._ax = self._figure.add_subplot(1, 1, 1)
        root.addWidget(self._canvas, stretch=1)
        self._render_preview()

        spectrum = QGroupBox("Spectrum")
        self._axis_button = QPushButton("Axis: X=Flux, Y=Frequency")
        self._axis_button.setObjectName("load.axes")
        self._axis_button.setCheckable(True)
        self._axis_button.setEnabled(False)
        self._scope.connect(self._axis_button.toggled, self._on_axes_changed)
        self._build_options(QVBoxLayout(spectrum))
        root.addWidget(spectrum)

        # Do not make OK the default action while the user is entering a path.
        self._ok_button = QPushButton("OK")
        self._ok_button.setEnabled(False)
        self._ok_button.setAutoDefault(False)
        self._scope.connect(self._ok_button.clicked, lambda: self.accept())
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        self._scope.connect(cancel.clicked, lambda: self.reject())
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(self._ok_button)
        root.addLayout(buttons)

    def _build_source(self) -> QGroupBox:
        group = QGroupBox("Source")
        rows = QVBoxLayout(group)
        file_row = QHBoxLayout()
        self._file_edit = QLineEdit()
        self._file_edit.setObjectName("load.file")
        self._file_edit.setPlaceholderText("Choose an HDF5 file or folder…")
        self._scope.connect(self._file_edit.editingFinished, self._commit_filepath)
        open_file = QPushButton("File…")
        open_file.setAutoDefault(False)
        self._scope.connect(open_file.clicked, self._on_open_file)
        open_folder = QPushButton("Folder…")
        open_folder.setAutoDefault(False)
        self._scope.connect(open_folder.clicked, self._on_open_folder)
        file_row.addWidget(QLabel("File:"))
        file_row.addWidget(self._file_edit, stretch=1)
        file_row.addWidget(open_file)
        file_row.addWidget(open_folder)
        rows.addLayout(file_row)

        nav_row = QHBoxLayout()
        self._folder_label = QLabel()
        self._folder_label.setTextFormat(Qt.TextFormat.PlainText)
        self._previous = QPushButton("◀")
        self._previous.setAccessibleName("Previous file")
        self._previous.setAutoDefault(False)
        self._next = QPushButton("▶")
        self._next.setAccessibleName("Next file")
        self._next.setAutoDefault(False)
        self._scope.connect(self._previous.clicked, lambda: self._step(-1))
        self._scope.connect(self._next.clicked, lambda: self._step(1))
        self._position = QLabel()
        self._position.setObjectName("load.position")
        self._skip = QCheckBox("Skip other experiments")
        self._skip.setChecked(True)
        self._scope.connect(self._skip.toggled, lambda: self._show_hint(""))
        nav_row.addWidget(self._folder_label, stretch=1)
        for widget in (self._previous, self._position, self._next, self._skip):
            nav_row.addWidget(widget)
        rows.addLayout(nav_row)
        self._update_navigation()
        return group

    def _build_options(self, rows: QVBoxLayout) -> None:
        """Populate Spectrum, including ``self._axis_button`` for Labber."""
        raise NotImplementedError

    def _draw_preview_overlay(self, ax: Axes) -> None:
        """Draw app marks over the rendered 2D preview in display coordinates."""

    def _chooser_directory(self) -> str:
        directory = self._folder
        if directory is None:
            directory = (
                self._current_path.parent
                if self._current_path is not None
                else Path.cwd()
            )
        return nearest_existing(str(directory))

    def _on_open_file(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Load spectrum",
            self._chooser_directory(),
            filter="HDF5 (*.hdf5 *.h5);;All files (*)",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if filepath:
            self._set_single_file(filepath)

    def _on_open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Load spectra from folder",
            self._chooser_directory(),
            QFileDialog.Option.DontUseNativeDialog,
        )
        if folder:
            self._enter_folder(Path(folder))

    def _commit_filepath(self) -> None:
        filepath = self._file_edit.text().strip()
        if filepath == self._filepath:
            return
        if filepath and Path(filepath).is_dir():
            self._enter_folder(Path(filepath))
        else:
            self._set_single_file(filepath)

    def _set_single_file(self, filepath: str) -> None:
        self._folder = None
        self._files = []
        self._index = None
        self._metadata.clear()
        self._show_file(Path(filepath).absolute() if filepath else None)

    def _list_folder(self, folder: Path) -> bool:
        self._folder = folder.absolute()
        self._index = None
        self._metadata.clear()
        try:
            self._files = _spectrum_files(self._folder)
        except OSError as error:
            self._files = []
            self._show_file(None)
            self._show_hint(f"Could not list folder: {error}")
            return False
        return True

    def _enter_folder(self, folder: Path) -> None:
        if self._list_folder(folder):
            self._show_file(None)
            self._step(1)

    def _restore_folder(self, folder: Path) -> None:
        if not self._list_folder(folder):
            return
        if self._current_path is not None and self._current_path in self._files:
            self._index = self._files.index(self._current_path)
            name = self._current_path.relative_to(folder.absolute())
            self._info.setText(f"Stopped at {name} last time — ▶ to continue")
        else:
            self._current_path = None
            self._info.setText(
                "Press ▶ to continue."
                if self._files
                else "No HDF5 files in this folder."
            )
        self._update_navigation()

    def _step(self, direction: int) -> None:
        start = self._index
        if start is None:
            start = -1 if direction > 0 else len(self._files)
        for index in range(
            start + direction, len(self._files) if direction > 0 else -1, direction
        ):
            path = self._files[index]
            if self._skip.isChecked():
                metadata = self._metadata_for(path)
                if metadata is None or metadata.experiment not in self._experiments:
                    continue
            self._index = index
            self._show_file(path)
            return
        self._show_hint("No more matching files in this direction.")

    def _metadata_for(self, path: Path) -> RunMetadata | None:
        if path not in self._metadata:
            try:
                self._metadata[path] = read_run_metadata(path)
            except (OSError, ValueError, KeyError, TypeError):
                # Labber, old containers and unreadable metadata are not Skip matches.
                self._metadata[path] = None
        return self._metadata[path]

    def _show_file(self, path: Path | None) -> None:
        self._current_path = path
        self._filepath = str(path) if path is not None else ""
        self._file_edit.setText(self._filepath)
        self._show_hint("")
        self._update_navigation()
        self._raw = None
        self._preview_notice = ""
        self._ok_button.setEnabled(False)
        self._axis_button.setEnabled(False)
        metadata = self._metadata_for(path) if path is not None else None
        self._info.setText(
            f"{metadata.experiment} · point {metadata.snapshot.point or '—'}"
            f" · started {metadata.started_at or '—'}"
            if metadata is not None
            else "— · point — · started —"
            if path is not None
            else "Choose a file or a folder."
        )
        self._read_source(self._filepath)
        self._apply_source_defaults(
            metadata.experiment if metadata is not None else None
        )
        self._render_preview()

    def _update_navigation(self) -> None:
        folder = self._folder
        self._previous.setEnabled(bool(self._files))
        self._next.setEnabled(bool(self._files))
        self._skip.setEnabled(folder is not None)
        self._folder_label.setToolTip(str(folder) if folder is not None else "")
        if folder is None:
            self._folder_label.setText(
                "Single file" if self._filepath else "Choose a file or a folder"
            )
            self._position.clear()
        else:
            self._folder_label.setText(
                f"Folder: {folder.name or folder} ({len(self._files)} files)"
            )
            current = "—" if self._index is None else str(self._index + 1)
            self._position.setText(f"{current} / {len(self._files)}")

    def _show_hint(self, message: str) -> None:
        self._hint.setText(message)
        self._hint.setVisible(bool(message))

    def done(self, a0: int) -> None:
        """Retire dialog callbacks before emitting the closing signals."""
        self._scope.close()
        super().done(a0)

    def _on_axes_changed(self) -> None:
        self._transpose = self._axis_button.isChecked()
        self._axis_button.setText(
            "Axis: X=Frequency, Y=Flux"
            if self._transpose
            else "Axis: X=Flux, Y=Frequency"
        )
        self._render_preview()

    def _read_source(self, filepath: str) -> None:
        """Replace the preview and eligibility, or clear both for an empty path."""
        raise NotImplementedError

    def _apply_source_defaults(self, experiment: str | None) -> None:
        """Update app controls using the exact metadata name, or None if unavailable."""

    def _render_preview(self) -> None:
        self._ax.clear()
        if self._raw is None:
            message = self._preview_notice or "No preview\n(choose a 2D spectrum file)"
            self._ax.text(
                0.5,
                0.5,
                message,
                ha="center",
                va="center",
                transform=self._ax.transAxes,
            )
            self._ax.set_axis_off()
            self._canvas.draw_idle()
            return

        signals, x, y = self._raw
        self._ax.set_axis_on()
        amp = np.abs(signals)
        if self._transpose:
            amp, x_axis, y_axis = amp.T, y, x
        else:
            x_axis, y_axis = x, y
        self._ax.imshow(
            amp.T,
            aspect="auto",
            origin="lower",
            extent=(x_axis[0], x_axis[-1], y_axis[0], y_axis[-1]),
        )
        self._ax.set_xlabel("Frequency" if self._transpose else "Device value (flux)")
        self._ax.set_ylabel("Device value (flux)" if self._transpose else "Frequency")
        self._draw_preview_overlay(self._ax)
        self._figure.tight_layout()
        self._canvas.draw_idle()
