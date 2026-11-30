"""Right-side Guide page that shows an adapter's declared schematic image."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from qtpy.QtCore import Qt
from qtpy.QtGui import QPixmap, QResizeEvent
from qtpy.QtWidgets import QLabel, QSizePolicy, QWidget

from zcu_tools.gui.widgets.selectable_text import make_label_selectable

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


class SchematicView(QLabel):
    """Centered schematic image on the right side of an experiment's Guide page.

    path is the adapter's declared schematic, or None. None shows the text
    "(no schematic)". A declared file is read once, at construction, with Qt's
    image readers. If Qt cannot read it (missing file, unsupported or damaged
    data), the view logs a warning and shows "Schematic not loaded:" followed
    by the path as selectable text; construction does not raise. A readable
    image keeps its own size when it fits the view; otherwise it shrinks to fit
    with its aspect ratio preserved. It is never enlarged. The object name is
    ``guideSchematic``.
    """

    def __init__(self, path: Path | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("guideSchematic")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # A large image must not hold the splitter at the image's own size.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._image = QPixmap()
        if path is None:
            self.setText("(no schematic)")
            return
        image = QPixmap(str(path))
        if image.isNull():
            logger.warning("Schematic image not loaded: %s", path)
            self.setWordWrap(True)
            self.setText(f"Schematic not loaded:\n{path}")
            make_label_selectable(self)
            return
        self._image = image
        self._fit_image()

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        super().resizeEvent(a0)
        if not self._image.isNull():
            self._fit_image()

    def _fit_image(self) -> None:
        image = self._image
        if image.width() <= self.width() and image.height() <= self.height():
            self.setPixmap(image)
            return
        ratio = self.devicePixelRatioF()
        scaled = image.scaled(
            self.size() * ratio,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        scaled.setDevicePixelRatio(ratio)
        self.setPixmap(scaled)
