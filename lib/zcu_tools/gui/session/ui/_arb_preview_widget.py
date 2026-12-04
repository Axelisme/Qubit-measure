"""Display a finished Arb frame and draw its interactive readout in Qt."""

import numpy as np
from qtpy.QtCore import QLineF, QRectF, Qt
from qtpy.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QResizeEvent
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from zcu_tools.resources.waveform_assets import ArbWaveformPreview

from ._arb_preview_render import TRACE_COLORS, ArbPreviewFrame


class ArbPreviewWidget(QWidget):
    """Fit a raster at equal aspect and keep its cursor in waveform coordinates."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("arb_preview")
        self._image = QImage()
        self._frame: ArbPreviewFrame | None = None
        self._series: ArbWaveformPreview | None = None
        self._target = QRectF()
        self._plot = QRectF()
        self._time = 0.0
        self._dragging = False

        self._legend = QFrame(self)
        self._legend.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._legend.setStyleSheet(
            "QFrame#arb_preview_legend { background: white; border: 1px solid #ccc; }"
            "QLabel { color: black; }"
        )
        self._legend.setObjectName("arb_preview_legend")
        layout = QVBoxLayout(self._legend)
        layout.setContentsMargins(5, 3, 5, 3)
        layout.setSpacing(2)
        self._readouts: list[QLabel] = []
        for name, color in zip(("I", "Q", "Abs"), TRACE_COLORS, strict=True):
            row = QHBoxLayout()
            swatch = QFrame()
            swatch.setFixedSize(14, 2)
            swatch.setStyleSheet(f"background: {color}")
            row.addWidget(swatch)
            label = QLabel()
            label.setObjectName(f"arb_preview_{name.lower()}")
            row.addWidget(label, stretch=1)
            layout.addLayout(row)
            self._readouts.append(label)
        self._legend.hide()

    def set_frame(
        self, frame: ArbPreviewFrame, series: ArbWaveformPreview | None = None
    ) -> None:
        """Replace the displayed image and corresponding cursor samples together."""
        self._image = QImage(
            frame.rgba,
            frame.width,
            frame.height,
            frame.width * 4,
            QImage.Format.Format_RGBA8888,
        )
        self._frame = frame  # Own the bytes backing the QImage until replacement.
        self._series = series
        self._dragging = False
        self._legend.setVisible(series is not None)
        if series is not None:
            self._set_time(frame.xlim[0])
        self._fit()
        self.update()

    def _fit(self) -> None:
        frame = self._frame
        if frame is None:
            return
        scale = min(self.width() / frame.width, self.height() / frame.height)
        width, height = frame.width * scale, frame.height * scale
        x, y = (self.width() - width) / 2, (self.height() - height) / 2
        self._target = QRectF(x, y, width, height)
        left, top, plot_width, plot_height = frame.plot_rect
        self._plot = QRectF(
            x + left * scale, y + top * scale, plot_width * scale, plot_height * scale
        )
        self._place_legend()

    def _place_legend(self) -> None:
        self._legend.adjustSize()
        self._legend.move(
            int(self._plot.right()) - self._legend.width() - 4,
            int(self._plot.top()) + 4,
        )

    def _set_time(self, time: float) -> None:
        series = self._series
        if series is None:
            return
        self._time = time
        for label, name, channel in zip(
            self._readouts,
            ("I", "Q", "Abs"),
            (series.idata, series.qdata, series.abs_data),
            strict=True,
        ):
            label.setText(f"{name}:{np.interp(time, series.time, channel):.2f}")
        self._place_legend()
        self.update()

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        self._fit()
        super().resizeEvent(a0)

    def paintEvent(self, a0: QPaintEvent | None) -> None:
        super().paintEvent(a0)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self._target, self._image)
            frame = self._frame
            if frame is not None and self._series is not None:
                first, last = frame.xlim
                x = (
                    self._plot.left()
                    + (self._time - first) / (last - first) * self._plot.width()
                )
                painter.setPen(QColor("black"))
                painter.drawLine(QLineF(x, self._plot.top(), x, self._plot.bottom()))

    def _point_cursor(self, event: QMouseEvent) -> bool:
        frame = self._frame
        if (
            frame is None
            or self._series is None
            or self._plot.isEmpty()
            or not self._plot.contains(event.position())
        ):
            return False
        fraction = (event.position().x() - self._plot.left()) / self._plot.width()
        first, last = frame.xlim
        self._set_time(first + fraction * (last - first))
        return True

    def mousePressEvent(self, a0: QMouseEvent | None) -> None:
        if (
            a0 is not None
            and a0.button() == Qt.MouseButton.LeftButton
            and self._point_cursor(a0)
        ):
            self._dragging = True
        else:
            super().mousePressEvent(a0)

    def mouseMoveEvent(self, a0: QMouseEvent | None) -> None:
        if a0 is not None and self._dragging:
            self._point_cursor(a0)
        else:
            super().mouseMoveEvent(a0)

    def mouseReleaseEvent(self, a0: QMouseEvent | None) -> None:
        if (
            a0 is not None
            and self._dragging
            and a0.button() == Qt.MouseButton.LeftButton
        ):
            self._point_cursor(a0)
            self._dragging = False
        else:
            super().mouseReleaseEvent(a0)
