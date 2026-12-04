"""Display a finished Arb frame and draw its interactive readout in Qt."""

import numpy as np
from qtpy.QtCore import QEvent, QLineF, QRectF, Qt, QTimer
from qtpy.QtGui import (
    QColor,
    QHideEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QShowEvent,
)
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.resources.waveform_assets import ArbWaveformPreview

from ._arb_preview_render import TRACE_COLORS, ArbPreviewFrame, render_preview

_RESIZE_SETTLE_MS = 60


class ArbPreviewWidget(QWidget):
    """Lay out the last preview in the viewport and keep its cursor in data space."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("arb_preview")
        self._image = QImage()
        self._frame: ArbPreviewFrame | None = None
        self._title: str | None = None
        self._normalized = True
        self._series: ArbWaveformPreview | None = None
        self._rendered_view: tuple[int, int, float] | None = None
        self._resize_scope: LifetimeScope | None = None
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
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

    def set_preview(
        self,
        title: str,
        series: ArbWaveformPreview | None = None,
        *,
        normalized: bool = True,
    ) -> None:
        """Publish validated samples (or a placeholder) and reset the cursor."""
        self._resize_timer.stop()
        self._title, self._series, self._normalized = title, series, normalized
        self._dragging = False
        view = self._viewport()
        if view is None:
            # A draft can arrive before Qt has allocated the visible viewport.
            view = (700, 300, self.devicePixelRatioF())
        self._render(view, reset_cursor=True)

    def _viewport(self) -> tuple[int, int, float] | None:
        width, height = self.width(), self.height()
        if self.isVisible() and width > 0 and height > 0:
            return width, height, self.devicePixelRatioF()
        return None

    def _render(
        self, view: tuple[int, int, float], *, reset_cursor: bool = False
    ) -> None:
        if self._title is None:
            return
        width, height, dpr = view
        frame = render_preview(
            self._title,
            self._series,
            normalized=self._normalized,
            viewport=(width, height),
            device_pixel_ratio=dpr,
        )
        self._image = QImage(
            frame.rgba,
            frame.width,
            frame.height,
            frame.width * 4,
            QImage.Format.Format_RGBA8888,
        )
        self._frame = frame  # Own the bytes backing the QImage until replacement.
        self._rendered_view = view
        if reset_cursor:
            self._legend.setVisible(self._series is not None)
            if self._series is not None:
                self._set_time(frame.xlim[0])
        self._fit()
        self.update()

    def _queue_resize(self) -> None:
        if self._resize_scope is None or self._title is None:
            return
        view = self._viewport()
        if view is not None and view != self._rendered_view:
            self._resize_timer.start(_RESIZE_SETTLE_MS)
        else:
            self._resize_timer.stop()

    def _redraw_for_viewport(self) -> None:
        view = self._viewport()
        if view is not None and view != self._rendered_view:
            self._render(view)

    def _fit(self) -> None:
        # Keep the old frame complete while a different viewport layout is pending.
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

    def showEvent(self, a0: QShowEvent | None) -> None:
        super().showEvent(a0)
        if self._resize_scope is None:
            scope = LifetimeScope(self)
            scope.connect(self._resize_timer.timeout, self._redraw_for_viewport)
            scope.add_cleanup(self._resize_timer.stop)
            self._resize_scope = scope
        self._queue_resize()

    def hideEvent(self, a0: QHideEvent | None) -> None:
        if self._resize_scope is not None:
            self._resize_scope.close()
            self._resize_scope = None
        super().hideEvent(a0)

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        self._fit()
        self._queue_resize()
        super().resizeEvent(a0)

    def event(self, a0: QEvent | None) -> bool:
        if a0 is not None and a0.type() == QEvent.Type.DevicePixelRatioChange:
            self._queue_resize()
        return super().event(a0)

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
