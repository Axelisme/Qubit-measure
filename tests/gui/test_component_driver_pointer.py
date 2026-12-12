"""ComponentDriver pointer delivery and canvas coordinate mapping."""

from collections.abc import Generator

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QMainWindow, QVBoxLayout, QWidget

from tests.gui import _user_input


@pytest.fixture
def surface(qapp) -> Generator[QMainWindow]:
    window = QMainWindow()
    window.resize(640, 480)
    window.show()
    qapp.processEvents()
    yield window
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_hold_at_delivers_right_release_even_when_observation_fails(
    surface, qapp
) -> None:
    events: list[tuple[QEvent.Type, Qt.MouseButton]] = []

    class Target(QWidget):
        def mousePressEvent(self, a0: QMouseEvent | None) -> None:
            assert a0 is not None
            events.append((a0.type(), a0.button()))

        def mouseReleaseEvent(self, a0: QMouseEvent | None) -> None:
            assert a0 is not None
            events.append((a0.type(), a0.button()))

    target = Target()
    surface.setCentralWidget(target)
    qapp.processEvents()
    point = target.mapToGlobal(target.rect().center())
    right = Qt.MouseButton.RightButton
    driver = _user_input.ComponentDriver(surface)

    def bad_observation() -> None:
        assert events == [(QEvent.Type.MouseButtonPress, right)]
        raise ValueError("failed observation")

    with (
        pytest.raises(ValueError, match="failed observation"),
        driver.hold_at(point.x(), point.y(), button=right),
    ):
        bad_observation()
    assert events == [
        (QEvent.Type.MouseButtonPress, right),
        (QEvent.Type.MouseButtonRelease, right),
    ]


def test_plot_point_targets_a_named_canvas_in_a_multi_plot_window(
    surface, qapp
) -> None:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    page = QWidget()
    layout = QVBoxLayout(page)
    observed: list[tuple[float | None, float | None]] = []

    def record(event) -> None:
        observed.append((event.xdata, event.ydata))

    canvases: list[FigureCanvasQTAgg] = []
    for name in ("first_plot", "second_plot"):
        canvas = FigureCanvasQTAgg(Figure())
        canvas.setObjectName(name)
        axes = canvas.figure.add_subplot()
        axes.set(xlim=(-4, 6), ylim=(40, 60))
        layout.addWidget(canvas)
        canvases.append(canvas)
    canvases[1].mpl_connect("button_press_event", record)
    surface.setCentralWidget(page)
    qapp.processEvents()
    driver = _user_input.ComponentDriver(surface)
    with pytest.raises(LookupError, match="2 candidates"):
        driver.plot_point(1.0, 51.0)
    driver.click_at(*driver.plot_point(1.0, 51.0, object_name="second_plot"))
    assert observed == [pytest.approx((1.0, 51.0), abs=0.2)]
    canvases[1].hide()
    with pytest.raises(LookupError, match="second_plot"):
        driver.plot_point(1.0, 51.0, object_name="second_plot")
