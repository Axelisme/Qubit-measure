"""One pane of named native figures, shared by experiment and workflow tabs."""

from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QLabel, QVBoxLayout, QWidget

from .figure_pager import FigurePager
from .figure_pane_layout import FigurePaneLayout


class NamedFigurePane(QWidget):
    """Page attached canvases four at a time below their shared pager.

    The stack's current canvas is the only record of the selected figure. A plot
    host attaches canvases through container, which leaves the selection alone;
    call arrange afterwards on the Qt owner. No Figure is owned here.
    """

    def __init__(self, name: str, placeholder: str) -> None:
        """name forms the public targets figures.pager.<name> and figures.tile.<name>.<i>.

        placeholder is the text shown while no canvas is attached.
        """
        super().__init__()
        self._name = name
        self.stack = FigurePaneLayout()
        label = QLabel(placeholder, self.stack)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack.addWidget(label)
        self.container = self.stack.figure_container(label)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(FigurePager(self.stack, name))
        layout.addWidget(self.stack, stretch=1)

    def arrange(self) -> None:
        """Tile the attached canvases; select the first one if none is selected."""
        for index in range(1, self.stack.count()):
            canvas = self.stack.widget(index)
            if canvas is not None:
                canvas.setObjectName(f"figures.tile.{self._name}.{index - 1}")
        has_figures = self.stack.count() > 1
        if has_figures and self.stack.currentIndex() == 0:
            self.stack.setCurrentIndex(1)
        self.stack.set_tiled(tiled=has_figures)

    def clear(self) -> None:
        """Detach every canvas; Figures kept by their owner stay saveable."""
        self.container.clear_dynamic_canvases()
        self.arrange()

    def current_figure(self) -> Figure | None:
        """Borrow the selected native Figure without rendering, or None if empty.

        A mounted canvas without a Figure raises RuntimeError.
        """
        if self.stack.currentIndex() == 0:
            return None
        figure = getattr(self.stack.currentWidget(), "figure", None)
        if not isinstance(figure, Figure):
            raise RuntimeError(f"{self._name} canvas has no matplotlib figure")
        return figure
