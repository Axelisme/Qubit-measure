"""Redraw moving Matplotlib artists over the last full QtAgg frame."""

from collections.abc import Callable, Sequence

from matplotlib.artist import Artist
from matplotlib.backend_bases import DrawEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from zcu_tools.gui.lifetime import LifetimeScope


class PlotLayers:
    """Keep static artists cached while redrawing dynamic overlays.

    Pass the canvas and its attached overlay artists in any order, including
    navigation boxes. Overlays can change geometry, visibility and zorder.
    Leave backgrounds and axis decorations outside this list. Call refresh
    after overlay updates and draw_idle on the canvas after static changes.
    Everything runs on the Qt owner thread; close scope before detaching.
    """

    def __init__(
        self, scope: LifetimeScope, canvas: FigureCanvasQTAgg, artists: Sequence[Artist]
    ) -> None:
        self._canvas = canvas
        self._artists: tuple[Artist, ...] = ()
        self._restore_background: Callable[[], None] | None = None
        self.set_artists(artists)
        connection = canvas.mpl_connect("draw_event", scope.callback(self._capture))
        scope.add_cleanup(lambda: canvas.mpl_disconnect(connection))

    def set_artists(self, artists: Sequence[Artist]) -> None:
        """Track the current attached overlays, invalidating the frame when they change.

        When changing spectra, pass the new overlay list before the next draw.
        Artists no longer tracked are restored to normal full-frame drawing.
        """
        updated = tuple(artists)
        if updated == self._artists:
            return
        for artist in self._artists:
            if artist not in updated:
                artist.set_animated(False)
        for artist in updated:
            artist.set_animated(True)
        self._artists = updated
        self._restore_background = None

    def refresh(self) -> None:
        """Redraw overlays only, or queue a full frame if there is no valid cache."""
        restore = self._restore_background
        if restore is None or self._canvas.figure.stale:
            self._canvas.draw_idle()
            return
        restore()
        self._draw_artists()
        self._canvas.blit(self._canvas.figure.bbox)

    def _capture(self, _event: DrawEvent) -> None:
        # Saving uses a separate renderer (and includes animated artists).
        if self._canvas.is_saving():
            return
        canvas = self._canvas
        background = canvas.copy_from_bbox(canvas.figure.bbox)
        self._restore_background = lambda: canvas.restore_region(background)
        self._draw_artists()

    def _draw_artists(self) -> None:
        for artist in sorted(self._artists, key=Artist.get_zorder):
            if artist.get_visible():
                self._canvas.figure.draw_artist(artist)
