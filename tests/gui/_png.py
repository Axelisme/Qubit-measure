"""Pixel size of encoded PNG replies."""

from io import BytesIO

from matplotlib.figure import Figure
from PIL import Image
from zcu_tools.gui.app.measure.figure_export import render_figure_reading_png


def png_size(png: bytes) -> tuple[int, int]:
    """Decode PNG bytes and return (width, height); other formats raise."""
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        image.load()
        return image.size


def reading_png_size() -> tuple[int, int]:
    """Return the (width, height) of a Figure rendered for reading. Call on the Qt thread."""
    return png_size(render_figure_reading_png(Figure()))
