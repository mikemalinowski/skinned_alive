"""
The border round the panels and the viewport, in the colour of a domain.
"""
import pytest

pytest.importorskip("PySide6")

from Qt import QtGui, QtWidgets

from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.library import colour_frame
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def frame():
    """
    Gives a frame round an empty widget.

    """
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    made = library.ColourFrame(widget=QtWidgets.QWidget())
    made.resize(200, 100)
    yield made
    made.deleteLater()
    application.processEvents()


# ----------------------------------------------------------------------------------------------------------------------
def edge(frame):
    """
    Gives the colour halfway down the left edge.

    Args:
        frame: The frame.

    Returns:
        The QColor.

    """
    image = frame.grab().toImage()
    return image.pixelColor(0, image.height() // 2)


# ----------------------------------------------------------------------------------------------------------------------
def alike(first, second):
    """
    Says whether two colours are the same but for rounding.

    Args:
        first: A QColor.
        second: Another.

    Returns:
        True if they are.

    """
    return all(abs(a - b) <= 2 for a, b in zip(first.getRgb()[:3], second.getRgb()[:3]))


# ----------------------------------------------------------------------------------------------------------------------
def test_the_border_follows_the_colour(frame):
    """
    It is grey to begin with and without a colour, and otherwise the dimmed colour.
    What is inside stays where it is.

    """
    inside = frame.layout().itemAt(0).widget()
    assert alike(edge(frame), theme.LINE)
    margin = colour_frame.MARGIN
    place = inside.geometry()
    assert (place.x(), place.y(), place.width(), place.height()) == (
        margin,
        margin,
        200 - 2 * margin,
        100 - 2 * margin,
    )

    for name in ("#8fcc6c", "#d070cc"):
        frame.set_colour(QtGui.QColor(name))
        wanted = theme.mixed(colour=QtGui.QColor(name), background=theme.PANEL, amount=0.35)
        assert alike(edge(frame), wanted)
        assert inside.geometry() == place

    frame.set_colour(None)
    assert alike(edge(frame), theme.LINE)
