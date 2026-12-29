"""
The title bar of a panel.
"""
import pytest

pytest.importorskip("PySide6")

from Qt import QtGui, QtWidgets

from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["#8fcc6c", "#d070cc", "#e3aa65"])
def test_the_background_has_a_little_of_the_colour(name):
    """
    The bar is filled with the grey of a header and some of the colour it is given.

    Args:
        name: The colour.

    """
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    header = library.PanelHeader(title="", colour=QtGui.QColor(name))
    header.resize(300, header.HEIGHT)
    image = header.grab().toImage()

    # -- Between the title, which is empty, and the buttons
    painted = image.pixelColor(image.width() // 2, image.height() // 2)
    wanted = theme.mixed(colour=QtGui.QColor(name), background=theme.HEADER, amount=0.15)
    for part in ("red", "green", "blue"):
        assert abs(getattr(painted, part)() - getattr(wanted, part)()) <= 1
    assert painted != theme.HEADER
    header.deleteLater()
    application.processEvents()
