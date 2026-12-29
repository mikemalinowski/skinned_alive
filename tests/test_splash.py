"""
What is shown while the application starts.
"""
import pytest
from Qt import QtWidgets

from skinned_alive import resources, ui


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def qt_application():
    """
    Gives the QApplication, which widgets need.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
def test_the_splash_screen_goes_once_the_window_is_there(qt_application):
    """
    It shows the splash image as sharply as the screen can, until the window is shown.

    """
    splash_screen = ui.show_splash_screen()
    assert splash_screen.isVisible()

    pixmap = splash_screen.pixmap()
    assert pixmap.toImage() == type(pixmap)(resources.get("splash.png")).toImage()
    assert pixmap.devicePixelRatio() == qt_application.primaryScreen().devicePixelRatio()

    window = QtWidgets.QWidget()
    window.show()
    splash_screen.finish(window)
    assert not splash_screen.isVisible()

    window.close()
    window.deleteLater()
    splash_screen.deleteLater()
    qt_application.processEvents()
