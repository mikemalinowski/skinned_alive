"""
Tests how the canvas of the interface shows what it draws. The tests have no real
screen, so only what is asked of rendercanvas is looked at.
"""
import pytest

pytest.importorskip("rendercanvas")

from Qt import QtCore, QtWidgets

from skinned_alive import ui
from skinned_alive.ui import canvas


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def asked(monkeypatch):
    """
    Gives a list of the settings each new canvas is asked for, and puts the
    QApplication back afterwards.

    """
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    attribute = QtCore.Qt.AA_DontCreateNativeWidgetSiblings
    before = QtCore.QCoreApplication.testAttribute(attribute)

    created = []
    monkeypatch.setattr(canvas, "QRenderWidget", lambda parent, **settings: created.append(settings))
    yield created

    QtCore.QCoreApplication.setAttribute(attribute, before)
    application.setProperty(canvas.TO_SCREEN_PROPERTY, None)


# ----------------------------------------------------------------------------------------------------------------------
def test_qt_paints_unless_asked_not_to(asked):
    """
    Inside another application, nothing changes for its windows.

    """
    canvas.create_canvas()
    assert asked[0]["present_method"] == "bitmap"
    assert asked[0]["max_fps"] == canvas.MAX_FPS


# ----------------------------------------------------------------------------------------------------------------------
def test_drawing_to_the_screen(asked):
    """
    Drawing to the screen always comes with the setting which keeps the canvas in
    its place beside the panels.

    """
    ui.draw_to_screen()
    canvas.create_canvas()
    assert asked[0]["present_method"] == "screen"
    assert QtCore.QCoreApplication.testAttribute(QtCore.Qt.AA_DontCreateNativeWidgetSiblings)
