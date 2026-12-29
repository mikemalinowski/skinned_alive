"""
The canvas the viewport of the interface draws into.

There are two ways for it to show what was drawn. By default each frame is given
to Qt to paint, which works anywhere. After draw_to_screen each frame goes straight
to the screen, which is about twice as fast:

    qt_application = QtWidgets.QApplication([])
    ui.draw_to_screen()
    window = skinned_alive.SkinnedAliveWindow()

Nothing from Qt can be on top of the viewport then, other than menus and windows.
See skinned_alive/extensions/hud/base.py for what is drawn over it instead.
"""
from Qt import QtCore, QtWidgets
from rendercanvas.qt import QRenderWidget

# -- The most frames drawn in a second. They are only drawn when something changed.
MAX_FPS = 240

# -- Set on the QApplication by draw_to_screen
TO_SCREEN_PROPERTY = "skinned_alive_draw_to_screen"


# ----------------------------------------------------------------------------------------------------------------------
def draw_to_screen() -> None:
    """
    Makes every canvas created from now on draw straight to the screen. Call it
    once there is a QApplication, before creating a SkinnedAliveWindow.

    This is for when Skinned Alive is the whole application. Inside another
    one leave it out, as it changes how Qt makes the windows of everything.

    """
    # -- Drawing to the screen gives the canvas a window of its own, and Qt then
    # -- gives one to each widget beside it. Without this, it does not move the
    # -- window of the canvas when a panel opens on the left.
    QtCore.QCoreApplication.setAttribute(
        QtCore.Qt.AA_DontCreateNativeWidgetSiblings,
        True,
    )
    QtWidgets.QApplication.instance().setProperty(TO_SCREEN_PROPERTY, True)


# ----------------------------------------------------------------------------------------------------------------------
def create_canvas(parent: QtWidgets.QWidget | None = None) -> QRenderWidget:
    """
    Creates a canvas for a viewport.

    Args:
        parent: The parent widget.

    Returns:
        The canvas, which is a widget.

    """
    to_screen = QtWidgets.QApplication.instance().property(TO_SCREEN_PROPERTY)
    return QRenderWidget(
        parent,
        present_method="screen" if to_screen else "bitmap",
        max_fps=MAX_FPS,
        vsync=False,
    )
