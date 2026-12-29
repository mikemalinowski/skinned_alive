"""
What is shown while the application starts.
"""
from Qt import QtCore, QtGui, QtWidgets

from .. import resources


# ----------------------------------------------------------------------------------------------------------------------
def show_splash_screen() -> QtWidgets.QSplashScreen:
    """
    Shows the splash screen, in the middle of the main screen. Call it once there is a
    QApplication, and before creating a SkinnedAliveWindow, as that is what takes the
    time. It closes when it is told which window it was waiting for:

        splash_screen = ui.show_splash_screen()
        window = skinned_alive.SkinnedAliveWindow()
        window.show()
        splash_screen.finish(window)

    This is for when Skinned Alive is the whole application. Inside another one leave
    it out.

    Returns:
        The splash screen. Keep hold of it, as it goes when nothing does.

    """
    screen = QtWidgets.QApplication.primaryScreen()

    # -- A pixel of the image for each pixel of the screen, so that it is sharp
    pixmap = QtGui.QPixmap(resources.get("splash.png"))
    pixmap.setDevicePixelRatio(screen.devicePixelRatio())

    splash_screen = QtWidgets.QSplashScreen(screen, pixmap)

    # -- The corners of the image are round
    splash_screen.setAttribute(QtCore.Qt.WA_TranslucentBackground)
    splash_screen.show()

    # -- Nothing else lets Qt draw it until the window is ready
    QtWidgets.QApplication.processEvents()
    return splash_screen
