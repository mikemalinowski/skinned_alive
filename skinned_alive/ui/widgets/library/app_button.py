"""
The app button: the project's name on one button that opens File, Edit, Window and Help.

It stands in for the menu bar, in the locked dock above the left docks (owner
choice). The window builds its menus into one root QMenu, as it would into the
menu bar, and hands it over with a callable naming the project:

    >>> button = AppButton(root, title=window_title)

The window calls refresh() with its title, so the name and unsaved marker follow
the project.
"""

from collections.abc import Callable

from Qt import QtCore, QtGui, QtWidgets

from ..supporting import theme

# -- The button's height in pixels; 0 fills the dock, which is as tall as the
# -- view bar. A taller button makes the dock taller; a shorter one sits centred
HEIGHT = 36

# -- The space round the button, inside the dock
MARGIN = 1

# -- The border and fill, in the bones colour as the app's icon is
STYLE = (
    "QToolButton { border: 1px solid #605544; border-radius: 5px; background: #4a4134;"
    " padding: 4px 8px; text-align: left;"
    f" color: {theme.TEXT.name()}; }}"
    "QToolButton:hover { background: #564b3b; }"
    "QToolButton::menu-indicator { subcontrol-position: right center; right: 8px; }"
)

# -- The icon's size beside the name
ICON_SIZE = 20

# -- Room kept on the right for the menu's arrow, so the name never runs under it
ARROW_ROOM = 64


# ----------------------------------------------------------------------------------------------------------------------
class AppButton(QtWidgets.QWidget):
    """
    The project's name on one button; a click drops every menu down from it.

    Attributes:
        root: The QMenu holding File, Edit, Window and Help as its submenus.
        title: Returns the project's file name and unsaved marker, or the
            application's name with no project.
        button: The QToolButton.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        icon: str,
        root: QtWidgets.QMenu,
        title: Callable[[], str],
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Lays out the one button, filling the dock's width.

        Args:
            icon: The path of the icon shown beside the name.
            root: The QMenu holding the window's menus as submenus.
            title: Returns the text naming the project.
            parent: The parent widget.

        """
        super().__init__(parent)
        self.root = root or Menu()
        self.title = title

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(
            MARGIN,
            MARGIN,
            MARGIN,
            MARGIN,
        )

        # -- An instant popup: one click opens the menus, as a menu bar's title does
        self.button = QtWidgets.QToolButton(self)
        self.button.setMenu(self.root)
        self.button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setIcon(QtGui.QIcon(icon))
        self.button.setIconSize(QtCore.QSize(ICON_SIZE, ICON_SIZE))
        self.button.setStyleSheet(STYLE)
        self.button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

        # -- A set height is kept to, centred in the dock; else it fills the dock
        if HEIGHT:
            self.button.setFixedHeight(HEIGHT)
        layout.addWidget(
            self.button,
            0,
            QtCore.Qt.AlignmentFlag.AlignVCenter,
        )
        self.refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def menus(self) -> list[QtWidgets.QMenu]:
        """
        Returns File, Edit, Window and Help, in the order the window built them.

        Returns:
            Each submenu of the root.

        """
        result = []
        for action in self.root.actions():
            if action.menu() is not None:
                result.append(action.menu())

        return result

    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """
        Shows the project's name, shortened to the button's width.

        """
        # -- A long file name is cut with "..." rather than widening the dock
        room = max(self.button.width() - ARROW_ROOM, 0)
        metrics = self.button.fontMetrics()
        text = metrics.elidedText(
            "  " + self.title,
            QtCore.Qt.TextElideMode.ElideRight,
            room,
        )
        self.button.setText(text)
        self.button.setToolTip(self.title)

    # ------------------------------------------------------------------------------------------------------------------
    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """
        Fits the name again as the dock's width changes.

        Args:
            event: Qt's event.

        """
        super().resizeEvent(event)
        self.refresh()


# ----------------------------------------------------------------------------------------------------------------------
class Menu(QtWidgets.QMenu):

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Makes an empty root menu, used when no root is given.

        """
        super().__init__()