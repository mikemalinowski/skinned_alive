"""
The menus which the widgets of a tool show on a right-click, such as one which sets
the target of the tool. The tool makes the menu, and so owns what is in it:

    def _create_menu(self):
        menu = library.ContextMenu()
        menu.add_item(
            label="Set Target",
            callback=self.set_target,
            disabled_reason="" if self._selected_items() else "select a bone",
        )
        return menu

    library.add_context_menu(widget=slider, create_menu=self._create_menu)

It is made again for each right-click, so it always matches how things are.
"""
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from ..supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class ContextMenu(QtWidgets.QMenu):
    """
    A menu which is shown once and then deletes itself.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        """
        Creates an empty menu.

        Args:
            parent: The parent widget. One is found when it is shown without.

        """
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)

        # -- A menu is a window, which does not take the palette of its parent
        self.setPalette(theme.dark_palette())

    # ------------------------------------------------------------------------------------------------------------------
    def add_item(
        self,
        label: str,
        callback: Callable[[], Any],
        disabled_reason: str = "",
        is_ticked: bool | None = None,
    ) -> QtGui.QAction:
        """
        Adds an entry to the end.

        Args:
            label: What it says.
            callback: What to call when it is chosen.
            disabled_reason: Why it can not be chosen now, which is written after
                the label. Empty when it can be.
            is_ticked: Whether it is ticked, or None for one which never is.

        Returns:
            The action.

        """
        action = self.addAction(f"{label} ({disabled_reason})" if disabled_reason else label)
        action.setEnabled(not disabled_reason)
        if is_ticked is not None:
            action.setCheckable(True)
            action.setChecked(is_ticked)
        action.triggered.connect(lambda *args: callback())
        return action

    # ------------------------------------------------------------------------------------------------------------------
    def show_for(self, widget: QtWidgets.QWidget, position: QtCore.QPoint | None = None) -> None:
        """
        Shows the menu for a widget, until the user chooses or clicks elsewhere.

        Args:
            widget: The widget it belongs to.
            position: Where on the screen, or None for just below the widget.

        """
        if self.parentWidget() is None:
            # -- Not inside the widget, whose style sheet would change the menu
            self.setParent(widget.window(), self.windowFlags())
        self.popup(position or widget.mapToGlobal(QtCore.QPoint(0, widget.height())))


# ----------------------------------------------------------------------------------------------------------------------
class _MenuFilter(QtCore.QObject):
    """
    Shows a menu when the widget it is on is right-clicked.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, widget: QtWidgets.QWidget, create_menu: Callable[[], ContextMenu | None]):
        """
        Starts watching the widget, which owns this.

        Args:
            widget: The widget.
            create_menu: Gives a new menu, or None for there to be none.

        """
        super().__init__(widget)
        self._create_menu = create_menu
        widget.installEventFilter(self)

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        """
        Shows the menu on a right-click.

        Args:
            watched: The widget.
            event: What happened to it.

        Returns:
            True when it was a right-click, which is then dealt with.

        """
        if event.type() != QtCore.QEvent.ContextMenu:
            return False
        menu = self._create_menu()
        if menu is not None:
            menu.show_for(widget=watched, position=event.globalPos())
        return True


# ----------------------------------------------------------------------------------------------------------------------
def add_context_menu(widget: QtWidgets.QWidget, create_menu: Callable[[], ContextMenu | None]) -> None:
    """
    Gives any widget a menu for a right-click.

    Args:
        widget: The widget.
        create_menu: Called on each right-click for a new ContextMenu, or None for
            there to be none.

    """
    _MenuFilter(widget=widget, create_menu=create_menu)
