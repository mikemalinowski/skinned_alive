"""
The right-click menu of an item, made from what its traits offer. Anything which
shows an item can use it, and gets the same menu:

    menu = build_item_menu(item=item, parent=self)
    if not menu.isEmpty():
        menu.popup(position)
"""
import logging
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from .supporting import theme

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
def build_item_menu(item: Any, parent: QtWidgets.QWidget | None = None) -> QtWidgets.QMenu:
    """
    Builds the menu of an item from the contextual_functions of its traits, with
    a line between those of one trait and the next. A trait which fails is logged
    and left out.

    Build it each time it is opened, as what a trait offers can change.

    Args:
        item: The item which was right-clicked.
        parent: The parent widget.

    Returns:
        The menu, which is empty if no trait offers anything. It deletes itself
        when it closes.

    """
    menu = QtWidgets.QMenu(parent)
    menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)

    # -- A menu is a window, which does not take the palette of its parent
    menu.setPalette(theme.dark_palette())

    # -- The highest priority goes first, which puts the default trait last
    for trait in reversed(item.traits()):
        try:
            functions = [
                (function["label"], function["callable"], function.get("icon"))
                for function in trait.contextual_functions()
            ]
        except Exception:
            log.exception(f"Could not ask the {trait.identifier!r} trait for its menu")
            continue

        # -- Only between traits which gave something, so there is never a line
        # -- at the top or two in a row
        if functions and not menu.isEmpty():
            menu.addSeparator()

        for label, function, icon_path in functions:
            action = menu.addAction(label)
            if icon_path:
                action.setIcon(QtGui.QIcon(icon_path))
            action.triggered.connect(_without_arguments(function=function))
    return menu


# ----------------------------------------------------------------------------------------------------------------------
def _without_arguments(function: Callable[[], Any]) -> Callable[..., None]:
    """
    Wraps a function so that it can be connected to a signal which passes
    something, such as whether an action is ticked.

    Args:
        function: The function, which takes nothing.

    Returns:
        A function which can be given anything.

    """
    def call(*args: Any) -> None:
        """
        Calls the function.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        function()

    return call
