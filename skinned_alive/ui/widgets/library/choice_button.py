"""
This holds the ChoiceButton, which steps through a list of choices each time it is
clicked and shows the icon of whichever choice is active. With many choices a click
can list them instead.
"""
import functools
from collections.abc import Callable
from typing import Any

from Qt import QtCore
from Qt import QtGui
from Qt import QtWidgets

from .context_menu import ContextMenu
from .layered_icon_button import LayeredIconButton


# ----------------------------------------------------------------------------------------------------------------------
class ChoiceButton(LayeredIconButton):
    """
    A button which holds a list of choices. Clicking it makes the next choice active,
    wrapping back around to the first after the last. When the choices have labels, a
    right-click lists them.

    The icon of the active choice is drawn first, and any layered icons are drawn over
    the top of it.
    """

    # -- Emitted with the newly active choice whenever it changes
    active_choice_changed = QtCore.Signal(object)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
            self,
            choices: list = None,
            choice_icons: list = None,
            active_choice: object = None,
            colour: QtGui.QColor = None,
            choice_labels: list = None,
            choice_help_pages: list = None,
            label: str = "",
            tool_tip: str = "",
            click_lists: bool = False,
            parent: QtWidgets.QWidget = None,
    ):
        """
        Sets up the button with its choices.

        Args:
            choices: The values which the button steps through.
            choice_icons: The icon path for each choice. This is either a list in the
                same order as choices, or a dictionary keyed by choice. A choice
                without an icon has its label written instead, if it has one.
            active_choice: The choice which starts active. When None the first choice
                is used.
            colour: The colour which the icons are tinted with.
            choice_labels: What the user sees each choice called, in the same order as
                choices. Without these the tool tip shows the choice itself.
            choice_help_pages: The name of the help page of each choice, in the same
                order as choices. The one of the active choice is shown.
            label: What is being chosen, which the tool tip then starts with.
            tool_tip: More about it, for the tool tip.
            click_lists: True for a click to list the choices, rather than going
                to the next.
            parent: The parent widget.

        """
        super(ChoiceButton, self).__init__(colour=colour, parent=parent)

        self._choices = list(choices or list())
        self._choice_icons = dict()
        self._active_choice = None
        self._choice_labels = dict(zip(self._choices, choice_labels or list()))
        self._choice_help_pages = dict(zip(self._choices, choice_help_pages or list()))
        self._label = label
        self._tool_tip = tool_tip
        self._click_lists = click_lists

        self.set_choice_icons(choice_icons)

        # -- Fall back to the first choice so there is always one active
        if active_choice is None and self._choices:
            active_choice = self._choices[0]

        if active_choice is not None:
            self.set_active_choice(active_choice)

        self.clicked.connect(self.show_choices if click_lists else self.next_choice)

    # ------------------------------------------------------------------------------------------------------------------
    def choices(self) -> list:
        """
        The values which the button steps through.

        Returns:
            A copy of the list of choices.

        """
        return list(self._choices)

    # ------------------------------------------------------------------------------------------------------------------
    def set_choices(self, choices: list):
        """
        Sets the values the button steps through. If the active choice is no longer
        one of them then the first choice becomes active.

        Args:
            choices: The new list of choices.

        """
        self._choices = list(choices or list())

        if self._active_choice in self._choices:
            self.update()
            return

        self._set_active_choice(self._choices[0] if self._choices else None)

    # ------------------------------------------------------------------------------------------------------------------
    def choice_icons(self) -> dict:
        """
        The icon path of each choice.

        Returns:
            A copy of the dictionary of icon paths, keyed by choice.

        """
        return dict(self._choice_icons)

    # ------------------------------------------------------------------------------------------------------------------
    def set_choice_icons(self, choice_icons):
        """
        Sets the icon path of each choice.

        Args:
            choice_icons: Either a list of icon paths in the same order as the choices, or a
                dictionary of icon paths keyed by choice.

        """
        if choice_icons is None:
            self._choice_icons = dict()

        elif isinstance(choice_icons, dict):
            self._choice_icons = dict(choice_icons)

        else:
            self._choice_icons = dict(zip(self._choices, choice_icons))

        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def active_choice(self) -> object:
        """
        The choice which is currently active.

        Returns:
            The active choice, or None if there are no choices.

        """
        return self._active_choice

    # ------------------------------------------------------------------------------------------------------------------
    def set_active_choice(self, choice: object):
        """
        Makes the given choice active.

        Args:
            choice: The choice to make active. It must be one of the choices.

        """
        if choice not in self._choices:
            raise ValueError(f"{choice!r} is not one of the choices {self._choices!r}")

        self._set_active_choice(choice)

    # ------------------------------------------------------------------------------------------------------------------
    def next_choice(self) -> object:
        """
        Makes the choice after the active one active, wrapping back to the first
        choice after the last.

        Returns:
            The newly active choice, or None if there are no choices.

        """
        if not self._choices:
            return None

        index = self._choices.index(self._active_choice) if self._active_choice in self._choices else -1
        self._set_active_choice(self._choices[(index + 1) % len(self._choices)])

        return self._active_choice

    # ------------------------------------------------------------------------------------------------------------------
    def follow(self, changed: Any, get_choice: Callable[[], object]) -> None:
        """
        Keeps the button on whichever choice is in use, however it was chosen. This
        does not emit active_choice_changed, which is then only for the user. It lets
        go of the signal once the button is destroyed.

        Args:
            changed: The signal which is emitted when the choice may have changed.
            get_choice: Gives the choice in use, or None if there is none.

        """
        def on_changed(*args: Any) -> None:
            """
            Shows the choice in use.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            with QtCore.QSignalBlocker(self):
                self._set_active_choice(get_choice())

        on_changed()
        changed.connect(on_changed)
        self.destroyed.connect(lambda *args: changed.disconnect(on_changed))

    # ------------------------------------------------------------------------------------------------------------------
    def create_menu(self) -> QtWidgets.QMenu:
        """
        Lists the choices, with the active one ticked.

        Returns:
            The menu, which deletes itself when it closes.

        """
        menu = ContextMenu(parent=self)
        for choice in self._choices:
            menu.add_item(
                label=self._choice_labels.get(choice, str(choice)),
                callback=functools.partial(self._set_active_choice, choice),
                is_ticked=choice == self._active_choice,
            )
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    def show_choices(self, *args: Any) -> None:
        """
        Lists the choices below the button.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.create_menu().show_for(widget=self)

    # ------------------------------------------------------------------------------------------------------------------
    def contextMenuEvent(self, event: QtGui.QContextMenuEvent):
        """
        Lists the choices, if they have labels.

        Args:
            event: The event of the right-click.

        """
        if self._choice_labels:
            self.create_menu().popup(event.globalPos())

    # ------------------------------------------------------------------------------------------------------------------
    def _update_tool_tip(self) -> None:
        """
        Says which choice is active, and how to change it if there are labels.

        """
        if self._active_choice is None:
            self.setToolTip("")
            return

        active = self._choice_labels.get(self._active_choice, str(self._active_choice))
        hint = ""
        if self._click_lists:
            hint = "Click for a list"
        elif self._choice_labels:
            hint = "Click for the next, right-click for a list"
        lines = [f"{self._label}: {active}" if self._label else active, self._tool_tip, hint]
        self.setToolTip("\n".join(filter(None, lines)))

        # -- For the help, see ui/rich_tool_tips.py
        self.setProperty("skinned_alive_value", active)
        self.setProperty("skinned_alive_hint", hint)
        self.setProperty("skinned_alive_icon", self._choice_icons.get(self._active_choice))
        if self._choice_help_pages:
            self.setProperty("skinned_alive_tooltip", self._choice_help_pages.get(self._active_choice))

    # ------------------------------------------------------------------------------------------------------------------
    def _set_active_choice(self, value: object):
        """
        Stores the active choice, redraws, and emits active_choice_changed if it
        actually changed.

        Args:
            value: The choice to make active.

        """
        if value == self._active_choice:
            return

        self._active_choice = value
        self._update_tool_tip()
        self.update()
        self.active_choice_changed.emit(value)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter):
        """
        Paints the icon of the active choice, underneath the layered icons, or its
        label when it has no icon.

        Args:
            painter: The painter, already active on this widget.

        """
        path = self._choice_icons.get(self._active_choice)

        if not path:
            painter.setPen(self.colour() or self.palette().color(QtGui.QPalette.ButtonText))
            painter.drawText(
                self.rect(),
                QtCore.Qt.AlignCenter,
                self._choice_labels.get(self._active_choice, ""),
            )
            return

        self._paint_icon(
            painter=painter,
            path=path,
            colour=self.colour(),
        )
