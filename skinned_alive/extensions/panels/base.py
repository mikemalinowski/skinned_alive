"""
The base class and factory for panels.

A panel is a view of the scene which the main window puts in a dock or a
floating window, such as a list of bones. It says everything the window needs
to know about it as class attributes, so adding a panel is adding a plugin:

    class NotesPanel(skinned_alive.Panel):
        identifier = "notes"
        label = "Notes"
        menu_group = "General"

        def __init__(self, application, parent=None):
            super().__init__(application=application, parent=parent)
            ...

Opening and docking panels, their entries in the menus and remembering the layout
belong to the PanelHost, in skinned_alive/ui/widgets/panel_host.py.
"""
import enum
import os
import weakref
from collections.abc import Callable, Iterable
from typing import Any

import factories
from Qt import QtCore, QtWidgets

from ... import constants
from ... import preferences
from ..libraries.base import disable_unsupported


# ----------------------------------------------------------------------------------------------------------------------
class Placement(enum.Enum):
    """
    Where the host may put a panel.
    """

    # -- In a dock or a floating window, as the user likes
    DOCKABLE = "dockable"

    # -- Only ever in a window of its own
    FLOATING_ONLY = "floating_only"

    # -- In a dialog which blocks the rest of the application until it is
    # -- closed. It is never docked, and never reopened with the layout.
    MODAL = "modal"


# ----------------------------------------------------------------------------------------------------------------------
class PanelFactory(factories.Factory):
    """
    The factory which finds every Panel plugin, both in the plugins folder next
    to this file and in the folders given by the plugin environment variable.
    Use as_singular (or panel_factory) to get the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for Panel plugins, identified by their
        identifier attribute. When two panels share an identifier, the one with
        the highest priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=Panel,
            plugin_identifier="identifier",
            versioning_identifier="priority",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "plugins",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls):
        """
        Returns the shared factory, creating it the first time this is called.
        When it is created, the preferences of every panel it found are
        declared.

        Returns:
            The PanelFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
class Panel(QtWidgets.QWidget):
    """
    The base class for every panel plugin.

    A panel reads the model and calls the model's methods. It never holds rules
    of its own, never creates docks or menus, and never talks to other panels:
    the model's signals keep them all in step.

    It is created each time it is opened and destroyed when it is closed, so
    anything worth keeping belongs on the model or in state().
    """
    identifier = ""

    # -- To replace a built in panel, use the same identifier and a higher
    # -- priority
    priority = 0

    # -- What the title bar and the menu show. The icon is the path of an image,
    # -- such as skinned_alive.resources.icon("stack"), or None.
    label = ""
    icon: str | None = None

    # -- The submenu of Window > Panels it is listed in
    menu_group = "General"

    # -- Where it is in the menus instead, such as "Edit/Preferences". The last part
    # -- is the text of the entry, and the others are submenus, which are made when
    # -- they are not there. menu_group is then not used.
    menu_path = ""

    # -- Where it may go, and where it opens until the user has moved it
    placement = Placement.DOCKABLE
    default_area = QtCore.Qt.LeftDockWidgetArea
    starts_floating = False

    # -- How big it is when it floats, until the user has resized it
    floating_size = QtCore.QSize(320, 420)

    # -- When True the menu opens another copy each time, rather than opening
    # -- and closing the only one
    allow_multiple = False

    # -- The domains it belongs to, as for tools. It has the colour of the first.
    expose_to_domains: list[str] = []

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries: list[str] = []

    # -- The preferences this panel reads, as a list of Preference. See
    # -- skinned_alive.preferences.
    preferences: list = []

    # -- Emitted with the new subtitle. Use set_subtitle to change it.
    subtitle_changed = QtCore.Signal(str)

    # -- Emitted by request_close. Whatever holds the panel closes it.
    close_requested = QtCore.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any, parent: QtWidgets.QWidget | None = None):
        """
        Holds the application weakly. Subclasses build their widgets after
        calling this.

        Args:
            application: The App the panel shows.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._application_reference = weakref.ref(application)
        self._subtitle = ""

        # -- Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so this is a function which is given the list instead
        connections: list[tuple[Any, Callable]] = []
        self._connections = connections
        self.destroyed.connect(lambda *args: _disconnect_all(connections=connections))

    # ------------------------------------------------------------------------------------------------------------------
    def application(self) -> Any:
        """
        Gives the application this panel shows.

        Returns:
            The App, or None if it no longer exists.

        """
        return self._application_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def listen(self, signal: Any, slot: Callable) -> None:
        """
        Connects a model signal to this panel until the panel is destroyed. Use
        this for every model signal, as one left connected would call into a
        widget which is gone.

        Args:
            signal: The signal of the application, scene, item or trait.
            slot: What to call. It is kept alive, so it can be a lambda.

        """
        signal.connect(slot)
        self._connections.append((signal, slot))

    # ------------------------------------------------------------------------------------------------------------------
    def stop_listening(self, signal: Any, slot: Callable) -> None:
        """
        Undoes a listen, such as when the application has changed to another
        scene. Do not call this for a signal from something which that same
        signal called, as signalling would then skip its next listener.

        Args:
            signal: The signal which was given to listen.
            slot: The slot which was given with it.

        """
        for index, (connected_signal, connected_slot) in enumerate(self._connections):
            if connected_signal is signal and connected_slot == slot:
                del self._connections[index]
                signal.disconnect(slot)
                return

    # ------------------------------------------------------------------------------------------------------------------
    def follow(self, signals: Iterable[Any], slot: Callable) -> None:
        """
        Makes a slot listen to these signals and no others, such as those of
        the items a panel shows now. Signals it listens to already are left as
        they are, so this can be called each time the panel is refreshed.

        As for stop_listening, do not call this from the slot itself. Start a
        timer there, and call it once that runs out.

        Args:
            signals: The signals.
            slot: What to call. Give the same one each time, so not a lambda.

        """
        # -- Signals are told apart by which object they are
        wanted = {
            id(signal): signal
            for signal in signals
        }
        kept = []
        for connected_signal, connected_slot in self._connections:
            if connected_slot != slot or wanted.pop(id(connected_signal), None) is not None:
                kept.append((connected_signal, connected_slot))
            else:
                connected_signal.disconnect(connected_slot)

        # -- The same list, as it is also what is disconnected at the end
        self._connections[:] = kept
        for signal in wanted.values():
            self.listen(signal=signal, slot=slot)

    # ------------------------------------------------------------------------------------------------------------------
    def subtitle(self) -> str:
        """
        Gives what the title bar shows after the label.

        Returns:
            The text, which is empty until set_subtitle is called.

        """
        return self._subtitle

    # ------------------------------------------------------------------------------------------------------------------
    def set_subtitle(self, subtitle: str) -> None:
        """
        Sets what the title bar shows after the label, such as how many things
        are listed.

        Args:
            subtitle: The text, or an empty string for none.

        """
        if subtitle != self._subtitle:
            self._subtitle = subtitle
            self.subtitle_changed.emit(subtitle)

    # ------------------------------------------------------------------------------------------------------------------
    def request_close(self) -> None:
        """
        Asks to be closed, such as when a Cancel button is pressed. The dock or
        dialog holding the panel does the closing, so a panel never closes a
        window which is not its own. Outside a host nothing happens.

        """
        self.close_requested.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def header_widgets(self) -> list[QtWidgets.QWidget]:
        """
        Gives widgets to show in the title bar, such as a lock. This is asked
        once, after the panel is made.

        Returns:
            The widgets, from left to right.

        """
        return []

    # ------------------------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        """
        Gives what this panel should remember when the application is closed and
        opened again, such as how it is sorted.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {}

    # ------------------------------------------------------------------------------------------------------------------
    def restore_state(self, state: dict) -> None:
        """
        Puts back what state gave. It may have come from an older version of
        the panel, so anything can be missing.

        Args:
            state: The dictionary given by state.

        """


# ----------------------------------------------------------------------------------------------------------------------
def _disconnect_all(connections: list[tuple[Any, Callable]]) -> None:
    """
    Disconnects everything a panel listened to.

    Args:
        connections: The signals with their slots, which is emptied.

    """
    while connections:
        signal, slot = connections.pop()
        signal.disconnect(slot)


# ----------------------------------------------------------------------------------------------------------------------
def panel_factory() -> PanelFactory:
    """
    Returns the shared factory of panels.

    Returns:
        The PanelFactory instance.

    """
    return PanelFactory.as_singular()
