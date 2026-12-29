
import os
from typing import Any

from Qt import QtWidgets, QtCore
import factories

from ... import constants
from ... import preferences


# ----------------------------------------------------------------------------------------------------------------------
class PreferenceWidgetFactory(factories.Factory):
    """
    The factory which finds every PreferenceWidget plugin, both in the plugins
    folder next to this file and in the folders given by the plugin
    environment variable. Use as_singular (or get_preference_widget) to get
    the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for PreferenceWidget plugins, identified by
        their identifier attribute, which names the type of preference value
        they show. When two share an identifier, the one with the highest
        priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=PreferenceWidget,
            plugin_identifier="identifier",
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
        When it is created, the preferences of every preference widget it
        found are declared, as with every other plugin type.

        Returns:
            The PreferenceWidgetFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
class PreferenceWidget(QtWidgets.QWidget):
    """
    A widget which shows and edits the value of a single preference. Each
    plugin handles one type of value, named by its identifier, such as
    "bool" or "rgba". The widget only shows and edits the value: whatever
    creates it is responsible for reading the preference into it with
    set_value and storing get_value when value_changed is emitted.

        widget_class = skinned_alive.get_preference_widget("float")
        widget = widget_class(parent=panel)
        widget.set_value(skinned_alive.preferences.get_preference("viewport.label.size"))
        widget.value_changed.connect(store_label_size)
    """

    # -- The type of preference value this widget shows
    identifier = ""

    # -- Emitted when the user changes the value. It is not emitted by
    # -- set_value, so storing the value on this signal never loops.
    value_changed = QtCore.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None, *args, **kwargs):
        """
        Creates the widget with an empty, margin-free layout which plugins add
        their editing widget to.

        Args:
            parent: The parent widget.
            *args: Not used, so plugins can take arguments of their own.
            **kwargs: Not used, so plugins can take arguments of their own.

        """
        super().__init__(parent)

        # -- Plugins put their editing widget in here, with no margins so it
        # -- lines up with the label it sits beside
        self.editor_layout = QtWidgets.QHBoxLayout(self)
        self.editor_layout.setContentsMargins(0, 0, 0, 0)

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: Any) -> None:
        """
        Shows the given value. Plugins re-implement this, and must not emit
        value_changed while doing so.

        Args:
            value: The preference value to show.

        """
        pass

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> Any:
        """
        Gives the value currently shown. Plugins re-implement this.

        Returns:
            The preference value shown by the widget, in a form which can be
            stored as JSON.

        """
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def emit_value_changed(self, *args: Any) -> None:
        """
        Emits value_changed. Plugins connect the change signal of their
        editing widget to this, as those pass the new value, which
        value_changed does not take.

        Args:
            *args: Whatever the connected signal passes, which is not used.

        """
        self.value_changed.emit()


# ----------------------------------------------------------------------------------------------------------------------
def get_preference_widget(identifier: str) -> type[PreferenceWidget] | None:
    """
    Returns the preference widget class which shows the given type of
    preference value.

    Args:
        identifier: The type of preference value, such as "bool" or "rgba".

    Returns:
        The PreferenceWidget class, or None when no plugin shows that type.

    """
    return PreferenceWidgetFactory.as_singular().request(identifier)
