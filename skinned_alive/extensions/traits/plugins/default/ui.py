"""
The widget for the name and visibility of an item. The default trait gives it from
ui().

This never imports the trait: it is given it.
"""
import weakref
from typing import Any

from Qt import QtWidgets

from skinned_alive.ui.widgets.supporting import theme

# -- The domain which gives the colour
DOMAIN = "selection"


# ----------------------------------------------------------------------------------------------------------------------
class DefaultWidget(QtWidgets.QWidget):
    """
    Renames an item, and shows or hides it.

    The trait is held weakly.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, trait: Any, parent: QtWidgets.QWidget | None = None):
        """
        Shows the name and visibility an item has now, and follows its changes.

        Args:
            trait: The default trait of the item.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._trait_reference = weakref.ref(trait)

        self._name_field = QtWidgets.QLineEdit(self)
        self._name_field.editingFinished.connect(self._on_name_entered)
        self._name_field.textEdited.connect(self._clear_message)

        # -- There is nothing to show or hide on an item which is never drawn
        self._visibility_checkbox = QtWidgets.QCheckBox(self)
        self._visibility_checkbox.setEnabled(not trait.is_never_drawn())
        self._visibility_checkbox.setToolTip(
            "This is never drawn" if trait.is_never_drawn() else "Whether this is drawn. Its children are not changed.",
        )
        self._visibility_checkbox.toggled.connect(self._on_visibility_toggled)

        # -- Says why a name was refused, until the next change
        self._message = QtWidgets.QLabel(self)
        self._message.setWordWrap(True)
        self._message.setStyleSheet(f"color: {theme.domain_colour([DOMAIN]).name()};")
        self._message.hide()

        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addRow("Name", self._name_field)
        layout.addRow(self._message)
        layout.addRow("Visible", self._visibility_checkbox)

        # -- Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so this is a function which holds what it needs
        connections = [
            (trait.name_changed, self._show_name),
            (trait.visibility_changed, self._show_visibility),
        ]
        for signal, slot in connections:
            signal.connect(slot)
        self.destroyed.connect(lambda *args: _disconnect(connections=connections))

        self._show_name()
        self._show_visibility()

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _show_name(self, *args: Any) -> None:
        """
        Shows the name the item has now.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        trait = self._trait_reference()
        if trait is not None:
            self._name_field.setText(trait.name())
        self._clear_message()

    # ------------------------------------------------------------------------------------------------------------------
    def _show_visibility(self, *args: Any) -> None:
        """
        Shows the visibility the item has now.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        trait = self._trait_reference()
        if trait is not None:
            self._visibility_checkbox.setChecked(trait.visibility())

    # ------------------------------------------------------------------------------------------------------------------
    def _clear_message(self, *args: Any) -> None:
        """
        Takes away what was said about the last name.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._message.hide()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_name_entered(self) -> None:
        """
        Renames the item, unless another item has the name. The field then goes
        back to the name it has.

        """
        trait = self._trait_reference()
        name = self._name_field.text()

        # -- Qt says this again when the field loses the focus
        if trait is None or name == trait.name():
            return

        if not trait.set_name(name=name):
            self._show_name()
            self._message.setText(f"There is already an item called {name}.")
            self._message.show()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_visibility_toggled(self, visible: bool) -> None:
        """
        Shows or hides the item.

        Args:
            visible: Whether the box is ticked.

        """
        trait = self._trait_reference()
        if trait is not None:
            trait.set_visibility(visible=visible)


# ----------------------------------------------------------------------------------------------------------------------
def _disconnect(connections: list[tuple[Any, Any]]) -> None:
    """
    Disconnects slots from their signals.

    Args:
        connections: Each signal with its slot.

    """
    for signal, slot in connections:
        signal.disconnect(slot)
