"""
The widget for the deformers in a stack. The deformer stack trait gives it from
ui().

This never imports the trait: it is given the stack.
"""
import functools
import weakref
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.extensions.traits.base import trait_factory
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- The domain which gives the colour
DOMAIN = "skinning"


# ----------------------------------------------------------------------------------------------------------------------
class DeformerStackWidget(QtWidgets.QWidget):
    """
    Lists the deformers in the order they are evaluated, with the first at the
    top. They can be added, removed, renamed and moved, and the arrow on a row
    selects its deformer. It is as tall as its rows need.

    Adding makes a new deformer, and removing deletes one. Nothing else in the ui
    can do either, or change their order.

    The stack is held weakly.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, stack: Any, parent: QtWidgets.QWidget | None = None):
        """
        Shows the deformers a stack has now, and follows its changes.

        Args:
            stack: The deformer stack trait.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._stack_reference = weakref.ref(stack)
        self._colour = theme.domain_colour([DOMAIN])

        # -- The deformer the buttons work on, which only this widget knows of
        self._active: str | None = None

        self._list = library.StackList(
            create_widgets=self._create_row_widgets,
            fits_rows=True,
            colour=self._colour,
            parent=self,
        )
        self._list.add_requested.connect(self._on_add_requested)
        self._list.remove_requested.connect(self._on_remove)
        self._list.renamed.connect(self._on_renamed)
        self._list.moved.connect(self._on_moved)
        self._list.activated.connect(self._on_activated)

        # -- Says that there are none, or why a name was refused until the next
        # -- change
        self._message = QtWidgets.QLabel(self)
        self._message.setWordWrap(True)
        self._message.setContentsMargins(8, 4, 8, 4)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._list)
        layout.addWidget(self._message)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        # -- Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so this is a function which holds what it needs
        self._name_signals: list[Any] = []
        changed, name_signals, on_changed = stack.changed, self._name_signals, self._on_changed
        changed.connect(on_changed)
        self.destroyed.connect(
            lambda *args: _disconnect(signals=[changed, *name_signals], slot=on_changed),
        )

        self._refresh()

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _deformers(self) -> dict[str, skinned_alive.Item]:
        """
        Gives the deformers by what the list knows them by. Their names will not
        do, as any number of them can have none.

        Returns:
            The {guid: deformer} in the order they are evaluated.

        """
        stack = self._stack_reference()
        if stack is None:
            return {}
        return {
            deformer.guid(): deformer
            for deformer in stack.deformers()
        }

    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows what the stack holds now.

        """
        self._refresh_timer.stop()
        deformers = self._deformers()
        if self._active not in deformers:
            self._active = next(iter(deformers), None)

        self._list.set_rows(
            names=list(deformers),
            active=self._active,
            labels={
                guid: _label(deformer=deformer)
                for guid, deformer in deformers.items()
            },
            icons={
                guid: _icon(deformer=deformer)
                for guid, deformer in deformers.items()
            },
            tool_tips={
                guid: f"{_kind(deformer=deformer).capitalize()}, evaluated {position} of {len(deformers)}"
                for position, (guid, deformer) in enumerate(deformers.items(), start=1)
            },
        )
        self._show_message(text="" if deformers else "There are no deformers")

        # -- A list kept from the start, as it is also what is disconnected at
        # -- the end
        _disconnect(signals=self._name_signals, slot=self._on_changed)
        self._name_signals[:] = [
            deformer.trait(constants.DEFAULT_TRAIT).name_changed
            for deformer in deformers.values()
        ]
        for signal in self._name_signals:
            signal.connect(self._on_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_message(self, text: str, colour: QtGui.QColor = theme.TEXT_DIM) -> None:
        """
        Says something below the list.

        Args:
            text: What to say, or an empty string for nothing.
            colour: The colour of the text.

        """
        self._message.setText(text)
        self._message.setStyleSheet(f"color: {colour.name()};")
        self._message.setVisible(bool(text))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_changed(self, *args: Any) -> None:
        """
        Refreshes when the stack or the name of a deformer has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row_widgets(self, name: str) -> list[QtWidgets.QWidget]:
        """
        Makes the arrow of a row.

        Args:
            name: What the list knows the deformer by.

        Returns:
            The widgets for the end of its row.

        """
        button = library.FlatIconButton(
            icon_path=resources.icon("chevron_right"),
            tool_tip="Select this deformer",
            hover_colour=self._colour,
        )
        button.clicked.connect(functools.partial(self._on_select, name))
        return [button]

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def create_add_menu(self) -> QtWidgets.QMenu:
        """
        Lists the types of deformer which can be made.

        Returns:
            The menu, which deletes itself when it closes.

        """
        menu = QtWidgets.QMenu(self)
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)

        # -- A menu is a window, which does not take the palette of its parent
        menu.setPalette(theme.dark_palette())

        stack = self._stack_reference()
        for deformer_type in stack.deformer_types() if stack is not None else []:
            action = menu.addAction(deformer_type.replace("_", " ").capitalize())
            icon_path = trait_factory().request(deformer_type).icon
            if icon_path:
                action.setIcon(QtGui.QIcon(icon_path))
            action.triggered.connect(functools.partial(self._on_add, deformer_type))

        if menu.isEmpty():
            menu.addAction("There are no types of deformer").setEnabled(False)
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add_requested(self) -> None:
        """
        Asks which type of deformer to add.

        """
        self.create_add_menu().popup(QtGui.QCursor.pos())

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add(self, deformer_type: str, *args: Any) -> None:
        """
        Makes a new deformer at the end, which is evaluated last, then lets the
        user name it.

        Args:
            deformer_type: The type of the deformer.
            *args: Whatever the signal passes, which is not used.

        """
        stack = self._stack_reference()
        if stack is None:
            return

        self._active = stack.create_deformer(deformer_type=deformer_type).guid()
        self._refresh()
        self._list.edit_name(name=self._active)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove(self, guid: str) -> None:
        """
        Deletes a deformer.

        Args:
            guid: The guid of the deformer.

        """
        deformer = self._deformers().get(guid)
        if deformer is not None:
            self._stack_reference().remove_deformer(deformer=deformer)
        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_renamed(self, guid: str, new_name: str) -> None:
        """
        Renames a deformer, unless another item has the name.

        Args:
            guid: The guid of the deformer.
            new_name: The name which was typed.

        """
        deformer = self._deformers().get(guid)
        if deformer is None:
            return

        renamed = deformer.trait(constants.DEFAULT_TRAIT).set_name(name=new_name)
        self._refresh()
        if not renamed:
            self._show_message(
                text=f"There is already an item called {new_name}.",
                colour=self._colour,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_moved(self, guid: str, index: int) -> None:
        """
        Moves a deformer.

        Args:
            guid: The guid of the deformer.
            index: Where to move it, counted from the top.

        """
        deformer = self._deformers().get(guid)
        if deformer is not None:
            self._stack_reference().set_deformer_index(deformer=deformer, idx=index)
        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_activated(self, guid: str) -> None:
        """
        Makes a deformer the one the buttons work on.

        Args:
            guid: The guid of the deformer.

        """
        self._active = guid
        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_select(self, guid: str, *args: Any) -> None:
        """
        Selects a deformer in the scene, so that its own traits can be seen.

        Args:
            guid: The guid of the deformer.
            *args: Whatever the signal passes, which is not used.

        """
        deformer = self._deformers().get(guid)
        if deformer is not None:
            deformer.scene().selection().select_items(items=[deformer])


# ----------------------------------------------------------------------------------------------------------------------
def _kind(deformer: skinned_alive.Item) -> str:
    """
    Says what kind of deformer an item is.

    Args:
        deformer: The deformer item.

    Returns:
        The identifier of the trait which does the deforming, such as "skin".

    """
    # -- That trait needs the deformer trait, so it is bound after it
    return deformer.assigned_traits()[-1].replace("_", " ")


# ----------------------------------------------------------------------------------------------------------------------
def _icon(deformer: skinned_alive.Item) -> str:
    """
    Gives the icon of a deformer, which is the one the Explorer shows too.

    Args:
        deformer: The deformer item.

    Returns:
        The path of the icon of the trait which does the deforming, or that of
        any deformer if it has none.

    """
    return next(
        trait.icon
        for trait in reversed(deformer.traits())
        if trait.icon
    )


# ----------------------------------------------------------------------------------------------------------------------
def _label(deformer: skinned_alive.Item) -> str:
    """
    Gives what to call a deformer.

    Args:
        deformer: The deformer item.

    Returns:
        Its name, or its kind if it has none.

    """
    return deformer.trait(constants.DEFAULT_TRAIT).name() or _kind(deformer=deformer)


# ----------------------------------------------------------------------------------------------------------------------
def _disconnect(signals: list[Any], slot: Any) -> None:
    """
    Disconnects a slot from some signals.

    Args:
        signals: The signals.
        slot: The slot.

    """
    for signal in signals:
        signal.disconnect(slot)
