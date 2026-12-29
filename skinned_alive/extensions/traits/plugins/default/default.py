import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import constants
from . import ui


# ----------------------------------------------------------------------------------------------------------------------
class DefaultTrait(skinned_alive.ItemTrait):
    """
    What every item has: a name, whether it is shown, and a way to delete it.
    The scene binds this to each item before any other trait.

    Only add to this what makes sense for every item there could be. Anything
    else belongs on a trait of its own.
    """

    identifier = constants.DEFAULT_TRAIT

    # -- Lower than any other trait, so it never hides a method of one and what
    # -- it offers comes last in menus
    priority = -1000

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Creates the trait with an empty name, shown.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(DefaultTrait, self).__init__(*args, **kwargs)

        self.declare_parameter(
            label="name",
            parameter_type="str",
            default_value="",
        )
        self._visibility = True

        # -- Hidden for now by a tool, on top of what the user chose. It is part of
        # -- how the scene is looked at rather than of the scene, so it is not
        # -- saved and can not be undone.
        self._temporarily_hidden = False

        # -- Not saved, as the traits which want this ask for it again whenever
        # -- the item is made
        self._never_draw = False

        # -- Why the user can not delete the item, or None if they can
        self._deletion_lock_reason: str | None = None

        # -- Emitted along with changed, for whatever only follows one of these
        self.name_changed = signalling.WeakSignal()
        self.visibility_changed = signalling.WeakSignal()

    # -- Name
    # ------------------------------------------------------------------------------------------------------------------
    def name(self):
        """
        Returns the name of the item.

        Returns:
            The name, which is an empty string until the item is given one.

        """
        return self.parameter("name").get()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Rename")
    def set_name(self, name):
        """
        Renames the item, unless another item in the scene already has the
        name. Any number of items can have no name.

        Args:
            name: The new name, or an empty string for none.

        Returns:
            True if the item now has the name (including when it already
            did) or False if the name is taken, and the previous name as the
            undo data.

        """
        original_name = self.name()
        if name == original_name:
            return True, skinned_alive.IgnoreUndo

        # -- Only items in the scene count, so the name of a deleted item can be
        # -- used again even while the undo history still holds that item
        if name and any(
            item.trait(self.identifier).name() == name
            for item in self.item().scene().all_items()
        ):
            return False, skinned_alive.IgnoreUndo

        self._apply_name(name=name)
        return True, original_name

    # ------------------------------------------------------------------------------------------------------------------
    @set_name.undoer
    def _undo_set_name(self, name, undo_data):
        """
        Puts back the name which set_name replaced.

        Args:
            name: The name which was set.
            undo_data: The previous name.

        """
        self._apply_name(name=undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    def rename_with_prompt(self):
        """
        Asks the user for a name and gives it to the item. They are told if
        another item already has it.

        """
        window = QtWidgets.QApplication.activeWindow()
        name, accepted = QtWidgets.QInputDialog.getText(
            window,
            "Rename",
            "Name:",
            text=self.name(),
        )
        if not accepted:
            return

        if not self.set_name(name=name):
            QtWidgets.QMessageBox.warning(
                window,
                "Rename",
                f"There is already an item called {name}.",
            )

    # -- Visibility
    # ------------------------------------------------------------------------------------------------------------------
    def visibility(self) -> bool:
        """
        Returns whether this item is set to be shown. This is only about the
        item itself, a hidden parent makes no difference.

        Returns:
            True if it is shown, False if it is hidden.

        """
        return self._visibility

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set visibility")
    def set_visibility(self, visible: bool):
        """
        Shows or hides the item. Its children are left as they are.

        Args:
            visible: True to show it, False to hide it.

        Returns:
            None for the caller, and the previous value as the undo data.

        """
        visible = bool(visible)
        original_visibility = self._visibility
        if visible == original_visibility:
            return None, skinned_alive.IgnoreUndo

        self._apply_visibility(visible=visible)
        return None, original_visibility

    # ------------------------------------------------------------------------------------------------------------------
    @set_visibility.undoer
    def _undo_set_visibility(self, visible, undo_data):
        """
        Puts back the visibility which set_visibility replaced.

        Args:
            visible: What was set.
            undo_data: The previous value.

        """
        self._apply_visibility(visible=undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    def set_temporarily_hidden(self, hidden: bool) -> None:
        """
        Hides the item for now, or stops doing so, whatever its visibility is.
        This is for a tool which hides what is in the way of the user. Unlike
        set_visibility it is not saved, and is not an undo step.

        Args:
            hidden: True to hide it, False to go back to its visibility.

        """
        hidden = bool(hidden)
        if hidden == self._temporarily_hidden:
            return

        # -- Nothing about the item itself is different, so changed is not emitted
        self._temporarily_hidden = hidden
        self.visibility_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def is_temporarily_hidden(self) -> bool:
        """
        Returns whether a tool has hidden this item for now.

        Returns:
            True if set_temporarily_hidden hid it.

        """
        return self._temporarily_hidden

    # ------------------------------------------------------------------------------------------------------------------
    def set_never_draw(self) -> None:
        """
        Says that this item is never drawn, whatever its visibility. A trait
        which is not something to look at calls this when it is made.

        There is no way to turn it off again, so that it does not matter which
        order the traits of an item are made in. Use set_visibility for anything
        which can be shown.

        """
        self._never_draw = True

    # ------------------------------------------------------------------------------------------------------------------
    def is_never_drawn(self) -> bool:
        """
        Returns whether this item is never drawn, even if it is shown.

        Returns:
            True if set_never_draw has been called.

        """
        return self._never_draw

    # ------------------------------------------------------------------------------------------------------------------
    def is_drawable(self) -> bool:
        """
        Returns whether this item may be drawn.

        Returns:
            False if it is hidden, for now or by the user, or is never drawn. True
            otherwise.

        """
        return self._visibility and not self._temporarily_hidden and not self._never_draw

    # -- Deleting
    # ------------------------------------------------------------------------------------------------------------------
    def set_deletion_lock(self, reason: str | None) -> None:
        """
        Stops the user from deleting the item from any panel or menu, for an item
        which is looked after by another. This is only for what the user does:
        delete always works, and so does deleting something above the item. It
        is not saved, so the trait which wants it has to ask again.

        Args:
            reason: What to tell the user when they try, or None to let them.

        """
        self._deletion_lock_reason = reason

    # ------------------------------------------------------------------------------------------------------------------
    def deletion_lock_reason(self) -> str | None:
        """
        Says why the user can not delete the item.

        Returns:
            What to tell them, or None if they can.

        """
        return self._deletion_lock_reason

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self) -> ui.DefaultWidget:
        """
        Gives the name and visibility of the item as a widget.

        Returns:
            A new DefaultWidget for this trait.

        """
        return ui.DefaultWidget(trait=self)

    # -- Menu
    # ------------------------------------------------------------------------------------------------------------------
    def contextual_functions(self) -> list[dict]:
        """
        Offers what can be done to any item in its right-click menu.

        Returns:
            A list of dictionaries, see ItemTrait.contextual_functions.

        """
        functions = [
            {
                "label": "Rename...",
                "callable": self.rename_with_prompt,
            },
        ]

        # -- There is nothing to show or hide on an item which is never drawn
        if not self._never_draw:
            functions.append(
                {
                    "label": "Hide" if self._visibility else "Show",
                    "callable": self._toggle_visibility,
                },
            )

        if self._deletion_lock_reason is None:
            functions.append(
                {
                    "label": "Delete",
                    "callable": self.item().delete,
                },
            )
        return functions

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _toggle_visibility(self) -> None:
        """
        Hides the item if it is shown, and shows it if it is hidden.

        """
        self.set_visibility(visible=not self._visibility)

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_name(self, name: str) -> None:
        """
        Stores the name and tells whatever is listening.

        Args:
            name: The name.

        """
        self.parameter("name").set(name)
        self.name_changed.emit()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_visibility(self, visible: bool) -> None:
        """
        Stores the visibility and tells whatever is listening.

        Args:
            visible: Whether the item is shown.

        """
        self._visibility = visible
        self.visibility_changed.emit()
        self.changed.emit()

    # -- Saving
    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        Returns the name and visibility of the item.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "name": self.name(),
            "visibility": self._visibility,
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        Sets the name and visibility. The name is set as it is, even if another
        item in the scene has the same one.

        Args:
            data: A dictionary given by serialise.

        Returns:
            An empty list, as nothing here can be left out.

        """
        if data["name"]:
            self._apply_name(name=data["name"])

        if not data["visibility"]:
            self._apply_visibility(visible=False)

        return []
