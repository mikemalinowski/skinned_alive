"""
Gives all of the weight of the selected bones to another bone.
"""
from typing import Any

import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class MoveWeightsToBoneTool(skinned_alive.Tool):
    """
    Holds a destination bone, set from the right-click menu. The selected bones are left
    with no weight, and the destination gains what they had. Every other bone keeps its
    own.
    """
    identifier = "move_weights_to_bone"
    required_libraries = ["skinning", "transforms"]
    label = "Move Weights To Bone"
    expose_to_domains = ["skinning"]
    order = 93

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no destination.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.move_weights_to_bone.move",
            callable_object=self.move,
            label="Move Weights To Bone",
        )
        self.application().shortcuts.register_shortcut(
            identifier="tool.move_weights_to_bone.set_destination",
            callable_object=self.set_destination,
            label="Set Destination Bone",
        )

        # -- Emitted when the destination is set or forgotten
        self.destination_changed = signalling.Signal()

        # -- The guid is kept rather than the bone, so a bone which is deleted and then
        # -- brought back by an undo is still the destination
        self._destination_guid = None
        application.scene_changed.connect(self._on_scene_changed)

    # -- The destination
    # ------------------------------------------------------------------------------------------------------------------
    def set_destination(self, *args: Any) -> None:
        """
        Makes the bone which was selected last the destination, which is not recorded.

        Args:
            *args: Whatever a menu passes, which is not used.

        """
        bone = skinned_alive.library("skinning").last_selected_bone(selection=self.application().selection())
        if bone is None:
            self._refuse(text="Select a bone to be the destination")
            return
        self._destination_guid = bone.guid()
        self.destination_changed.emit()
        self.send_message(
            text=f"Destination bone set to {self._name_of(bone=bone)}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def clear_destination(self, *args: Any) -> None:
        """
        Forgets the destination.

        Args:
            *args: Whatever a menu passes, which is not used.

        """
        self._destination_guid = None
        self.destination_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def destination(self) -> Any:
        """
        Gives the bone which the weights go to.

        Returns:
            The bone item, or None if there is none or it has been deleted.

        """
        if self._destination_guid is None:
            return None
        return self.application().scene().find_item(self._destination_guid)

    # -- Moving
    # ------------------------------------------------------------------------------------------------------------------
    def move(self, *args: Any) -> None:
        """
        Gives the weights of the selected bones to the destination, on every layer, as
        one undo step. This is for the selected vertices, or for all of them on every
        visible skin when none are selected. If any of the weights are locked then
        nothing is moved.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        destination = self.destination()
        if destination is None:
            self._refuse(
                text="Right-click Move To Bone to set a destination bone"
                if self._destination_guid is None
                else "The destination bone has been deleted, so right-click Move To Bone to set another",
            )
            return

        sources = [
            bone
            for bone in self.application().selection().items("bones")
            if bone is not destination
        ]
        if not sources:
            self._refuse(text=f"Select the bones to move the weights of to {self._name_of(bone=destination)}")
            return

        found = skinning.selected_or_visible_skins(scene=self.application().scene())
        if not found:
            self._refuse(text="There are no skinned vertices to move the weights of")
            return
        if skinning.are_weights_to_move_locked(found=found, bones=sources, receiver=destination):
            self._refuse(text="Some of the weights to move are locked, so unlock them first")
            return

        moved, held_back = skinning.move_weights(
            found=found,
            bones=sources,
            receiver=destination,
        )
        names = skinned_alive.library("transforms").names_text(items=sources)
        if not moved:
            self._refuse(text=f"There is no weight to move from {names}")
            return
        self.send_message(
            **skinning.edit_message(
                text=(
                    f"Moved the weights of {names} to {self._name_of(bone=destination)} on "
                    f"{moved:,} {'vertex' if moved == 1 else 'vertices'}"
                ),
                held_back=held_back,
            ),
        )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Move To Bone", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "move_weights_to_bone")
        button = library.ColourButton(
            label="Move To Bone",
            colour=colour,
            icon_path=resources.icon("weights_to_bone"),
            create_menu=self._create_menu,
        )
        button.setProperty("skinned_alive_tooltip", "move_weights_to_bone")
        button.clicked.connect(self.move)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.move_weights_to_bone.move",
        )
        container.add_widget(button, label="Move To Bone")

        def update_tool_tip() -> None:
            """
            Says what the destination is.

            """
            destination = self.destination()
            status = f"Destination: {self._name_of(bone=destination) if destination is not None else 'not set'}"
            button.set_tool_tip(f"Move the weights of the selected bones to the destination bone\n{status}")
            button.setProperty("skinned_alive_status", status)

        update_tool_tip()
        self.destination_changed.connect(update_tool_tip)
        container.destroyed.connect(lambda *args: self.destination_changed.disconnect(update_tool_tip))
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create_menu(self) -> library.ContextMenu:
        """
        Makes the menu which sets the destination.

        Returns:
            The menu.

        """
        selected = skinned_alive.library("skinning").last_selected_bone(selection=self.application().selection())
        destination = self.destination()
        menu = library.ContextMenu()
        menu.add_item(
            label=(
                f"Set Destination Bone ({self._name_of(bone=selected)})"
                if selected is not None
                else "Set Destination Bone"
            ),
            callback=self.set_destination,
            disabled_reason="" if selected is not None else "select a bone",
        )
        menu.add_item(
            label=(
                f"Clear Destination Bone ({self._name_of(bone=destination)})"
                if destination is not None
                else "Clear Destination Bone"
            ),
            callback=self.clear_destination,
            disabled_reason="" if destination is not None else "none is set",
        )
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _name_of(bone: Any) -> str:
        """
        Gives what to call a bone in a message.

        Args:
            bone: The bone item.

        Returns:
            The name.

        """
        return skinned_alive.library("transforms").name_of(item=bone)

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Forgets the destination, which is in a scene which is gone.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.clear_destination()
