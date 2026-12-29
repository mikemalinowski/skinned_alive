"""
Adds a bone in the bind pose, ready to paint, or deletes one without losing its weight.
"""
from typing import Any

from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class BoneCreationTool(skinned_alive.Tool):
    """
    Creates a bone below the active item, and deletes the active bone.
    """
    identifier = "bone_creation"
    required_libraries = ["transforms", "skinning"]
    label = "Bone Creation"
    expose_to_domains = ["creation"]
    order = 20

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Registers what the user can choose keys for.

        Args:
            application: The App.

        """
        super().__init__(application)
        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.bone_creation.create",
            callable_object=self.create_with_prompt,
            label="Create Bone",
        )

    # -- Creating
    # ------------------------------------------------------------------------------------------------------------------
    def create_with_prompt(self, *args: Any) -> None:
        """
        Asks for a name, and then creates a bone.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        scene = self.application().scene()
        dialog = library.NameDialog(
            title="Create Bone",
            name=self.offered_name(),
            problem_of=lambda name: transforms.name_problem(scene=scene, name=name),
        )
        if dialog.exec():
            self.create(name=dialog.name())
        dialog.deleteLater()

    # ------------------------------------------------------------------------------------------------------------------
    def offered_name(self) -> str:
        """
        Gives a name for the next bone.

        Returns:
            Such as "hand_l_child01", or "bone01" for one with no parent.

        """
        transforms = skinned_alive.library("transforms")
        parent = self._active_item()
        prefix = "bone"
        if parent is not None and parent.name():
            prefix = f"{transforms.allowed_name(name=parent.name())}_child"
        return transforms.free_name(
            scene=self.application().scene(),
            name=prefix,
            digits=2,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def create(self, name: str) -> Any:
        """
        Adds a bone at rest, below the active item. It goes to the middle of the
        selected vertices, or else to the joint of its parent. Every skin can use it at
        once, and as it has no weight no mesh changes.

        Args:
            name: Its name.

        Returns:
            The bone, or None if it was refused.

        """
        transforms = skinned_alive.library("transforms")
        scene = self.application().scene()
        parent = self._active_item()
        vertices = self.application().selection().get("vertices")
        problem = transforms.name_problem(scene=scene, name=name)
        if not problem and parent is not None and parent.trait("hierarchical").are_children_locked():
            problem = f"Nothing can go below {transforms.name_of(item=parent)}"
        if problem:
            self._refuse(text=problem)
            return None

        with skinned_alive.undo_chunk("Create bone"):
            bind_pose = transforms.bind_pose(scene=scene)
            problem, _ = bind_pose.enter()
            if problem:
                self._refuse(text=problem)
                return None

            bone = scene.add_item("bone")
            bone.set_name(name=name)
            if parent is not None:
                bone.set_parent(
                    parent=parent,
                    retain_worldspace_transform=False,
                )
            if vertices:
                transforms.set_rest_position(
                    item=bone,
                    position=transforms.vertex_middle(vertices=vertices),
                )

            for item in scene.all_with_trait("skin"):
                if item.trait("deformer").mesh() is not None:
                    item.trait("skin").add_bone(bone=bone)
            self.application().selection().select_items(items=[bone])
            bind_pose.leave()

        self.send_message(text=f"Created {name}", kind=skinned_alive.MessageKind.SUCCESS)
        return bone

    # -- Deleting
    # ------------------------------------------------------------------------------------------------------------------
    def delete(self, *args: Any) -> None:
        """
        Deletes the active bone. Its weight goes to the nearest bone above it on every
        layer of every skin, and what is below it to its parent, where it stays as it
        shows.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        skinning = skinned_alive.library("skinning")
        bone = self._active_item()
        if bone is None or not bone.has_trait("bone"):
            self._refuse(text="Select the bone to delete")
            return

        receiver = bone.parent()
        while receiver is not None and not receiver.has_trait("bone"):
            receiver = receiver.parent()
        problem = bone.deletion_lock_reason() or skinning.weight_move_problem(bone=bone, receiver=receiver)
        if problem:
            self._refuse(text=problem)
            return

        name, parent, children = transforms.name_of(item=bone), bone.parent(), list(bone.children())
        rest_matrices = {
            child: child.trait("transform").base_world_matrix()
            for child in children
            if child.has_trait("transform")
        }
        with skinned_alive.undo_chunk("Delete bone"):
            if receiver is not None:
                skinning.move_weight(bone=bone, receiver=receiver)
            transforms.delete_keeping_children(item=bone)
            self.application().selection().select_items(items=[parent] if parent is not None else [])

        # -- A child of a posed bone keeps where it shows, so its rest pose changes
        has_new_rest = any(
            not child.trait("transform").base_world_matrix().is_close(matrix, tolerance=1e-5)
            for child, matrix in rest_matrices.items()
        )
        text = f"Deleted {name}"
        if has_new_rest:
            text = f"{text}, and what was below it is at rest where it was posed"
        self.send_message(
            text=text,
            kind=skinned_alive.MessageKind.PARTIAL if has_new_rest else skinned_alive.MessageKind.SUCCESS,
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
        container = library.tool_container(label="Bone", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "bone_creation")
        for label, icon, tool_tip, operation, shortcut_identifier in (
            (
                "Create Bone",
                "bone_create",
                "Add a bone below the active item, in the middle of the selected\n"
                "vertices if there are any, as they are in the bind pose",
                self.create_with_prompt,
                "tool.bone_creation.create",
            ),
            (
                "Delete Bone",
                "bone_delete",
                "Delete the active bone. The nearest bone above it takes its weight",
                self.delete,
                None,
            ),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(operation)
            if shortcut_identifier is not None:
                button.follow_shortcut(
                    shortcuts=self.application().shortcuts,
                    identifier=shortcut_identifier,
                )
            container.add_widget(button, label=label)
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _active_item(self) -> Any:
        """
        Gives the last selected item with a transform.

        Returns:
            The item, or None.

        """
        items = skinned_alive.library("transforms").selected_items(selection=self.application().selection())
        return items[-1] if items else None

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)
