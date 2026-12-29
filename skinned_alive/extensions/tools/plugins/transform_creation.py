"""
Creates and deletes plain transforms, which are guides and markers with no weight.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class TransformCreationTool(skinned_alive.Tool):
    """
    Adds a transform at the middle of the selection, and deletes selected ones without
    moving what is below them.
    """
    identifier = "transform_creation"
    required_libraries = ["transforms", "skinning"]
    label = "Transform Creation"
    expose_to_domains = ["creation"]
    order = 10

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
            identifier="tool.transform_creation.create",
            callable_object=self.create,
            label="Create Transform",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def create(self, *args: Any) -> None:
        """
        Adds a transform at the middle of the selection, or of the world with nothing
        selected. It has no parent, and becomes the selected item.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        scene = self.application().scene()
        middle = self._middle()
        with skinned_alive.undo_chunk("Create transform"):
            item = scene.add_item("transform")
            item.set_name(name=transforms.free_name(scene=scene, name="transform", digits=2))
            item.set_position(
                position=middle,
                layer_name=item.trait("transform").base_layer,
            )
            self.application().selection().select_items(items=[item])
        self.send_message(
            text=f"Created {item.name()}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def delete(self, *args: Any) -> None:
        """
        Deletes the selected plain transforms. Bones and meshes are left alone, and
        what is below them goes to their parent and stays where it shows.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        selected = transforms.selected_items(selection=self.application().selection())
        plain = [
            item
            for item in selected
            if transforms.is_plain(item=item) and item.deletion_lock_reason() is None
        ]
        if not plain:
            self.send_message(
                text="Select the plain transforms to delete",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        names = transforms.names_text(items=plain)
        with skinned_alive.undo_chunk("Delete transforms"):
            for item in plain:
                transforms.delete_keeping_children(item=item)

        others = len(selected) - len(plain)
        self.send_message(
            text=f"Deleted {names}, leaving {others} which are not plain transforms" if others else f"Deleted {names}",
            kind=skinned_alive.MessageKind.PARTIAL if others else skinned_alive.MessageKind.SUCCESS,
        )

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
        container = library.tool_container(label="Transform", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "transform_creation")
        for label, icon, tool_tip, operation, shortcut_identifier in (
            (
                "Create Transform",
                "transform_create",
                "Add a transform at the middle of the selection",
                self.create,
                "tool.transform_creation.create",
            ),
            (
                "Delete Transforms",
                "transform_delete",
                "Delete the selected plain transforms. What is below them stays",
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

    # ------------------------------------------------------------------------------------------------------------------
    def _middle(self) -> np.ndarray:
        """
        Gives the middle of the selection. Every selected item counts as one point
        and all of the vertices as another, so that many vertices do not outweigh a
        joint.

        Returns:
            The world position.

        """
        transforms = skinned_alive.library("transforms")
        selection = self.application().selection()
        points = [
            item.trait("transform").world_matrix().raw()[:3, 3]
            for item in transforms.selected_items(selection=selection)
        ]
        vertices = selection.get("vertices")
        if vertices:
            points.append(transforms.vertex_middle(vertices=vertices))
        return np.mean(points, axis=0) if points else np.zeros(3)
