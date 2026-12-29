"""
Locks the selected vertices, so that nothing which edits weights changes them.

The locks are held by the skins, which leave locked vertices out of every edit.
This only sets them. The mesh.locked_vertices drawable shows them.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class VertexLocksTool(skinned_alive.Tool):
    """
    Locks and unlocks vertices, on every skin the selection touches.
    """
    identifier = "vertex_locks"
    required_libraries = ["skinning"]
    label = "Vertex Locks"
    expose_to_domains = ["skinning"]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Registers what the user can choose keys for.

        Args:
            application: The App.

        """
        super().__init__(application)
        # -- With no keys until the user chooses some
        for identifier, function, label in (
            ("tool.vertex_locks.lock_selected", self.lock_selected, "Lock Selected"),
            ("tool.vertex_locks.unlock_selected", self.unlock_selected, "Unlock Selected"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=identifier,
                callable_object=function,
                label=label,
            )

    # -- Operations
    # ------------------------------------------------------------------------------------------------------------------
    def lock_selected(self) -> None:
        """
        Locks the selected vertices, along with any locked already.

        """
        with skinned_alive.undo_chunk("Lock vertices"):
            self._set_selected_locked(locked=True)

    # ------------------------------------------------------------------------------------------------------------------
    def unlock_selected(self) -> None:
        """
        Unlocks the selected vertices, and leaves the others as they are.

        """
        with skinned_alive.undo_chunk("Unlock vertices"):
            self._set_selected_locked(locked=False)

    # ------------------------------------------------------------------------------------------------------------------
    def unlock_all(self) -> None:
        """
        Unlocks every vertex of every skin in the scene, whatever is selected.

        """
        with skinned_alive.undo_chunk("Unlock all vertices"):
            for skin in self._skins():
                skin.set_vertices_locked(
                    vertices=skin.locked_vertices(),
                    locked=False,
                )

    # ------------------------------------------------------------------------------------------------------------------
    def select_locked(self) -> None:
        """
        Selects the locked vertices of every skin in the scene, in place of the
        vertices selected now. With none locked, no vertices are selected.

        """
        locked_by_mesh = {}
        for skin in self._skins():
            mesh = skin.item().trait("deformer").mesh()
            vertices = skin.locked_vertices()
            if mesh is None or not len(vertices):
                continue

            # -- A mesh can have more than one skin
            locked_by_mesh[mesh] = np.union1d(locked_by_mesh.get(mesh, vertices), vertices)

        self.application().selection().select(
            type_identifier="vertices",
            entries=locked_by_mesh,
        )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool, with a button for each operation.

        Args:
            domain: The domain it is shown in, whose colour it takes, or None
                for the main domain of the tool.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Locks", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "vertex_locks")
        for label, tool_tip, icon, operation, shortcut_identifier in (
            (
                "Lock Selected",
                "Leave the selected vertices out of every weight edit",
                "lock",
                self.lock_selected,
                "tool.vertex_locks.lock_selected",
            ),
            (
                "Unlock Selected",
                "Let the selected vertices be edited again",
                "unlock",
                self.unlock_selected,
                "tool.vertex_locks.unlock_selected",
            ),
            ("Unlock All", "Unlock every vertex in the scene", "unlock_all", self.unlock_all, None),
            ("Select Locked", "Select every locked vertex in the scene", "select_locked", self.select_locked, None),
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
    def _set_selected_locked(self, locked: bool) -> None:
        """
        Locks or unlocks the selected vertices.

        Args:
            locked: True to lock them, False to unlock them.

        """
        found = skinned_alive.library("skinning").skins_in_selection(selection=self.application().selection())
        for skin, vertices in found:
            skin.set_vertices_locked(
                vertices=vertices,
                locked=locked,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _skins(self) -> list:
        """
        Gives every skin in the scene.

        Returns:
            The skin traits.

        """
        return [
            item.trait("skin")
            for item in self.application().scene().all_with_trait("skin")
        ]
