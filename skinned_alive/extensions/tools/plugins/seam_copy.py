"""
Gives the weights of the selected vertices to the vertices of other meshes which are
in the same place, such as where a glove meets a sleeve, so that no gap opens.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets
from scipy.spatial import cKDTree

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

TOLERANCE = "internal.seam_copy.tolerance"


# ----------------------------------------------------------------------------------------------------------------------
class SeamCopyTool(skinned_alive.Tool):
    """
    Copies weights over the seams between meshes, by where vertices are at rest.
    """
    identifier = "seam_copy"
    required_libraries = ["skinning"]
    label = "Seam Copy"
    expose_to_domains = ["skinning"]
    order = 20

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=TOLERANCE,
            label="Seam Tolerance",
            default_value=0.001,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def copy_seam(self, *args: Any) -> None:
        """
        Gives every vertex of the other visible meshes which is within the
        tolerance of a selected vertex the weights of the nearest one.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        sources = self._sources()
        if not sources:
            self.send_message(
                text="Select the skinned vertices on one side of the seam",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        # -- Everything is worked out before anything is written, as two selected
        # -- meshes each take the weights of the other
        tolerance = float(preferences.get_preference(preference_id=TOLERANCE))
        edits = [
            (skin, *match)
            for mesh, skins in skinning.visible_skins(scene=self.application().scene())
            if (match := self._match(mesh=mesh, sources=sources, tolerance=tolerance)) is not None
            for skin in skins
        ]
        if not edits:
            self.send_message(
                text=f"No vertices of another visible skinned mesh are within {tolerance:g} of the selection",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        count, held_back = 0, 0
        with skinned_alive.undo_chunk("Copy seam weights"):
            for skin, vertices, bones, rows in edits:
                count += len(vertices)
                held_back += len(
                    skinning.write_rows(
                        skin=skin,
                        vertices=vertices,
                        bones=bones,
                        rows=rows,
                    ),
                )

        self.send_message(
            **skinning.edit_message(
                text=f"Matched {count:,} {'vertex' if count == 1 else 'vertices'} across the seam",
                held_back=held_back,
            ),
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
        container = library.tool_container(label="Seam", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "seam_copy")
        button = library.ColourButton(
            label="Copy Seam",
            colour=colour,
            icon_path=resources.icon("seam_copy"),
            tool_tip="Give the weights of the selected vertices to those of other\nmeshes which are in the same place",
        )
        button.setProperty("skinned_alive_tooltip", "seam_copy")
        button.clicked.connect(self.copy_seam)
        container.add_widget(button, label="Copy Seam")
        container.add_widget(
            library.number_setting(
                preference_id=TOLERANCE,
                label="Tolerance",
                colour=colour,
                min_value=0.00001,
                max_value=10.0,
                icon_path=resources.icon("tolerance"),
                tool_tip="How far apart two vertices of a seam can be",
                logarithmic=True,
                help_page="seam_copy_tolerance",
            ),
            label="Tolerance",
        )
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _sources(self) -> dict:
        """
        Reads the positions and the weights of the selected vertices.

        Returns:
            {mesh item: (positions at rest, bones, weights)}. The first skin
            stands for a mesh which has more than one.

        """
        skinning = skinned_alive.library("skinning")
        sources = {}
        for skin, vertices in skinning.skins_in_selection(selection=self.application().selection()):
            mesh = skin.item().trait("deformer").mesh()
            if mesh in sources:
                continue

            # -- A vertex with no weights has none to give
            bones, rows = skinning.resolved_rows(skin=skin, vertices=vertices)
            has_weights = rows.any(axis=1)
            if has_weights.any():
                positions = skinning.rest_positions(mesh=mesh)[vertices[has_weights]]
                sources[mesh] = (positions, bones, rows[has_weights])
        return sources

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _match(mesh: Any, sources: dict, tolerance: float) -> tuple | None:
        """
        Finds the vertices of a mesh which are on the seam, and their weights.

        Args:
            mesh: The mesh item. Its own selected vertices are not used.
            sources: What _sources gave.
            tolerance: How far a vertex can be from a source.

        Returns:
            The vertex ids, the bones and the weights, or None if there are none.

        """
        others = [
            source
            for source_mesh, source in sources.items()
            if source_mesh is not mesh
        ]
        positions = skinned_alive.library("skinning").rest_positions(mesh=mesh)
        if not others or not len(positions):
            return None

        # -- One just past the tolerance is found too, as the bound itself is not
        source_positions = [
            source[0]
            for source in others
        ]
        distances, nearest = cKDTree(np.concatenate(source_positions)).query(
            positions,
            distance_upper_bound=np.nextafter(tolerance, np.inf),
        )
        vertices = np.flatnonzero(distances <= tolerance)
        if not len(vertices):
            return None

        # -- The meshes may have different bones, so give the rows a column for each
        bones = list(
            dict.fromkeys(
                bone
                for source in others
                for bone in source[1]
            ),
        )
        columns = {
            bone: column
            for column, bone in enumerate(bones)
        }
        rows = []
        for _, source_bones, source_rows in others:
            widened = np.zeros((len(source_rows), len(bones)), dtype=np.float32)
            source_columns = [
                columns[bone]
                for bone in source_bones
            ]
            widened[:, source_columns] = source_rows
            rows.append(widened)
        return vertices, bones, np.concatenate(rows)[nearest[vertices]]
