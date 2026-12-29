"""
What the tools which work through the thickness of a mesh share: finding its two sides, and
the setting for how far through to look.
"""
from typing import Any

import numpy as np
from Qt import QtGui

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from .drawing import DepthLines
from .sides import Side, Sides, ThicknessError, ThicknessScan


# ----------------------------------------------------------------------------------------------------------------------
class ThicknessLibrary(skinned_alive.Library):
    """
    Finds the two sides of something thick, such as a sleeve and its lining. Everything is
    in world space at rest, so how the bones are posed makes no difference.

        library = skinned_alive.library("thickness")
        sides = library.sides(mesh, vertices)
        follow = sides.following(lead=sides.outer)
    """
    identifier = "thickness"
    required_libraries = ["skinning", "surface_sampling"]

    # -- How far through to look, as a number of times the usual thickness of what is
    # -- selected, so that it suits a mesh of any size
    DEPTH = "internal.thickness.depth"

    # -- Raised by sides, with what to tell the user
    Error = ThicknessError

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=DEPTH,
            label="Thickness Depth",
            default_value=2.0,
            ui_type="float",
        ),
    ]

    # -- Finding the sides
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def scan(mesh: Any, vertices: np.ndarray) -> ThicknessScan:
        """
        Looks through the selected part of a mesh, which can then be asked about any depth.

        Args:
            mesh: The mesh item.
            vertices: The selected vertex ids.

        Returns:
            The scan.

        """
        sampling = skinned_alive.library("surface_sampling")
        mesh_data = mesh.trait("mesh").get_mesh_data()
        counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
        positions = skinned_alive.library("skinning").rest_positions(mesh=mesh)
        vertices = np.asarray(vertices, dtype=np.int64)
        return ThicknessScan(
            positions=positions,
            triangles=sampling.triangles(mesh=mesh),
            triangle_faces=np.repeat(np.arange(len(counts)), np.maximum(counts - 2, 0)),
            mesh_data=mesh_data,
            vertices=vertices[(vertices >= 0) & (vertices < len(positions))],
            make_source=sampling.source,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def sides(self, mesh: Any, vertices: np.ndarray) -> Sides:
        """
        Divides the selected part of a mesh into its two sides, by the depth the user chose.

        Args:
            mesh: The mesh item.
            vertices: The selected vertex ids, on both sides.

        Returns:
            The sides. An Error is raised if there are not two, with what to tell the user.

        """
        scan = self.scan(mesh=mesh, vertices=vertices)
        return scan.sides(depth=self.depth() * scan.usual)

    # ------------------------------------------------------------------------------------------------------------------
    def depth(self) -> float:
        """
        Gives how far through to look.

        Returns:
            How many times the usual thickness it is.

        """
        return float(preferences.get_preference(preference_id=self.DEPTH))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def averaged_rows(side: Side, rows: np.ndarray) -> np.ndarray:
        """
        Averages the weights on a side with what is opposite.

        Args:
            side: The side.
            rows: The weights, one row per vertex of the mesh.

        Returns:
            One row per vertex of the side. One with nothing opposite keeps its own.

        """
        own = np.asarray(rows, dtype=np.float64)[side.vertices]
        others = side.opposite.blended(rows=rows)

        # -- One which has no weight must not halve the other
        is_used = side.has_opposite & (others.sum(axis=1) > 1e-6)
        has_own = own.sum(axis=1) > 1e-6
        result = own.copy()
        result[is_used & has_own] = (own + others)[is_used & has_own] * 0.5
        result[is_used & ~has_own] = others[is_used & ~has_own]
        return result

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def depth_setting(self, application: Any, colour: QtGui.QColor) -> library.NumberButton:
        """
        Makes the button for the depth. While it is dragged, every selected polygon shows
        how far through it looks and whether that reaches the other side.

        Args:
            application: The App.
            colour: The colour of the icon.

        Returns:
            The button.

        """
        button = library.number_setting(
            preference_id=self.DEPTH,
            label="Thickness Depth",
            colour=colour,
            min_value=0.1,
            max_value=10.0,
            icon_path=resources.icon("thickness_depth"),
            tool_tip=(
                "How far through to look for the other side, as a number of times\n"
                "the usual thickness. Drag it to see: green lines reach the other\n"
                "side, and orange ones find nothing, as they should on the rim"
            ),
            logarithmic=True,
            help_page="thickness_depth",
            reset_value=2.0,
            decimals=2,
        )
        lines = DepthLines()

        # -- The usual thickness at each line, which the number is multiplied by
        usual = np.zeros(0)

        def show(value: float) -> None:
            """
            Draws the lines.

            Args:
                value: The number.

            """
            nonlocal usual
            starts, directions, distances, usual = self._lines(application=application)
            lines.show(
                viewports=application.viewports(),
                starts=starts,
                directions=directions,
                distances=distances,
                depths=usual * value,
            )

        button.drag_started.connect(show)
        button.value_changed.connect(lambda value: lines.move(depths=usual * value))
        button.drag_finished.connect(lambda value: lines.hide())

        # -- It may be closed in the middle of a drag
        button.destroyed.connect(lambda *args: lines.hide())
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def _lines(self, application: Any) -> tuple[np.ndarray, ...]:
        """
        Works out the lines for the selected polygons, on the meshes as they are posed.

        Args:
            application: The App.

        Returns:
            Where each starts, which way it goes, how far the other side is, and the usual
            thickness of its mesh.

        """
        parts = [(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0))]
        for mesh, vertices in application.selection().get("vertices").items():
            scan = self.scan(mesh=mesh, vertices=vertices)
            matrix = mesh.trait("transform").world_matrix().raw()
            posed = np.asarray(mesh.trait("mesh").get_deformed_data().positions, dtype=np.float64)
            starts, normals, _ = scan.shape_of(positions=posed @ matrix[:3, :3].T + matrix[:3, 3])
            parts.append((starts, -normals, scan.distances, np.full(len(starts), scan.usual)))
        return tuple(
            np.concatenate(columns)
            for columns in zip(*parts)
        )
