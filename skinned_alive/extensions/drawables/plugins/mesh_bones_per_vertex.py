from typing import Any

import numpy as np
import pygfx as gfx
from Qt import QtWidgets

import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- How large the squares are, as a multiple of the size of the vertices
SIZE_RATIO = 1.5


# ----------------------------------------------------------------------------------------------------------------------
class BonesPerVertexDraw(skinned_alive.viewport.Drawable):
    """
    Marks the vertices of a skinned mesh which are moved by more bones than the
    skin.influences.max preference allows, each with a square a little larger than
    those of mesh.vertices. Only the first skin of the mesh is checked.
    """
    identifier = "mesh.bones_per_vertex"
    slot = "mesh.vertex_marks"
    default = False

    # -- Its button comes after that of mesh.vertices
    order = 31

    required_drawables = ["mesh"]
    required_libraries = ["skinning"]

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.influences.colour",
            label="Over Maximum Colour",
            default_value=[1.0, 0.231, 0.188, 1.0],
            ui_type="rgba",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def can_bind(cls, item: Any, viewport: Any) -> bool:
        """
        Only a mesh with a skin has influences to count.

        Args:
            item: The item to check.
            viewport: The viewport which would draw it.

        Returns:
            True if a skin deforms the item.

        """
        return bool(skinned_alive.library("skinning").evaluated_skins(mesh=item))

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def ui(cls, viewport: Any) -> QtWidgets.QWidget:
        """
        Builds the button which marks the vertices over the influence limit.

        Args:
            viewport: The viewport to change.

        Returns:
            The button.

        """
        settings = viewport.display_settings

        def is_shown() -> bool:
            """
            Says whether they are marked.

            Returns:
                True if they are.

            """
            return viewport.active_drawable(slot=cls.slot) == cls.identifier

        button = library.ColourButton(
            label="Vertices over the bone limit",
            icon_path=resources.icon("vertices_over_limit"),
            colour=theme.VIEWPORT_CONTENT,
            tool_tip="Marks the vertices which more bones move than the bone limit allows",
        )
        button.setFixedSize(26, 26)
        button.setProperty("skinned_alive_tooltip", "mesh_bones_per_vertex")
        button.setProperty("skinned_alive_colour", theme.VIEWPORT_CONTENT)
        button.clicked.connect(
            lambda *args: settings.set(key=cls.slot, value=None if is_shown() else cls.identifier),
        )
        button.follow(
            is_active=is_shown,
            changed=settings.changed,
        )
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the points, empty until the first update.

        Returns:
            The points world objects.

        """
        self.material = gfx.PointsMarkerMaterial(
            marker="square",
            edge_width=0,
            size=self._size(),
            color=preferences.get_preference(preference_id="viewport.influences.colour"),
            depth_compare="<=",
        )

        # -- They go over the vertices, apart from those which are selected. These go
        # -- under, so that the selected colour still shows, with red round it.
        self.points = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), dtype=np.float32)),
            self.material,
        )
        self.points.render_order = skinned_alive.viewport.layers.POINTS + 1
        self.selected_points = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), dtype=np.float32)),
            self.material,
        )
        self.selected_points.render_order = skinned_alive.viewport.layers.POINTS - 1

        # -- Which vertices are over the limit, worked out again when the
        # -- weights, the faces or the limit change
        self._flagged: np.ndarray | None = None
        return [self.points, self.selected_points]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows the mesh moving, its faces, the weights of its skin, skins
        being added or removed, the selection and the preferences.

        """
        item = self.item()
        mesh = self.drawable("mesh")
        self.watch(mesh.updated)
        self.watch(mesh.topology_changed, callback=self._forget_flagged)
        self.watch(preferences.Preferences.changed, callback=self._on_preference_changed)
        self.watch(item.scene().selection().changed)

        for skin in skinned_alive.library("skinning").evaluated_skins(mesh=item):
            self.watch(skin.changed, callback=self._forget_flagged)

        # -- Without a skin this drawable can no longer be used
        for stack in skinned_alive.viewport.queries.deformer_stacks_of(item=item):
            self.watch(stack.trait("deformer_stack").changed, rebind=True)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Places a square on every vertex with too many influences, at its
        deformed position.

        """
        mesh = self.drawable("mesh")
        mesh_data = mesh.mesh_data()
        if mesh_data is None:
            return

        if self._flagged is None:
            self._flagged = self.flagged_vertices(vertex_count=len(mesh_data.positions))

        flagged = self._flagged
        visibility = mesh.vertex_visibility()
        if visibility is not None:
            flagged = flagged[visibility[flagged]]

        # -- The selection leaves out meshes with no vertices selected
        selected = self.item().scene().selection().get(type_identifier="vertices").get(self.item())
        is_selected = np.isin(flagged, selected if selected is not None else [])
        positions = np.asarray(mesh_data.positions, dtype=np.float32)
        matrix = skinned_alive.viewport.conversion.to_gfx_matrix(matrix=mesh.world_matrix())
        for points, vertices in (
            (self.points, flagged[~is_selected]),
            (self.selected_points, flagged[is_selected]),
        ):
            self._place(points=points, positions=positions[vertices])
            points.local.matrix = matrix

    # ------------------------------------------------------------------------------------------------------------------
    def flagged_vertices(self, vertex_count: int) -> np.ndarray:
        """
        Finds the vertices moved by more bones than the influence limit allows, with
        every layer of the skin combined.

        Args:
            vertex_count: The number of vertices the mesh has, as the skin may
                not have caught up with a change to the mesh.

        Returns:
            The ids of the flagged vertices.

        """
        skins = skinned_alive.library("skinning").evaluated_skins(mesh=self.item())
        if not skins:
            return np.zeros(0, dtype=np.int64)

        flagged = skins[0].vertices_over_influence_limit(resolved=True)
        return flagged[flagged < vertex_count]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _size() -> float:
        """
        Works out how large the squares are.

        Returns:
            The size, in pixels.

        """
        return SIZE_RATIO * preferences.get_preference(preference_id="viewport.vertices.size")

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _place(points: gfx.Points, positions: np.ndarray) -> None:
        """
        Moves some points, or hides them when there are none.

        Args:
            points: The points.
            positions: The position of each, as float32.

        """
        points.visible = len(positions) > 0
        if not points.visible:
            return

        buffer = points.geometry.positions
        if buffer.nitems == len(positions):
            buffer.data[:] = positions
            buffer.update_full()
        else:
            points.geometry = gfx.Geometry(positions=positions)

    # ------------------------------------------------------------------------------------------------------------------
    def _forget_flagged(self, *args: Any) -> None:
        """
        Forgets which vertices are flagged, so they are found again.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._flagged = None

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str, *args: Any) -> None:
        """
        Applies a change to the limit, the colour or the size of the vertices.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.

        """
        if preference_id == "skin.influences.max":
            self._forget_flagged()

        elif preference_id == "viewport.influences.colour":
            self.material.color = preferences.get_preference(preference_id=preference_id)

        elif preference_id == "viewport.vertices.size":
            self.material.size = self._size()
