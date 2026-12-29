from typing import Any

import numpy
import pygfx
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class MeshVerticesDrawable(skinned_alive.Drawable):
    """
    Draws a small square at every vertex of a mesh. It follows the deformed shape of
    the mesh, and draws over whatever surface the mesh has, or on its own when
    the surface slot is empty. Vertices in the "vertices" selection are drawn
    in the selected colour.
    """
    identifier = "mesh.vertices"
    required_drawables = [
        "mesh",
    ]

    # -- We want this to be an overlay, so we specifically
    # -- leave the slot as none
    slot = None

    default = True
    order = 30

    # -- The display setting for how opaque the points are, from 0 to 1
    opacity_key = "mesh.vertices.opacity"

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.vertices.colour",
            label="Vertex Colour",
            default_value=[0.04, 0.04, 0.05, 1.0],
            ui_type="rgba",
        ),
        skinned_alive.preferences.Preference(
            preference_id="viewport.vertices.selected_colour",
            label="Selected Vertex Colour",
            default_value=[1.0, 1.0, 1.0, 1.0],
            ui_type="rgba",
        ),
        skinned_alive.preferences.Preference(
            preference_id="viewport.vertices.size",
            label="Vertex Size",
            default_value=3.0,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def ui(cls, viewport: Any) -> QtWidgets.QWidget:
        """
        Builds the button which shows the vertices of meshes, and sets their opacity.

        Args:
            viewport: The viewport to change.

        Returns:
            The button.

        """
        settings = viewport.display_settings
        button = library.OpacityButton(
            label="Vertices",
            icon_path=resources.icon("vertices"),
            colour=theme.VIEWPORT_CONTENT,
        )
        button.setProperty("skinned_alive_tooltip", "mesh_vertices")
        button.setProperty("skinned_alive_colour", theme.VIEWPORT_CONTENT)
        button.switched.connect(
            lambda on: settings.set(key=cls.identifier, value=on),
        )
        button.value_changed.connect(
            lambda opacity: settings.set(key=cls.opacity_key, value=opacity),
        )
        button.follow(
            changed=settings.changed,
            get_state=lambda: (
                settings.get(key=cls.identifier, default=cls.default),
                settings.get(key=cls.opacity_key, default=1.0),
            ),
        )
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the points, which hold a placeholder geometry until the first
        update.

        Returns:
            The points world object.

        """
        size = skinned_alive.preferences.get_preference(preference_id="viewport.vertices.size")

        # -- "<=" so that points lying exactly on the surface are not hidden by
        # -- it. pick_write lets a click on a point select its vertex. The
        # -- "vertex" colour mode reads a colour for each point from the
        # -- geometry, so selected vertices can be coloured differently.
        self.material = pygfx.PointsMarkerMaterial(
            marker="square",
            edge_width=0,
            size=size,
            depth_compare="<=",
            pick_write=True,
            color_mode="vertex",
        )

        # -- This object is kept for the life of the drawable, as only the
        # -- objects returned here are added to the scene. Updates change its
        # -- geometry rather than replacing it. The vertex colour mode needs a
        # -- colour for every position from the very first frame.
        self.vertex_points = pygfx.Points(
            pygfx.Geometry(
                positions=numpy.zeros(
                    (2, 3),
                    dtype=numpy.float32,
                ),
                colors=numpy.ones(
                    (2, 4),
                    dtype=numpy.float32,
                ),
            ),
            self.material,
        )
        self.vertex_points.render_order = skinned_alive.viewport.layers.POINTS

        # -- The vertex each point is, as hidden vertices have none
        self._point_vertices = numpy.zeros(0, dtype=numpy.int64)

        return [
            self.vertex_points,
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows every update of the mesh, changes to the vertex preferences,
        the display settings and changes to the selection.

        """
        mesh = self.drawable("mesh")
        self.watch(signal=mesh.updated)
        self.watch(
            signal=skinned_alive.Preferences.changed,
            callback=self.on_preference_changed,
        )
        self.watch(signal=self.viewport().display_settings.changed)

        # -- Any selection change marks this dirty, and update() reads the
        # -- "vertices" selection again. Changes to other selection types,
        # -- such as bones, cause an update which gives the same colours.
        self.watch(signal=self.item().scene().selection().changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Moves the points to the deformed vertex positions of the mesh, and
        colours them by whether they are selected.

        """
        self.material.opacity = self.display_setting(key=self.opacity_key, default=1.0)

        mesh = self.drawable("mesh")
        mesh_data = mesh.mesh_data()

        if mesh_data is None:
            return

        # -- pygfx wants the positions as float32, one row per vertex
        vertex_positions = numpy.asarray(
            mesh_data.positions,
            dtype=numpy.float32,
        ).reshape(-1, 3)
        vertex_count = len(vertex_positions)
        visibility = mesh.vertex_visibility()
        self._point_vertices = (
            numpy.arange(vertex_count)
            if visibility is None
            else numpy.flatnonzero(visibility)
        )
        point_count = len(self._point_vertices)

        # -- Show the points only when there is something to draw, so stale
        # -- positions are not left on screen
        self.vertex_points.visible = point_count > 0
        if not self.vertex_points.visible:
            return

        point_positions = vertex_positions[self._point_vertices]
        point_colours = self._vertex_colours(vertex_count=vertex_count)[self._point_vertices]

        geometry = self.vertex_points.geometry
        if geometry.positions.nitems == point_count:
            # -- Our point count has not changed, so we can update
            # -- the arrays in place.
            geometry.positions.data[:] = point_positions
            geometry.positions.update_full()

            geometry.colors.data[:] = point_colours
            geometry.colors.update_full()

        else:
            # -- Our point count has changed, so create a new geometry
            # -- object, with a colour for every position
            self.vertex_points.geometry = pygfx.Geometry(
                positions=point_positions,
                colors=point_colours,
            )

        # -- The positions are in mesh space, so place the points in
        # -- world space with the matrix the mesh was drawn with
        self.vertex_points.local.matrix = skinned_alive.viewport.conversion.to_gfx_matrix(
            matrix=mesh.world_matrix(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_from_pick(self, pick_info: dict) -> int | None:
        """
        Gives the mesh vertex whose point was picked.

        Args:
            pick_info: What pygfx's get_pick_info gave for a pick on the points.

        Returns:
            The vertex id, or None if the pick does not say which point it was.

        """
        point = pick_info.get("vertex_index")
        if point is None or point >= len(self._point_vertices):
            return None
        return int(self._point_vertices[point])

    # ------------------------------------------------------------------------------------------------------------------
    def on_preference_changed(self, preference_id: str, *args: Any, **kwargs: Any) -> None:
        """
        Applies a change to the size of the points. The colours need nothing
        here: the watch marks this drawable dirty, and update() reads the
        colour preferences again.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.
            **kwargs: Anything else the signal passes, which is not used.

        """
        if preference_id != "viewport.vertices.size":
            return

        self.material.size = skinned_alive.preferences.get_preference(preference_id=preference_id)

    # ------------------------------------------------------------------------------------------------------------------
    def _vertex_colours(self, vertex_count: int) -> numpy.ndarray:
        """
        Works out the colour of every point: the vertex colour, or the
        selected colour for vertices in the "vertices" selection.

        Args:
            vertex_count: The number of vertices being drawn.

        Returns:
            A (vertex_count, 4) float32 array of RGBA colours.

        """
        # -- pygfx.Color accepts anything a preference might hold, such as a
        # -- list of three or four values or a hex string, and gives RGBA
        colour = pygfx.Color(skinned_alive.preferences.get_preference(preference_id="viewport.vertices.colour"))
        selected_colour = pygfx.Color(
            skinned_alive.preferences.get_preference(preference_id="viewport.vertices.selected_colour"),
        )

        # -- Start with every point in the vertex colour
        vertex_colours = numpy.empty(
            (vertex_count, 4),
            dtype=numpy.float32,
        )
        vertex_colours[:] = colour.rgba

        # -- The selection holds an array of vertex ids for each mesh with
        # -- any selected, and leaves out meshes with none
        vertex_selection = self.item().scene().selection().get(type_identifier="vertices")
        selected_vertex_ids = vertex_selection.get(self.item())
        if selected_vertex_ids is None:
            return vertex_colours

        # -- The selection only gives ids the mesh has, but the deformed data
        # -- drawn here could have fewer vertices, so keep to what is drawn
        selected_vertex_ids = selected_vertex_ids[selected_vertex_ids < vertex_count]
        vertex_colours[selected_vertex_ids] = selected_colour.rgba

        return vertex_colours
