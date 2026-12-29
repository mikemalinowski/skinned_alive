from typing import Any

import numpy as np
import pygfx as gfx

import skinned_alive
from skinned_alive import preferences


# ----------------------------------------------------------------------------------------------------------------------
class MeshLockedVerticesDrawable(skinned_alive.Drawable):
    """
    Marks the locked vertices of a mesh, which are those no weight edit changes
    on at least one of its skins. Without this a brush would seem to be broken
    where it passes over them.

    The points are larger than those of mesh.vertices and drawn before them, so
    a locked vertex shows as a ring round its point. Whether it is selected can
    still be seen, and it can still be clicked.
    """
    identifier = "mesh.locked_vertices"
    required_drawables = ["mesh"]
    required_libraries = ["skinning"]

    # -- An overlay, so it goes with whatever else is drawn on the mesh
    slot = None
    default = True

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.locked_vertices.colour",
            label="Locked Vertex Colour",
            default_value=[0.29, 0.659, 1.0, 1.0],
            ui_type="rgba",
        ),
        skinned_alive.preferences.Preference(
            preference_id="viewport.locked_vertices.size",
            label="Locked Vertex Size",
            default_value=11.0,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def can_bind(cls, item: Any, viewport: Any) -> bool:
        """
        Only a mesh with a deformer stack can have a skin. The stack may still
        be empty, as that is what has to be watched for a skin to be added.

        Args:
            item: The item to check.
            viewport: The viewport which would draw it.

        Returns:
            True if the mesh has a deformer stack.

        """
        return bool(skinned_alive.viewport.queries.deformer_stacks_of(item=item))

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the points, hidden until there are locked vertices.

        Returns:
            The points world object.

        """
        self.material = gfx.PointsMaterial(
            size=preferences.get_preference(preference_id="viewport.locked_vertices.size"),
            color=preferences.get_preference(preference_id="viewport.locked_vertices.colour"),
            depth_compare="<=",
        )
        self.points = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), dtype=np.float32)),
            self.material,
        )
        self.points.visible = False

        # -- Just before the other points, so these are behind them
        self.points.render_order = skinned_alive.viewport.layers.POINT_MARKS
        return [self.points]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows the mesh moving, the locks of its skins, skins being added or
        removed, and the preferences.

        """
        item = self.item()
        self.watch(self.drawable("mesh").updated)
        self.watch(
            preferences.Preferences.changed,
            callback=self._on_preference_changed,
        )
        for skin in skinned_alive.library("skinning").evaluated_skins(mesh=item):
            self.watch(skin.locks_changed)

        # -- Another skin has locks of its own to follow
        for stack in skinned_alive.viewport.queries.deformer_stacks_of(item=item):
            self.watch(
                stack.trait("deformer_stack").changed,
                rebind=True,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Places a point on every locked vertex, at its deformed position.

        """
        mesh = self.drawable("mesh")
        mesh_data = mesh.mesh_data()
        if mesh_data is None:
            return

        locked = self.locked_vertices(vertex_count=len(mesh_data.positions))
        visibility = mesh.vertex_visibility()
        if visibility is not None:
            locked = locked[visibility[locked]]
        self.points.visible = len(locked) > 0
        if not self.points.visible:
            return

        positions = np.asarray(mesh_data.positions, dtype=np.float32)[locked]
        buffer = self.points.geometry.positions
        if buffer.nitems == len(positions):
            buffer.data[:] = positions
            buffer.update_full()
        else:
            self.points.geometry = gfx.Geometry(positions=positions)

        self.points.local.matrix = skinned_alive.viewport.conversion.to_gfx_matrix(matrix=mesh.world_matrix())

    # ------------------------------------------------------------------------------------------------------------------
    def locked_vertices(self, vertex_count: int) -> np.ndarray:
        """
        Finds the vertices which are locked on any skin of the mesh.

        Args:
            vertex_count: The number of vertices being drawn, as a lock can be
                left from when the mesh had more.

        Returns:
            The sorted ids of the locked vertices.

        """
        locked = np.zeros(vertex_count, dtype=bool)
        for skin in skinned_alive.library("skinning").evaluated_skins(mesh=self.item()):
            vertices = skin.locked_vertices()
            locked[vertices[vertices < vertex_count]] = True
        return np.flatnonzero(locked)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str, *args: Any) -> None:
        """
        Applies a change to the colour or size of the points.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.

        """
        if preference_id == "viewport.locked_vertices.colour":
            self.material.color = preferences.get_preference(preference_id=preference_id)

        elif preference_id == "viewport.locked_vertices.size":
            self.material.size = preferences.get_preference(preference_id=preference_id)
