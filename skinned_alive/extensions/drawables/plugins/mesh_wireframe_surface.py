from typing import Any

import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class WireframeSurface(skinned_alive.viewport.Drawable):
    """
    Makes a mesh see-through apart from the edges of its polygons, including those at
    the back of it. The surface is still there for a click or a brush to land on.
    """
    identifier = "mesh.wireframe"
    label = "Wireframe"
    icon = resources.icon("surface_wireframe")
    order = 1.5
    slot = "mesh.surface"
    priority = 0
    default = False
    required_drawables = ["mesh"]

    # -- Lighter than the edges drawn over a surface, as these have only the
    # -- background behind them
    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.wireframe.colour",
            label="Wireframe Colour",
            default_value=[0.7, 0.72, 0.75, 1.0],
            ui_type="rgba",
        ),
        skinned_alive.preferences.Preference(
            preference_id="viewport.wireframe.thickness",
            label="Wireframe Thickness",
            default_value=1.5,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the lines, empty until the first update.

        Returns:
            The line world object.

        """
        self.edges = skinned_alive.viewport.objects.EdgesObject(
            colour=preferences.get_preference(preference_id="viewport.wireframe.colour"),
            thickness=preferences.get_preference(preference_id="viewport.wireframe.thickness"),
        )

        # -- Over the edges of mesh.polygon_edges, which are the same lines
        self.edges.world_object.render_order = skinned_alive.viewport.layers.EDGES + 1
        return [self.edges.world_object]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows every update of the mesh, the faces changing and the preferences.

        """
        mesh = self.drawable("mesh")
        self.watch(mesh.updated)
        self.watch(mesh.topology_changed, callback=self._on_topology_changed)
        self.watch(preferences.Preferences.changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Makes the mesh see-through, and moves the lines to its deformed positions.

        """
        material = self.edges.material
        material.color = preferences.get_preference(preference_id="viewport.wireframe.colour")
        material.thickness = preferences.get_preference(preference_id="viewport.wireframe.thickness")

        mesh = self.drawable("mesh")
        mesh.set_see_through()
        mesh_data = mesh.mesh_data()
        if mesh_data is None:
            return

        self.edges.set_mesh_data(
            mesh_data=mesh_data,
            world_matrix=mesh.world_matrix(),
            face_visibility=mesh.face_visibility(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Leaves the mesh without a surface, for whichever surface comes next.

        """
        mesh = self.drawable("mesh")
        if mesh is not None:
            mesh.clear_surface()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_topology_changed(self, *args: Any) -> None:
        """
        Forgets the edges, so they are worked out again from the new faces.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.edges.forget_edges()
