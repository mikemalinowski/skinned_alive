from typing import Any

from Qt import QtWidgets

import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class PolygonEdgesDraw(skinned_alive.viewport.Drawable):
    """
    Draws the edges of the polygons of a mesh as they were built, so a quad
    shows four edges rather than the two triangles it is drawn with. It follows
    the deformed shape, and draws over whatever surface the mesh has, or on its
    own when the surface slot is empty.
    """
    identifier = "mesh.polygon_edges"
    slot = "mesh.edges"
    default = False
    order = 20

    # -- The display setting for how opaque the lines are, from 0 to 1
    opacity_key = "mesh.edges.opacity"

    required_drawables = ["mesh"]

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.edges.colour",
            label="Edge Colour",
            default_value=[0.04, 0.04, 0.05, 1.0],
            ui_type="rgba",
        ),
        skinned_alive.preferences.Preference(
            preference_id="viewport.edges.thickness",
            label="Edge Thickness",
            default_value=1.0,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def ui(cls, viewport: Any) -> QtWidgets.QWidget:
        """
        Builds the button which shows the edges of meshes, and sets their opacity.

        Args:
            viewport: The viewport to change.

        Returns:
            The button.

        """
        settings = viewport.display_settings
        button = library.OpacityButton(
            label="Wireframe over the surface",
            icon_path=resources.icon("wireframe"),
            colour=theme.VIEWPORT_CONTENT,
        )
        button.setProperty("skinned_alive_tooltip", "mesh_polygon_edges")
        button.setProperty("skinned_alive_colour", theme.VIEWPORT_CONTENT)
        button.switched.connect(
            lambda on: settings.set(key=cls.slot, value=cls.identifier if on else None),
        )
        button.value_changed.connect(
            lambda opacity: settings.set(key=cls.opacity_key, value=opacity),
        )
        button.follow(
            changed=settings.changed,
            get_state=lambda: (
                viewport.active_drawable(slot=cls.slot) == cls.identifier,
                settings.get(key=cls.opacity_key, default=1.0),
            ),
        )
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the line, empty until the first update.

        Returns:
            The line world object.

        """
        self.edges = skinned_alive.viewport.objects.EdgesObject(
            colour=preferences.get_preference(preference_id="viewport.edges.colour"),
            thickness=preferences.get_preference(preference_id="viewport.edges.thickness"),
        )
        self.line = self.edges.world_object
        self.material = self.edges.material
        return [self.line]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows every update of the mesh, the faces changing, the edge
        preferences and the display settings.

        """
        mesh = self.drawable("mesh")
        self.watch(mesh.updated)
        self.watch(mesh.topology_changed, callback=self._on_topology_changed)
        self.watch(preferences.Preferences.changed, callback=self._on_preference_changed)
        self.watch(self.viewport().display_settings.changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Moves the lines to the deformed positions of the mesh.

        """
        self.material.opacity = self.display_setting(key=self.opacity_key, default=1.0)

        mesh = self.drawable("mesh")
        mesh_data = mesh.mesh_data()
        if mesh_data is None:
            return

        self.edges.set_mesh_data(
            mesh_data=mesh_data,
            world_matrix=mesh.world_matrix(),
            face_visibility=mesh.face_visibility(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_topology_changed(self, *args: Any) -> None:
        """
        Forgets the edges, so they are worked out again from the new faces.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.edges.forget_edges()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str, *args: Any) -> None:
        """
        Applies a change to the colour or thickness of the edges.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.

        """
        if preference_id == "viewport.edges.colour":
            self.material.color = preferences.get_preference(preference_id=preference_id)

        elif preference_id == "viewport.edges.thickness":
            self.material.thickness = preferences.get_preference(preference_id=preference_id)
