import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class ShadedSurface(skinned_alive.viewport.Drawable):
    """
    Colours a mesh in one plain colour, lit by the scene. This is the surface a
    mesh has unless the display settings ask for another, as it is the only
    default in the "mesh.surface" slot. See mesh.shaded_textured for its textures.
    """
    identifier = "mesh.shaded"
    label = "Shaded Untextured"
    icon = resources.icon("surface_shaded")
    order = 0
    slot = "mesh.surface"
    priority = 0
    default = True
    required_drawables = ["mesh"]

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.mesh.colour",
            label="Mesh Colour",
            default_value=[0.604, 0.604, 0.604, 1.0],
            ui_type="rgba",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows the preferences changing, which reads the colour again.

        """
        self.watch(preferences.Preferences.changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Colours the mesh.

        """
        colour = preferences.get_preference(preference_id="viewport.mesh.colour")
        self.drawable("mesh").set_uniform_colour(colour=colour)

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Leaves the mesh without a surface, for whichever surface comes next.

        """
        mesh = self.drawable("mesh")
        if mesh is not None:
            mesh.clear_surface()
