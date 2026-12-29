from typing import Any

import pygfx as gfx
from Qt import QtWidgets

import skinned_alive.viewport
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class TransformDraw(skinned_alive.viewport.Drawable):
    """
    Draws anything with a transform as a small set of axes. This is the
    fallback for items which nothing more specific wants.
    """
    identifier = "transform"
    priority = 0
    required_traits = ["transform"]
    order = 50

    # -- The display settings for whether transforms are drawn, and how opaque
    # -- they are, from 0 to 1. TransformLinkDraw follows them too.
    visible_key = "transform.visible"
    opacity_key = "transform.opacity"

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def ui(cls, viewport: Any) -> QtWidgets.QWidget:
        """
        Builds the button which shows the transforms which are not bones, and sets their opacity.

        Args:
            viewport: The viewport to change.

        Returns:
            The button.

        """
        settings = viewport.display_settings
        button = library.OpacityButton(
            label="Transforms",
            icon_path=resources.icon("axes"),
            colour=theme.VIEWPORT_CONTENT,
        )
        button.setProperty("skinned_alive_tooltip", "viewport_transforms")
        button.setProperty("skinned_alive_colour", theme.VIEWPORT_CONTENT)
        button.switched.connect(
            lambda on: settings.set(key=cls.visible_key, value=on),
        )
        button.value_changed.connect(
            lambda opacity: settings.set(key=cls.opacity_key, value=opacity),
        )
        button.follow(
            changed=settings.changed,
            get_state=lambda: (
                settings.get(key=cls.visible_key, default=True),
                settings.get(key=cls.opacity_key, default=1.0),
            ),
        )
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def build(self):
        """
        Creates the axes.

        Returns:
            The axes world object.

        """
        self.axes = gfx.AxesHelper(size=0.25, thickness=2)

        # -- So a click on the axes finds the item
        self.axes.material.pick_write = True
        return [self.axes]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self):
        """
        Follows the item moving, and the display settings.

        """
        self.watch(self.item().trait("transform").world_changed)
        self.watch(self.viewport().display_settings.changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self):
        """
        Places the axes at the world matrix of the item, as opaque as the
        display settings say.

        """
        self.axes.visible = self.display_setting(key=self.visible_key, default=True)
        self.axes.material.opacity = self.display_setting(key=self.opacity_key, default=1.0)

        world_matrix = self.item().trait("transform").world_matrix()
        self.axes.local.matrix = skinned_alive.viewport.conversion.to_gfx_matrix(matrix=world_matrix)
