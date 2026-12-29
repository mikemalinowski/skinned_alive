from typing import Any

import pygfx

import skinned_alive
import skinned_alive.viewport
from skinned_alive import constants
from skinned_alive import preferences


# ----------------------------------------------------------------------------------------------------------------------
class LabelDraw(skinned_alive.Drawable):
    """
    Draws the name of anything with a transform, as text at its position
    which is drawn over everything else.
    """

    identifier = "label_draw"
    priority = 100000

    # -- An overlay, drawn as well as whatever else draws the item
    slot = None

    required_traits = ["transform"]

    # -- Registered when the plugin loads, so these defaults are the only ones.
    # -- Read them with preferences.get_preference.
    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.label.size",
            label="Label Size",
            default_value=0.1,
            ui_type="float",
        ),
        skinned_alive.preferences.Preference(
            preference_id="viewport.label.color",
            label="Label Colour",
            default_value=[1.0, 1.0, 1.0, 0.5],
            ui_type="rgba",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the text object, sized and coloured from the preferences.

        Returns:
            The text object.

        """
        self.material = pygfx.TextMaterial(
            color=preferences.get_preference(preference_id="viewport.label.color"),  # -- alpha gives the transparency
            outline_color=(0, 0, 0, 0.6),    # -- optional: keeps it readable over light surfaces
            outline_thickness=0.2,
            depth_test=False,                # -- ignore anything in front of it
            render_queue=4000,               # -- pygfx's overlay queue, drawn after everything else
        )

        self.text_object = pygfx.Text(
            text=self.item().name(),
            font_size=preferences.get_preference(preference_id="viewport.label.size"),
            screen_space=False,
            material=self.material,
        )

        self.text_object.render_order = skinned_alive.viewport.layers.ANNOTATION
        return [self.text_object]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self):
        """
        Follows the item moving, being renamed, and the label preferences
        changing.

        """
        self.watch(self.item().trait("transform").world_changed)
        self.watch(self.item().trait(constants.DEFAULT_TRAIT).name_changed, callback=self._on_rename)
        self.watch(preferences.Preferences.changed, callback=self._on_preference_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self):
        """
        Moves the label to the item, without its rotation or scale.

        """
        world_matrix = self.item().world_matrix()
        self.text_object.local.matrix = skinned_alive.viewport.conversion.to_gfx_translation_matrix(matrix=world_matrix)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_rename(self, *args):
        """
        Shows the new name of the item.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.text_object.set_text(self.item().name())

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id):
        """
        Applies a change to one of the label preferences.

        Args:
            preference_id: The id of the preference which changed.

        """
        if preference_id == "viewport.label.size":
            self.text_object.font_size = preferences.get_preference(preference_id=preference_id)

        elif preference_id == "viewport.label.color":
            self.material.color = preferences.get_preference(preference_id=preference_id)
