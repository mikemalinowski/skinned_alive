import logging
from typing import Any

import numpy as np
import pygfx as gfx
from Qt import QtWidgets

import skinned_alive.viewport
from skinned_alive import constants
from skinned_alive import preferences

from .draw_style import FALLBACK_DRAW_STYLE, BoneDrawState, BoneDrawStyle, draw_style_for_identifier
from .ui import BoneControls

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
class BoneDraw(skinned_alive.viewport.Drawable):
    """
    Draws a bone, and what joins it to each of its child bones. This works out
    what there is to draw, and a BoneDrawStyle draws it. The style is chosen by
    a preference, and can be changed at any time.

    What is between two bones belongs to the parent, so a click on it selects
    the parent. A child which is hidden is not drawn to. The line between a bone
    and a parent which is not a bone is drawn by TransformLinkDraw.
    """
    identifier = "bone"
    priority = 10
    required_traits = ["bone"]
    order = 40

    # -- The display settings for whether bones are drawn, and how opaque they
    # -- are, from 0 to 1
    visible_key = "bone.visible"
    opacity_key = "bone.opacity"

    # -- The preference which holds the identifier of the BoneDrawStyle
    draw_style_preference = "internal.viewport.bones.draw_style"

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="viewport.bones.colour",
            label="Bone Colour",
            default_value=[0.9098, 0.5098, 0.0235, 1.0],
            ui_type="rgba",
        ),
        skinned_alive.preferences.Preference(
            preference_id="viewport.bones.selected_colour",
            label="Selected Bone Colour",
            default_value=[1.0, 1.0, 1.0, 1.0],
            ui_type="rgba",
        ),
        skinned_alive.preferences.Preference(
            preference_id=draw_style_preference,
            label="Bone Style",
            default_value="octahedron",
            ui_type=None,
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def ui(cls, viewport: Any) -> QtWidgets.QWidget:
        """
        Builds the controls which show the bones, set their opacity and choose
        their style.

        Args:
            viewport: The viewport to change.

        Returns:
            The controls.

        """
        return BoneControls(
            display_settings=viewport.display_settings,
            visible_key=cls.visible_key,
            opacity_key=cls.opacity_key,
            draw_style_preference=cls.draw_style_preference,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the world object which holds whatever the style builds, so that
        the style can be replaced without the viewport knowing. The style is
        made in update, which is also where a change of style is found.

        Returns:
            The holder.

        """
        self.draw_style: BoneDrawStyle | None = None

        # -- The style class which was last asked for. It is not always that of
        # -- draw_style, as one which fails to build is replaced.
        self._requested_draw_style: type[BoneDrawStyle] | None = None

        # -- Not a gfx.Group, as pygfx sorts by the render order of a group before
        # -- that of what is in it, which would put bones over or under everything
        self.holder = gfx.WorldObject()
        return [self.holder]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows the bone and its children moving, the children being hidden or
        shown, the display settings, and changes to the preferences and the
        selection.

        """
        # -- A bone moves when anything above it does, which world_changed
        # -- covers, as does being given a new parent
        self.watch(signal=self.item().trait("transform").world_changed)

        # -- The children can also move on their own. The viewport calls connect
        # -- again when one is added or removed.
        for child in self.item().children():
            self.watch(signal=child.traits_changed)
            self.watch(signal=child.trait(constants.DEFAULT_TRAIT).visibility_changed)
            if child.has_trait("transform"):
                self.watch(signal=child.trait("transform").world_changed)

        # -- These mark this dirty, and update() reads the preferences, the
        # -- display settings and the "bones" selection again
        self.watch(signal=preferences.Preferences.changed)
        self.watch(signal=self.viewport().display_settings.changed)
        self.watch(signal=self.item().scene().selection().changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Makes sure the style is the one asked for, and gives it the bone as it
        is now. Whether bones are drawn at all is not up to the style.

        """
        self.holder.visible = self.display_setting(key=self.visible_key, default=True)
        if not self.holder.visible:
            return

        requested = draw_style_for_identifier(
            identifier=preferences.get_preference(preference_id=self.draw_style_preference),
        )
        if requested is not self._requested_draw_style:
            self._requested_draw_style = requested
            self._replace_draw_style(draw_style_class=requested)

        is_selected = self.item() in self.item().scene().selection().get(type_identifier="bones")
        colour_preference = "viewport.bones.selected_colour" if is_selected else "viewport.bones.colour"
        self.draw_style.update(
            state=BoneDrawState(
                world_matrix=self.item().trait("transform").world_matrix(),
                child_positions=self._child_positions(),
                colour=preferences.get_preference(preference_id=colour_preference),
                opacity=self.display_setting(key=self.opacity_key, default=1.0),
                is_selected=is_selected,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Lets the style clean up.

        """
        self._remove_draw_style()

    # ------------------------------------------------------------------------------------------------------------------
    def _child_positions(self) -> np.ndarray:
        """
        Finds where the child bones are, leaving out those which are hidden.

        Returns:
            Their world positions, with one row for each.

        """
        positions = [
            child.trait("transform").world_matrix().translation.raw()
            for child in self.item().children()
            if child.has_traits(["bone", "transform"]) and child.trait(constants.DEFAULT_TRAIT).is_drawable()
        ]
        return np.array(positions, dtype=np.float64).reshape(-1, 3)

    # ------------------------------------------------------------------------------------------------------------------
    def _replace_draw_style(self, draw_style_class: type[BoneDrawStyle]) -> None:
        """
        Swaps the style for another. If that one can not be built then the
        fallback is used, so that a broken plugin does not lose the bones.

        Args:
            draw_style_class: The style to use.

        """
        self._remove_draw_style()

        try:
            draw_style = draw_style_class()
            world_objects = draw_style.build()
        except Exception:
            log.exception(f"The bone draw style {draw_style_class.identifier!r} could not be built for {self.item()!r}")
            draw_style = draw_style_for_identifier(identifier=FALLBACK_DRAW_STYLE)()
            world_objects = draw_style.build()

        self.draw_style = draw_style
        self.holder.add(*world_objects)

    # ------------------------------------------------------------------------------------------------------------------
    def _remove_draw_style(self) -> None:
        """
        Lets the style clean up, and removes what it built. Does nothing when
        there is no style yet.

        """
        if self.draw_style is None:
            return

        try:
            self.draw_style.destroy()
        except Exception:
            log.exception(f"The bone draw style {self.draw_style.identifier!r} failed to clean up")

        self.holder.clear()
        self.draw_style = None
