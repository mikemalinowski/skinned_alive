"""
An example drawable, written to be copied as a starting point for new ones.

It draws a dashed line from each transform to its parent, so the hierarchy can
be seen. It is an overlay, so it is drawn as well as whatever drawable
wins the item (TransformDraw, MeshDraw and so on) rather than competing with it.

To make a drawable of your own:

    1. Put a file like this one in this folder, or in a folder listed in the
       plugin environment variable (skinned_alive.constants.PLUGIN_ENVVAR).
    2. Subclass skinned_alive.viewport.Drawable and give it a unique identifier.
    3. Say what it can draw, either with required_traits or by overriding
       can_bind for anything more involved. If it builds on another drawable,
       such as the mesh, list it in required_drawables and get it with
       self.drawable("mesh").
    4. Fill in build, connect and update.

Plugins must not import each other. Anything shared belongs in
skinned_alive.lib for maths and types such as MeshData, or
skinned_alive.viewport for pygfx helpers.
"""
import numpy as np
import pygfx as gfx

import skinned_alive.viewport
from skinned_alive import constants


# ----------------------------------------------------------------------------------------------------------------------
class TransformLinkDraw(skinned_alive.viewport.Drawable):
    """
    Draws a dashed line from each transform to its parent, so the hierarchy can
    be seen.
    """

    # -- Must be unique across all drawables
    identifier = "transform_link"

    # -- No slot makes this an overlay, which does not compete for the item:
    # -- every overlay which can bind is drawn. Leave slot out (it defaults to
    # -- "body") to compete with TransformDraw, BoneDraw and the rest instead,
    # -- where the highest priority wins, or name a slot of your own.
    slot = None
    priority = 0

    # -- Set this to False to draw only when the viewport's display settings
    # -- turns it on, with display.set(key="transform_link", value=True)
    default = True

    # -- The default can_bind is true when the item has all of these
    required_traits = ["transform"]

    colour = "#7a8a99"

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def can_bind(cls, item, viewport):
        """
        Override this when traits alone do not decide it. Here, a bone already
        draws the links to its child bones, so those are left out.

        Args:
            item: The item to check.
            viewport: The viewport which would draw it.

        Returns:
            True if the item has a transform, unless it is a bone with no
            parent or whose parent is a bone.

        """
        if not super().can_bind(item, viewport):
            return False

        if not item.has_trait("bone"):
            return True

        parent = item.parent()
        return parent is not None and not parent.has_trait("bone")

    # ------------------------------------------------------------------------------------------------------------------
    def build(self):
        """
        Create the pygfx objects and return them. The viewport adds them to
        its scene, and removes them again when this drawable is no longer used.

        Returns:
            The line world object.

        """
        self.line = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), dtype=np.float32)),
            gfx.LineSegmentMaterial(thickness=1.5, color=self.colour, dash_pattern=(4, 3)),
        )
        self.line.render_order = skinned_alive.viewport.layers.EDGES
        return [self.line]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self):
        """
        Say what should cause update() to be called. Each watch() marks this
        drawable as dirty when its signal fires, and the viewport calls
        update() once before the next frame however many times that was.

        Use watch(signal, rebind=True) when the change could mean a different
        drawable should be used instead.

        """
        # -- world_changed fires when this item moves, when anything above it
        # -- moves, and when it is given a new parent, which covers the
        # -- parent's end of the line too
        self.watch(self.item().trait("transform").world_changed)

        # -- The lines are shown and hidden along with the axes of transforms
        self.watch(self.viewport().display_settings.changed)

        # -- Hiding or showing the parent hides or shows the line. A new parent
        # -- is followed too, as the viewport then calls connect again.
        parent = self.item().parent()
        if parent is not None:
            self.watch(parent.trait(constants.DEFAULT_TRAIT).visibility_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self):
        """
        Bring the pygfx objects up to date with the item. Objects are added to
        the scene as they are, not parented to each other, so use world space.

        """
        # -- Hide the line when there is no parent with a transform to draw to,
        # -- the parent is hidden, or transforms are switched off
        parent = self.item().parent()
        self.line.visible = (
            self.display_setting(key="transform.visible", default=True)
            and parent is not None
            and parent.has_trait("transform")
            and parent.trait(constants.DEFAULT_TRAIT).is_drawable()
        )
        if not self.line.visible:
            return

        self.line.material.opacity = self.display_setting(key="transform.opacity", default=1.0)

        positions = self.line.geometry.positions
        positions.data[0] = self._world_position(item=parent)
        positions.data[1] = self._world_position(item=self.item())
        positions.update_full()

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self):
        """
        Release anything which is not cleaned up for you. Watches and the
        objects returned by build() are already handled, so there is nothing
        to do here.

        """

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _world_position(item):
        """
        Gives the world space position of an item.

        Args:
            item: An item with a transform.

        Returns:
            The translation of its world matrix, as a numpy array.

        """
        return item.trait("transform").world_matrix().translation.raw()
