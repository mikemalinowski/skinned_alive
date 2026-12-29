from typing import Any

from skinned_alive import resources
from skinned_alive.extensions.drawables.plugins.bone_draw import shapes
from skinned_alive.extensions.drawables.plugins.bone_draw.draw_style import BoneDrawState, BoneDrawStyle


# ----------------------------------------------------------------------------------------------------------------------
class DottedStyle(BoneDrawStyle):
    """
    Draws a bone as a small ball, with a dotted line to each of its children.
    It covers little of what is behind it.
    """
    identifier = "dotted"
    label = "Dotted"
    icon = resources.icon("bone_dotted")
    order = 20

    # -- How wide the ball is, in pixels. It does not shrink with distance, as it is all
    # -- there is to click on a bone with no children.
    ball_diameter = 8.0

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the small ball and the dotted lines.

        Returns:
            The ball and line world objects.

        """
        self.ball = shapes.build_screen_size_ball(diameter=self.ball_diameter)

        # -- A dash with no length is a dot, as the ends of a dash are round
        self.lines = shapes.build_lines(thickness=2.5, dash_pattern=(0, 2.5))
        return [self.ball, self.lines]

    # ------------------------------------------------------------------------------------------------------------------
    def update(self, state: BoneDrawState) -> None:
        """
        Places the ball and the lines, in the colour and opacity asked for.

        Args:
            state: What to draw.

        """
        for world_object in (self.ball, self.lines):
            world_object.material.color = state.colour
            world_object.material.opacity = state.opacity

        self.ball.local.position = state.position
        shapes.place_lines(
            lines=self.lines,
            start=state.position,
            ends=state.child_positions,
        )
