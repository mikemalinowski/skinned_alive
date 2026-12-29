from typing import Any

from skinned_alive import resources
from skinned_alive.extensions.drawables.plugins.bone_draw import shapes
from skinned_alive.extensions.drawables.plugins.bone_draw.draw_style import BoneDrawState, BoneDrawStyle


# ----------------------------------------------------------------------------------------------------------------------
class BallAndLineStyle(BoneDrawStyle):
    """
    Draws a bone as a ball, with a solid line to each of its children.
    """
    identifier = "ball_and_line"
    label = "Ball and Line"
    icon = resources.icon("bone")
    order = 0

    # -- How wide the ball is, in pixels. It does not shrink with distance, as it is all
    # -- there is to click on a bone with no children.
    ball_diameter = 10.0

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the ball and the lines.

        Returns:
            The ball and line world objects.

        """
        self.ball = shapes.build_screen_size_ball(diameter=self.ball_diameter)
        self.lines = shapes.build_lines(thickness=2.0)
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
