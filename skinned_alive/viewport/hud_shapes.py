"""
What hud elements are drawn with, so that they look like each other and like the
rest of the interface.

    self.buttons = hud_shapes.Buttons(
        rectangles=[(0, 0, 26, 26), (30, 0, 26, 26)],
        labels=["+X", "-X"],
    )
    self.buttons.paint(index=0, colour="#e2534b", level=1.0)

Everything is in logical pixels, with y going down.
"""
import math

import numpy as np
import pygfx as gfx
from numpy.typing import ArrayLike

# -- The same as BUTTON, BUTTON_HOVER and BUTTON_BORDER in ui/widgets/supporting/theme.py,
# -- which cannot be used here as this draws without Qt
BUTTON = "#3d3d3d"
BUTTON_HOVER = "#4a4a4a"
BUTTON_BORDER = "#000000"
TEXT = "#b4b4b4"

# -- How round the corners of a button are, and how many points each has
CORNER_RADIUS = 4.0
CORNER_POINTS = 5

FONT_SIZE = 11

# -- The scene shows through the body of a button by half
BODY_OPACITY = 0.5

# -- How near to white the label of a fully lit button is, as its body then has
# -- the colour the label had
LIT_TEXT = 0.85

# -- What is drawn over what
BODY_ORDER = 0
LINE_ORDER = 1
MARK_ORDER = 2
TEXT_ORDER = 3

# -- For any material in a hud. Nothing in the scene can then hide it.
ON_TOP = {
    "depth_test": False,
    "depth_write": False,
    "alpha_mode": "blend",
}


# ----------------------------------------------------------------------------------------------------------------------
def rgb(colour: str) -> np.ndarray:
    """
    Gives a colour as numbers which can be mixed.

    Args:
        colour: Such as "#d070cc".

    Returns:
        The red, green and blue, from 0 to 1.

    """
    return np.array(gfx.Color(colour).rgb, dtype=np.float64)


# ----------------------------------------------------------------------------------------------------------------------
def mixed(first: ArrayLike, second: ArrayLike, amount: float) -> np.ndarray:
    """
    Mixes two colours.

    Args:
        first: The red, green and blue of the first.
        second: Those of the second.
        amount: How much of the second there is, from 0 to 1.

    Returns:
        The red, green and blue of the mix.

    """
    return np.asarray(first) * (1.0 - amount) + np.asarray(second) * amount


# ----------------------------------------------------------------------------------------------------------------------
def mesh_vertex_colour(colour: ArrayLike) -> np.ndarray:
    """
    Gives a colour as pygfx wants it for the vertices of a mesh, which is in linear
    light. Those of lines and points are not, so they need no change.

    Args:
        colour: The red, green and blue, from 0 to 1.

    Returns:
        The red, green and blue to put in the buffer.

    """
    return np.array(gfx.Color(*colour).to_physical()[:3], dtype=np.float32)


# ----------------------------------------------------------------------------------------------------------------------
def text(label: str, colour: ArrayLike, size: float = FONT_SIZE) -> gfx.Text:
    """
    Creates text which is centred on its position.

    Args:
        label: What it says.
        colour: The red, green and blue, from 0 to 1.
        size: The size of the font.

    Returns:
        The pygfx text.

    """
    return gfx.Text(
        text=label,
        font_size=size,
        screen_space=True,
        anchor="middle-center",
        render_order=TEXT_ORDER,
        material=gfx.TextMaterial(color=gfx.Color(*colour), **ON_TOP),
    )


# ----------------------------------------------------------------------------------------------------------------------
def rounded_outline(rectangle: tuple[float, float, float, float]) -> np.ndarray:
    """
    Gives the points round a rectangle with round corners.

    Args:
        rectangle: Its left, top, width and height.

    Returns:
        The points, as one row of x and y for each.

    """
    left, top, width, height = rectangle
    radius = CORNER_RADIUS
    corners = (
        (left + width - radius, top + radius, -90.0),
        (left + width - radius, top + height - radius, 0.0),
        (left + radius, top + height - radius, 90.0),
        (left + radius, top + radius, 180.0),
    )
    angles = np.radians(np.linspace(0.0, 90.0, CORNER_POINTS))
    return np.concatenate(
        [
            np.column_stack(
                [
                    x + radius * np.cos(angles + math.radians(start)),
                    y + radius * np.sin(angles + math.radians(start)),
                ],
            )
            for x, y, start in corners
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def closed_segments(points: np.ndarray) -> np.ndarray:
    """
    Gives the lines from each point to the next, and from the last to the first,
    for a LineSegmentMaterial.

    Args:
        points: One row for each point.

    Returns:
        Two rows for each line.

    """
    return np.stack([points, np.roll(points, -1, axis=0)], axis=1).reshape(-1, points.shape[1])


# ----------------------------------------------------------------------------------------------------------------------
def with_depth(points: np.ndarray) -> np.ndarray:
    """
    Gives points on the screen as pygfx wants positions.

    Args:
        points: One row of x and y for each.

    Returns:
        One row of x, y and 0 for each.

    """
    return np.column_stack([points, np.zeros(len(points))]).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
class Buttons:
    """
    Some rounded buttons with labels. The bodies are drawn as one object and the
    borders as another, however many there are.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, rectangles: list[tuple[float, float, float, float]], labels: list[str]) -> None:
        """
        Creates the buttons, none of them lit.

        Args:
            rectangles: The left, top, width and height of each.
            labels: What each says.

        """
        self.rectangles = list(rectangles)

        # -- Each body is a fan of triangles from the middle to its outline
        bodies, borders, triangles = [], [], []
        points = 4 * CORNER_POINTS
        for index, (left, top, width, height) in enumerate(self.rectangles):
            outline = rounded_outline(rectangle=(left, top, width, height))
            bodies.append([[left + width * 0.5, top + height * 0.5]])
            bodies.append(outline)
            borders.append(closed_segments(points=outline))

            middle = index * (points + 1)
            triangles.extend(
                (middle, middle + 1 + point, middle + 1 + (point + 1) % points)
                for point in range(points)
            )

        body_positions = with_depth(points=np.concatenate(bodies))
        border_positions = with_depth(points=np.concatenate(borders))

        self._bodies = gfx.Mesh(
            gfx.Geometry(
                positions=body_positions,
                colors=np.ones((len(body_positions), 3), dtype=np.float32),
                indices=np.array(triangles, dtype=np.uint32),
            ),
            gfx.MeshBasicMaterial(color_mode="vertex", opacity=BODY_OPACITY, side="both", **ON_TOP),
            render_order=BODY_ORDER,
        )
        self._borders = gfx.Line(
            gfx.Geometry(
                positions=border_positions,
                colors=np.ones((len(border_positions), 3), dtype=np.float32),
            ),
            gfx.LineSegmentMaterial(thickness=1.5, color_mode="vertex", **ON_TOP),
            render_order=LINE_ORDER,
        )

        self._texts = []
        for label, (left, top, width, height) in zip(labels, self.rectangles):
            label_text = text(label=label, colour=rgb(TEXT))
            label_text.local.position = (left + width * 0.5, top + height * 0.5, 0.0)
            self._texts.append(label_text)

        for index in range(len(self.rectangles)):
            self.paint(index=index)

    # ------------------------------------------------------------------------------------------------------------------
    def world_objects(self) -> list:
        """
        Gives what to draw.

        Returns:
            The pygfx world objects, to return from build().

        """
        return [self._bodies, self._borders, *self._texts]

    # ------------------------------------------------------------------------------------------------------------------
    def set_label(self, index: int, label: str) -> None:
        """
        Changes what a button says.

        Args:
            index: Which button.
            label: The text.

        """
        self._texts[index].set_text(label)

    # ------------------------------------------------------------------------------------------------------------------
    def paint(
            self,
            index: int,
            colour: str = TEXT,
            level: float = 0.0,
            hovered: bool = False,
            tinted: bool = False,
    ) -> None:
        """
        Changes how a button looks.

        Args:
            index: Which button.
            colour: The colour it lights up in.
            level: How lit it is, from 0 to 1. The body blends into the colour.
            hovered: Whether the pointer is over it.
            tinted: Whether the border and the label have the colour even when
                it is not lit.

        """
        lit = rgb(colour)
        body = mixed(first=rgb(BUTTON_HOVER if hovered else BUTTON), second=lit, amount=level)
        border = lit if tinted else mixed(first=rgb(BUTTON_BORDER), second=lit, amount=level)
        label = mixed(first=lit if tinted else rgb(TEXT), second=(1.0, 1.0, 1.0), amount=LIT_TEXT * level)

        for world_object, value in ((self._bodies, mesh_vertex_colour(colour=body)), (self._borders, border)):
            colours = world_object.geometry.colors
            count = len(colours.data) // len(self.rectangles)
            colours.data[index * count:(index + 1) * count] = value
            colours.update_range(index * count, count)
        self._texts[index].material.color = gfx.Color(*label)

    # ------------------------------------------------------------------------------------------------------------------
    def at(self, x: float, y: float) -> int | None:
        """
        Gives the button at a point.

        Args:
            x: Logical pixels from the left.
            y: Logical pixels from the top.

        Returns:
            Which button, or None.

        """
        for index, (left, top, width, height) in enumerate(self.rectangles):
            if left <= x < left + width and top <= y < top + height:
                return index
        return None
