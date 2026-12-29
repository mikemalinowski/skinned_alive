"""
Draws things in three dimensions: where a camera sees them, boxes, the ground, and the
handles of the tools which move things. Up is y, and one unit is about half a box.
"""
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from skinned_alive.extensions.tools.plugins.transform.base import SHARED_PREFERENCES

from canvas import GREY, WHITE, WIRE, Canvas, mix

_GIZMO = {
    preference.preference_id.rsplit("gizmo_", 1)[-1]: preference.default_value
    for preference in SHARED_PREFERENCES
}

# -- The colours of the axes, and of a handle which is held, as in the viewport
AXIS_COLOURS = np.array(
    [
        _GIZMO[f"{axis}_colour"][:3]
        for axis in "xyz"
    ],
)
HELD_COLOUR = np.array(_GIZMO["highlight_colour"][:3])
VIEW_COLOUR = np.array(_GIZMO["view_colour"][:3])

# -- What a box looks like when nothing is said about it
BOX_COLOUR = np.array([0.36, 0.40, 0.50])


# ----------------------------------------------------------------------------------------------------------------------
class Eye(NamedTuple):
    """
    A camera which sees no perspective.
    """

    # -- How far round and how far above it is, in degrees
    turn: float = 32.0
    tilt: float = 24.0

    # -- How many pixels one unit is, and what it looks at, and where that is
    size: float = 40.0
    target: tuple = (0.0, 0.0, 0.0)
    middle: tuple = (208.0, 122.0)

    # ------------------------------------------------------------------------------------------------------------------
    def axes(self) -> np.ndarray:
        """
        Gives the way right, up and towards the camera are.

        Returns:
            A row for each.

        """
        turn, tilt = np.radians([self.turn, self.tilt])
        return np.array(
            [
                [np.cos(turn), 0.0, -np.sin(turn)],
                [-np.sin(turn) * np.sin(tilt), np.cos(tilt), -np.cos(turn) * np.sin(tilt)],
                [np.sin(turn) * np.cos(tilt), np.sin(tilt), np.cos(turn) * np.cos(tilt)],
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def seen(self, points: np.ndarray) -> np.ndarray:
        """
        Finds where places are in the picture.

        Args:
            points: The places, with x, y and z last.

        Returns:
            The x and y of each.

        """
        right, up, _ = self.axes()
        offsets = np.asarray(points, dtype=np.float64) - self.target
        return np.stack([offsets @ right, -(offsets @ up)], axis=-1) * self.size + self.middle


# ----------------------------------------------------------------------------------------------------------------------
def turned(axis: Sequence[float], degrees: float) -> np.ndarray:
    """
    Makes a rotation.

    Args:
        axis: What to turn about.
        degrees: How far.

    Returns:
        The matrix, which turns columns.

    """
    from scipy.spatial.transform import Rotation
    axis = np.asarray(axis, dtype=np.float64)
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(degrees)).as_matrix()


# ----------------------------------------------------------------------------------------------------------------------
def ground(canvas: Canvas, eye: Eye, reach: int = 4, height: float = -1.0) -> None:
    """
    Draws the grid of the ground.

    Args:
        canvas: What to draw on.
        eye: The camera.
        reach: How far it goes each way.
        height: How high it is.

    """
    for place in range(-reach, reach + 1):
        for ends in (
            [(place, height, -reach), (place, height, reach)],
            [(-reach, height, place), (reach, height, place)],
        ):
            canvas.line(points=eye.seen(ends), colour=GREY, width=1.0, opacity=0.5 if place == 0 else 0.2)


# ----------------------------------------------------------------------------------------------------------------------
def box(
    canvas: Canvas,
    eye: Eye,
    place: Sequence[float],
    axes: np.ndarray | None = None,
    half: float | Sequence[float] = 0.8,
    colour: np.ndarray = BOX_COLOUR,
    opacity: float = 1.0,
    dots: bool = True,
) -> None:
    """
    Draws a box with a vertex wherever its lines cross.

    Args:
        canvas: What to draw on.
        eye: The camera.
        place: Its middle.
        axes: Its rotation, or None for none.
        half: Half of its size, which can be one for each axis.
        colour: The colour.
        opacity: How solid it is.
        dots: Whether to draw the vertices.

    """
    if opacity <= 0.0:
        return
    axes = np.eye(3) if axes is None else axes
    half = np.broadcast_to(np.asarray(half, dtype=np.float64), 3)
    towards = eye.axes()[2]
    steps = np.linspace(-1.0, 1.0, 4)
    canvas.painter.setOpacity(opacity)
    for axis in range(3):
        side = 1.0 if axes[:, axis] @ towards > 0.0 else -1.0
        facing = abs(axes[:, axis] @ towards)
        first, second = (axis + 1) % 3, (axis + 2) % 3
        across, along = np.meshgrid(steps, steps)
        local = np.zeros((4, 4, 3))
        local[..., axis] = side
        local[..., first], local[..., second] = across, along
        points = eye.seen((local * half) @ axes.T + np.asarray(place, dtype=np.float64))

        face = np.asarray(colour) * (0.38 + 0.42 * facing)
        canvas.pen(colour=mix(face, WIRE, 0.45), width=0.8)
        canvas.painter.setBrush(canvas.brush_for(colour=face))
        for row in range(3):
            for column in range(3):
                canvas.painter.drawPolygon(
                    canvas.polygon(
                        points=[
                            points[row, column],
                            points[row, column + 1],
                            points[row + 1, column + 1],
                            points[row + 1, column],
                        ],
                    ),
                )
        if dots:
            for point in points.reshape(-1, 2):
                canvas.dot(point=point, radius=2.0, colour=mix(colour, WHITE, 0.22))
    canvas.painter.setOpacity(1.0)


# ----------------------------------------------------------------------------------------------------------------------
def handles(
    canvas: Canvas,
    eye: Eye,
    place: Sequence[float],
    kind: str,
    axes: np.ndarray | None = None,
    held: str = "",
    length: float = 1.75,
    reach: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Draws the handles of the Move, Rotate or Scale tool.

    Args:
        canvas: What to draw on.
        eye: The camera.
        place: Where they are.
        kind: "move", "rotate" or "scale".
        axes: Which way they point, or None for along the world.
        held: The one which is held, such as "x", "xy" or "middle".
        length: How long they are.
        reach: How far the held one has been pulled, where 1 is not at all.

    Returns:
        Where the mouse holds each of them.

    """
    axes = np.eye(3) if axes is None else axes
    place = np.asarray(place, dtype=np.float64)
    middle = eye.seen(place)
    towards = eye.axes()[2]
    grips = {"middle": middle}
    colours = {
        name: HELD_COLOUR if name in held else AXIS_COLOURS[index]
        for index, name in enumerate("xyz")
    }

    if kind == "rotate":
        size = length * eye.size
        canvas.dot(point=middle, radius=size * 0.88, colour=(0.19, 0.19, 0.19), opacity=0.35)
        around = np.linspace(0.0, 2.0 * np.pi, 73)
        for index, name in enumerate("xyz"):
            first, second = axes[:, (index + 1) % 3], axes[:, (index + 2) % 3]
            offsets = np.outer(np.cos(around), first) + np.outer(np.sin(around), second)
            ring = eye.seen(place + offsets * length * 0.88)
            is_front = (offsets @ towards) > -0.02
            colour = HELD_COLOUR if name == held else AXIS_COLOURS[index]
            for step in range(72):
                canvas.line(
                    points=ring[step:step + 2],
                    colour=colour,
                    width=3.0 if name == held else 2.0,
                    opacity=0.95 if is_front[step] else 0.2,
                )
            grips[name] = ring[np.argmax(offsets @ (towards + eye.axes()[0] * 0.8 * (1 - index)))]
        canvas.circle(
            point=middle,
            radius=size,
            colour=HELD_COLOUR if held == "view" else VIEW_COLOUR,
            width=3.0 if held == "view" else 1.6,
        )
        grips["view"] = middle + np.array([np.cos(0.6), -np.sin(0.6)]) * size
        return grips

    # -- What is between two axes, which is a square for Move and a triangle for Scale
    for name in ("xy", "yz", "xz"):
        numbers = [
            "xyz".index(axis)
            for axis in name
        ]
        first, second = axes.T[numbers] * length
        near, far = 0.16, 0.42
        corners = [first * near + second * near, first * far + second * near]
        corners += [first * far + second * far] if kind == "move" else []
        corners += [first * near + second * far]
        points = eye.seen(place + np.array(corners))
        colour = HELD_COLOUR if held == name else AXIS_COLOURS[numbers].mean(axis=0)
        canvas.pen(colour=colour, width=1.4)
        canvas.painter.setBrush(canvas.brush_for(colour=colour, opacity=0.6 if held == name else 0.28))
        canvas.painter.drawPolygon(canvas.polygon(points=points))
        grips[name] = points.mean(axis=0)

    for index in np.argsort(axes.T @ towards):
        name = "xyz"[index]
        pulled = reach if kind == "scale" and (name in held or held == "middle") else 1.0
        end = eye.seen(place + axes[:, index] * length * pulled)
        width = 3.4 if name == held else 2.4
        if kind == "move":
            canvas.arrow(start=middle, end=end, colour=colours[name], width=width)
        else:
            canvas.line(points=[middle, end], colour=colours[name], width=width)
            canvas.dot(point=end, radius=5.5, colour=colours[name])
        grips[name] = end
    canvas.dot(point=middle, radius=6.0, colour=HELD_COLOUR if held == "middle" else VIEW_COLOUR, opacity=0.5)
    canvas.circle(point=middle, radius=6.0, colour=HELD_COLOUR if held == "middle" else VIEW_COLOUR)
    return grips
