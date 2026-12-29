"""
The control in the bottom left of a viewport which turns the camera.

A button for each axis, red for X, green for Y and blue for Z, looks along it in
orthographic, and lights up as the camera gets near to looking that way. The one
above them changes between perspective and orthographic. Beside them is a globe which
turns with the world: dragging it orbits, as does dragging from the buttons, and
clicking a dot on it looks along that axis.
"""
import math

import numpy as np
import pygfx as gfx

import skinned_alive
from skinned_alive.viewport import hud_shapes

# -- Each button's label, where it looks from and its colour. The colours are those
# -- of the axes of the move, rotate and scale handles.
AXES = (
    ("+X", (1.0, 0.0, 0.0), "#e2534b"),
    ("+Y", (0.0, 1.0, 0.0), "#6cc04a"),
    ("+Z", (0.0, 0.0, 1.0), "#4a8be2"),
    ("-X", (-1.0, 0.0, 0.0), "#e2534b"),
    ("-Y", (0.0, -1.0, 0.0), "#6cc04a"),
    ("-Z", (0.0, 0.0, -1.0), "#4a8be2"),
)
LABELS, DIRECTIONS, COLOURS = zip(*AXES)
DIRECTIONS = np.array(DIRECTIONS)

# -- The button after those of the axes, which has the blue of the viewport bar
PROJECTION = len(AXES)
PROJECTION_COLOUR = "#6ca8e6"

# -- The layout, in logical pixels
BUTTON_SIZE = 26.0
BUTTON_GAP = 4.0
PROJECTION_HEIGHT = 18.0
BUTTONS_WIDTH = 3 * BUTTON_SIZE + 2 * BUTTON_GAP
HEIGHT = PROJECTION_HEIGHT + 2 * BUTTON_SIZE + 2 * BUTTON_GAP
GLOBE_GAP = 20.0
GLOBE_RADIUS = 32.0
GLOBE_CENTRE = np.array([BUTTONS_WIDTH + GLOBE_GAP + GLOBE_RADIUS, HEIGHT * 0.5])

# -- A button starts to light up when the camera is this near to its axis, in
# -- degrees
LIGHT_ANGLE = 45.0

# -- The globe
GLOBE_COLOUR = "#303030"
GLOBE_LINE = "#8a9099"
CIRCLE_POINTS = 48
DOT_SIZE = 10.0
LETTER_OFFSET = 12.0

# -- How far a press goes before it is a drag, in logical pixels
DRAG_START = 3.0


# ----------------------------------------------------------------------------------------------------------------------
class Globe:
    """
    A wire ball with a dot for each of +X, +Y and +Z, turned as the camera sees
    the world.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Creates the body, the rim, a circle round each axis, the dots and their
        letters.

        """
        angles = np.linspace(0.0, 2.0 * math.pi, CIRCLE_POINTS, endpoint=False)
        across, along = np.cos(angles), np.sin(angles)
        zeros = np.zeros(CIRCLE_POINTS)

        # -- The lines of the circles in the world, two rows for each
        self._circles_world = np.concatenate(
            [
                hud_shapes.closed_segments(points=np.column_stack(circle))
                for circle in ((zeros, across, along), (across, zeros, along), (across, along, zeros))
            ],
        )

        rim = GLOBE_CENTRE + np.column_stack([across, along]) * GLOBE_RADIUS
        self._body = gfx.Mesh(
            gfx.Geometry(
                positions=hud_shapes.with_depth(points=rim),
                indices=np.array(
                    [
                        (0, point, point + 1)
                        for point in range(1, CIRCLE_POINTS - 1)
                    ],
                    dtype=np.uint32,
                ),
            ),
            gfx.MeshBasicMaterial(color=GLOBE_COLOUR, opacity=0.8, side="both", **hud_shapes.ON_TOP),
            render_order=hud_shapes.BODY_ORDER,
        )
        self._rim = gfx.Line(
            gfx.Geometry(
                positions=hud_shapes.with_depth(points=hud_shapes.closed_segments(points=rim)),
            ),
            gfx.LineSegmentMaterial(thickness=1.5, color=hud_shapes.BUTTON_BORDER, **hud_shapes.ON_TOP),

            # -- Over the circles, as one of them lies on it when looking along
            # -- an axis
            render_order=hud_shapes.LINE_ORDER + 0.5,
        )
        self._circles = gfx.Line(
            gfx.Geometry(
                positions=np.zeros((len(self._circles_world), 3), dtype=np.float32),
                colors=np.zeros((len(self._circles_world), 4), dtype=np.float32),
            ),
            gfx.LineSegmentMaterial(thickness=1.0, color_mode="vertex", **hud_shapes.ON_TOP),
            render_order=hud_shapes.LINE_ORDER,
        )
        self._dots = gfx.Points(
            gfx.Geometry(
                positions=np.zeros((3, 3), dtype=np.float32),
                colors=np.zeros((3, 4), dtype=np.float32),
                sizes=np.zeros(3, dtype=np.float32),
            ),
            gfx.PointsMaterial(color_mode="vertex", size_mode="vertex", **hud_shapes.ON_TOP),
            render_order=hud_shapes.MARK_ORDER,
        )
        self._letters = [
            hud_shapes.text(label=label[1:], colour=hud_shapes.rgb(colour))
            for label, colour in zip(LABELS[:3], COLOURS)
        ]

        # -- Where each dot is, and how far towards the viewer from -1 to 1
        self._dot_positions = np.zeros((3, 2))
        self._dot_depths = np.zeros(3)

    # ------------------------------------------------------------------------------------------------------------------
    def world_objects(self) -> list:
        """
        Gives what to draw.

        Returns:
            The pygfx world objects.

        """
        return [self._body, self._rim, self._circles, self._dots, *self._letters]

    # ------------------------------------------------------------------------------------------------------------------
    def turn(self, rotation: np.ndarray) -> None:
        """
        Turns the globe to match the camera.

        Args:
            rotation: The 3x3 rotation of the camera in the world.

        """
        # -- The camera looks along its -z, and y goes down on the screen
        to_screen = np.array([1.0, -1.0]) * GLOBE_RADIUS

        # -- What is round the back is fainter
        circles = self._circles_world @ rotation
        geometry = self._circles.geometry
        geometry.positions.data[:, :2] = GLOBE_CENTRE + circles[:, :2] * to_screen
        geometry.colors.data[:, :3] = hud_shapes.rgb(GLOBE_LINE)
        geometry.colors.data[:, 3] = np.where(circles[:, 2] >= 0.0, 0.9, 0.25)
        geometry.positions.update_full()
        geometry.colors.update_full()

        dots = DIRECTIONS[:3] @ rotation
        self._dot_positions = GLOBE_CENTRE + dots[:, :2] * to_screen
        self._dot_depths = dots[:, 2]
        nearness = (self._dot_depths + 1.0) * 0.5

        # -- The furthest is drawn first, as the nearer ones go over it
        geometry = self._dots.geometry
        for row, axis in enumerate(np.argsort(self._dot_depths)):
            geometry.positions.data[row, :2] = self._dot_positions[axis]
            geometry.colors.data[row] = (*hud_shapes.rgb(COLOURS[axis]), 0.45 + 0.55 * nearness[axis])
            geometry.sizes.data[row] = DOT_SIZE * (0.7 + 0.3 * nearness[axis])
        for buffer in (geometry.positions, geometry.colors, geometry.sizes):
            buffer.update_full()

        # -- Each letter is just outside its dot, or down to the right of one
        # -- which points at the viewer
        for axis, letter in enumerate(self._letters):
            outwards = self._dot_positions[axis] - GLOBE_CENTRE
            length = np.linalg.norm(outwards)
            outwards = outwards / length if length > 1.0 else np.array([0.7, 0.7])
            letter.local.position = (*(self._dot_positions[axis] + outwards * LETTER_OFFSET), 0.0)
            letter.material.opacity = float(0.45 + 0.55 * nearness[axis])

    # ------------------------------------------------------------------------------------------------------------------
    def contains(self, x: float, y: float) -> bool:
        """
        Says whether a point is on the globe or one of its dots.

        Args:
            x: Logical pixels from the left of the element.
            y: Logical pixels from the top.

        Returns:
            True if it is.

        """
        return bool(np.linalg.norm(GLOBE_CENTRE - (x, y)) <= GLOBE_RADIUS) or self.axis_at(x=x, y=y) is not None

    # ------------------------------------------------------------------------------------------------------------------
    def axis_at(self, x: float, y: float) -> int | None:
        """
        Gives the axis of the dot at a point, or of the nearest to the viewer.

        Args:
            x: Logical pixels from the left of the element.
            y: Logical pixels from the top.

        Returns:
            0 for X, 1 for Y, 2 for Z, or None if there is no dot.

        """
        for axis in np.argsort(-self._dot_depths):
            if np.linalg.norm(self._dot_positions[axis] - (x, y)) <= DOT_SIZE * 0.5 + 3.0:
                return int(axis)
        return None


# ----------------------------------------------------------------------------------------------------------------------
class CameraControl(skinned_alive.HudElement):
    """
    Turns the camera of a viewport.
    """
    identifier = "camera_control"
    location = "bottom"
    alignment = "left"
    order = 10

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, viewport) -> None:
        """
        Creates the buttons and the globe.

        Args:
            viewport: The viewport whose camera to turn.

        """
        super().__init__(viewport)

        # -- Two rows of three below the wide one
        rectangles = [
            (
                (index % 3) * (BUTTON_SIZE + BUTTON_GAP),
                PROJECTION_HEIGHT + BUTTON_GAP + (index // 3) * (BUTTON_SIZE + BUTTON_GAP),
                BUTTON_SIZE,
                BUTTON_SIZE,
            )
            for index in range(len(AXES))
        ]
        rectangles.append((0.0, 0.0, BUTTONS_WIDTH, PROJECTION_HEIGHT))

        self.buttons = hud_shapes.Buttons(
            rectangles=rectangles,
            labels=[*LABELS, "Persp"],
        )
        self.globe = Globe()

        # -- The button the pointer is over
        self._hovered: int | None = None

        # -- Where a press began and where the pointer was last, or None
        self._press: tuple[float, float] | None = None
        self._last: tuple[float, float] | None = None
        self._dragging = False

    # ------------------------------------------------------------------------------------------------------------------
    def size(self) -> tuple[float, float]:
        """
        Gives the room for the buttons, the globe and its letters.

        Returns:
            The width and the height, in logical pixels.

        """
        return BUTTONS_WIDTH + 2.0 * (GLOBE_GAP + GLOBE_RADIUS), HEIGHT

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list:
        """
        Gives what the buttons and the globe are drawn with.

        Returns:
            The pygfx world objects.

        """
        return self.buttons.world_objects() + self.globe.world_objects()

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Lights the buttons for the way the camera looks, and turns the globe.

        """
        navigation = self.viewport().navigation
        for index, level in enumerate(self.levels()):
            self.buttons.paint(
                index=index,
                colour=COLOURS[index],
                level=level,
                hovered=index == self._hovered,
                tinted=True,
            )

        orthographic = navigation.is_orthographic()
        self.buttons.set_label(index=PROJECTION, label="Ortho" if orthographic else "Persp")
        self.buttons.paint(
            index=PROJECTION,
            colour=PROJECTION_COLOUR,
            level=1.0 if orthographic else 0.0,
            hovered=self._hovered == PROJECTION,
        )

        rotation = np.asarray(navigation.camera.world.matrix, dtype=np.float64)[:3, :3]
        self.globe.turn(rotation=rotation / np.linalg.norm(rotation, axis=0))

    # ------------------------------------------------------------------------------------------------------------------
    def levels(self) -> list[float]:
        """
        Gives how lit the button of each axis is.

        Returns:
            From 0 to 1 for each of AXES. One the camera looks right along has 1.

        """
        nearness = DIRECTIONS @ -self.viewport().navigation.forward()
        start = math.cos(math.radians(LIGHT_ANGLE))
        amounts = np.clip((nearness - start) / (1.0 - start), 0.0, 1.0)

        # -- Starts and ends gently
        return (amounts * amounts * (3.0 - 2.0 * amounts)).tolist()

    # ------------------------------------------------------------------------------------------------------------------
    def contains(self, x: float, y: float) -> bool:
        """
        Says whether a point is on the buttons, between them or on the globe.

        Args:
            x: Logical pixels from the left of this element.
            y: Logical pixels from the top.

        Returns:
            True if it is.

        """
        on_buttons = 0.0 <= x < BUTTONS_WIDTH and 0.0 <= y < HEIGHT
        return on_buttons or self.globe.contains(x=x, y=y)

    # ------------------------------------------------------------------------------------------------------------------
    def pointer_event(self, event) -> bool:
        """
        Orbits with a drag of the left button, and does what was clicked when
        there was no drag.

        Args:
            event: What the mouse did.

        Returns:
            True for a press of the left button.

        """
        if event.type == "pointer_down":
            # -- Any other button does nothing here, but should not reach a tool
            if event.button == 1:
                self._press = self._last = (event.x, event.y)
                self._dragging = False
            return True

        if event.type == "pointer_move" and self._press is not None:
            self._drag(x=event.x, y=event.y)
            return True

        if event.type == "pointer_up" and self._press is not None:
            press, self._press = self._press, None
            if not self._dragging:
                self._click(x=press[0], y=press[1])

        self._set_hovered(
            button=None if event.type == "pointer_leave" else self.buttons.at(x=event.x, y=event.y),
        )
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _drag(self, x: float, y: float) -> None:
        """
        Orbits by how far the pointer has moved, once it is clear that it is a
        drag.

        Args:
            x: Where the pointer is now.
            y: Where the pointer is now.

        """
        if not self._dragging and math.dist(self._press, (x, y)) < DRAG_START:
            return

        self._dragging = True
        self._set_hovered(button=None)

        viewport = self.viewport()
        viewport.navigation.orbit(across=x - self._last[0], down=y - self._last[1])
        self._last = (x, y)
        viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _click(self, x: float, y: float) -> None:
        """
        Does what the button or the dot at a point is for.

        Args:
            x: Logical pixels from the left of this element.
            y: Logical pixels from the top.

        """
        viewport = self.viewport()
        button = self.buttons.at(x=x, y=y)
        if button == PROJECTION:
            viewport.navigation.set_orthographic(not viewport.navigation.is_orthographic())
        else:
            axis = button if button is not None else self.globe.axis_at(x=x, y=y)
            if axis is None:
                return
            viewport.navigation.look_along(DIRECTIONS[axis])
        viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _set_hovered(self, button: int | None) -> None:
        """
        Changes which button is lighter, as the pointer is over it.

        Args:
            button: Which button, or None.

        """
        if button != self._hovered:
            self._hovered = button
            self.request_update()
