"""
The handles the transform tools draw at the pivot. A gizmo is plain pygfx
objects under one group, which the tool hands to begin_interaction, so it is
drawn while the tool runs and removed when it ends. It knows nothing about the
selection: the tool tells it where the pivot is every frame with place().

They look like the globe of the camera control: thin lines which fade towards
the back, dots in the colours of the axes, and a dark body which can be seen
through. Every gizmo is built one unit across, and place() scales it so that it
is the same size on the screen whatever the distance, given in pixels by the
tools.transform.gizmo_size preference. It is drawn over everything.

Each handle has a name, such as "x" or "xy", which the tool uses to work out what
a drag does. Which one is under the pointer is worked out from where they are on
the screen, rather than by picking. So a thin line can be grabbed from a little
way off, and a click which is not for the gizmo reaches what is behind it.
"""
import dataclasses

import numpy as np
import pygfx as gfx

import skinned_alive
from skinned_alive import preferences

# -- Turns geometry built along +z (or in the xy plane) to lie along each axis
# -- (or in the plane at right angles to it)
_ALONG_AXIS = {
    "x": np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
    ),
    "y": np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
    ),
    "z": np.eye(3),
}

# -- The unit direction of each axis
AXIS_DIRECTIONS = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}

# -- How many points make up a ring
_RING_POINTS = 96

# -- The body of the rotate gizmo, which has the colour of the globe of the camera
# -- control, in extensions/hud/plugins/camera_control.py
BODY_COLOUR = "#303030"
BODY_OPACITY = 0.25

# -- Fainter while it is highlighted, as that is a bright colour over a large part of
# -- what is being worked on
HIGHLIGHTED_BODY_OPACITY = 0.12

# -- How opaque a line is at the front and at the back
FRONT_OPACITY = 0.9
BACK_OPACITY = 0.25

# -- How opaque an arrow or a dot is when it points straight away from the camera
FURTHEST_OPACITY = 0.45

# -- How opaque the inside of the triangles and of the disc in the middle is
FILL_OPACITY = 0.25

# -- In logical pixels: how thick lines are, how wide a dot is, and how near to a
# -- line or to the edge of a dot the pointer grabs it
LINE_THICKNESS = 1.5
OUTLINE_THICKNESS = 1.0
DOT_SIZE = 10.0
GRAB_DISTANCE = 6.0

# -- How far out the parts are, where 1 is the size of the gizmo
BALL_RADIUS = 0.88
RIM_RADIUS = 1.0
MIDDLE_RADIUS = 0.09

# -- The triangle between two axes: how far its square corner is from each of them,
# -- and how long the two sides which run along them are
TRIANGLE_CORNER = 0.1
TRIANGLE_SIDE = 0.45

# -- What is grabbed when several are under the pointer, the lowest first. What is at
# -- the back of a ring or points away loses to anything of the next tier as well.
_MARK_TIER = 0
_LINE_TIER = 1
_AREA_TIER = 2
_BODY_TIER = 3


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class _Part:
    """
    One object which is drawn, and what it looks like without a highlight.
    """
    handle: str
    world_object: gfx.WorldObject
    colour: tuple
    opacity: float

    # -- Whether it is a ring, whose points each have their own opacity
    is_ring: bool = False

    # -- Which way it points, which makes it fainter when that is away from the
    # -- camera, or None
    direction: np.ndarray | None = None

    # -- How opaque it is with a highlight, or None for the same
    highlighted_opacity: float | None = None


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class _Grab:
    """
    Where a handle can be grabbed.
    """
    handle: str

    # -- "point", "line" through every point, or "area" with the points round it
    shape: str
    points: np.ndarray
    tier: int

    # -- Whether the points turn with the camera
    is_facing: bool = False

    # -- How near in logical pixels, for a point or a line
    reach: float = GRAB_DISTANCE


# ----------------------------------------------------------------------------------------------------------------------
class Gizmo:
    """
    The base for the gizmos. Subclasses add their handles in build().
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, viewport):
        """
        Builds the handles. The gizmo is hidden until place() is given a
        pivot.

        Args:
            viewport: The viewport the gizmo is drawn in.

        """
        self.viewport = viewport

        # -- Everything the gizmo draws, so the tool hands one object to the
        # -- viewport and place() moves the whole gizmo at once
        self.root = gfx.Group()
        self.root.visible = False

        # -- What place() turns to face the camera, rather than following the
        # -- pivot's axes
        self._facing = gfx.Group()
        self.root.add(self._facing)

        self._parts: list[_Part] = []
        self._grabs: list[_Grab] = []
        self._highlighted = None
        self.build()

    # -- For subclasses
    # ------------------------------------------------------------------------------------------------------------------
    def build(self):
        """
        Adds the handles. Called once, by __init__.

        """

    # -- Placing
    # ------------------------------------------------------------------------------------------------------------------
    def place(self, frame):
        """
        Puts the gizmo at a pivot, at its size on the screen, and turns what
        faces the camera toward it. Hides it when there is no pivot.

        Args:
            frame: The pivot as a 4x4 matrix with no scale, or None.

        """
        self.root.visible = frame is not None
        if frame is None:
            return

        size = self.viewport.world_units_per_pixel(position=frame[:3, 3]) * self.pixels()
        matrix = np.array(frame, dtype=np.float64)
        matrix[:3, :3] = matrix[:3, :3] * size
        self.root.local.matrix = matrix.astype(np.float32)

        # -- Facing the camera means the camera's rotation in the world, so
        # -- undo the pivot's rotation, which the group sits inside
        facing = frame[:3, :3].T @ camera_rotation(viewport=self.viewport)
        self._facing.local.matrix = _matrix_from_rotation(rotation=facing)
        self._fade(toward_camera=self._toward_camera(frame=frame))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def pixels():
        """
        Gives how long one unit of the gizmo is on the screen.

        Returns:
            The length in logical pixels.

        """
        return preferences.get_preference(preference_id="tools.transform.gizmo_size")

    # -- Grabbing
    # ------------------------------------------------------------------------------------------------------------------
    def handle_at(self, x, y):
        """
        Says which handle is under a point on the screen, or near enough to it. The
        nearer half of a ring wins over the half at the back.

        Args:
            x: The x position in the canvas, in logical pixels.
            y: The y position in the canvas, in logical pixels.

        Returns:
            The handle's name, such as "x" or "xy", or None if no handle is
            there.

        """
        if not self.root.visible:
            return None

        root = np.asarray(self.root.local.matrix, dtype=np.float64)
        facing = root @ np.asarray(self._facing.local.matrix, dtype=np.float64)
        toward_camera = self._toward_camera(frame=root)
        pointer = np.array([x, y], dtype=np.float64)

        found = []
        for grab in self._grabs:
            screen = self._on_screen(points=grab.points, matrix=facing if grab.is_facing else root)
            if screen is None:
                continue
            distance, nearest = self._distance(grab=grab, screen=screen, pointer=pointer)
            if distance > grab.reach:
                continue

            # -- A line which starts at the pivot is never round the back
            is_behind = not grab.is_facing and float(nearest @ toward_camera) < -1e-3
            tier = grab.tier + (1 if is_behind and grab.tier == _MARK_TIER else 0)
            found.append((tier, is_behind, distance, grab.handle))
        return min(found)[-1] if found else None

    # ------------------------------------------------------------------------------------------------------------------
    def set_highlight(self, handle):
        """
        Draws one handle in the highlight colour, and every other in its own.

        Args:
            handle: The handle's name, or None to highlight nothing.

        """
        if handle == self._highlighted:
            return

        self._highlighted = handle
        highlight = self._colour(key="highlight")
        for part in self._parts:
            colour = highlight if part.handle == handle else part.colour
            if part.is_ring:
                colours = part.world_object.geometry.colors
                colours.data[:, :3] = colour[:3]
                colours.update_full()
            else:
                part.world_object.material.color = colour
            if part.highlighted_opacity is not None:
                is_highlighted = part.handle == handle
                part.world_object.material.opacity = part.highlighted_opacity if is_highlighted else part.opacity
        self.viewport.request_draw()

    # -- Building
    # ------------------------------------------------------------------------------------------------------------------
    def _add(
        self,
        handle,
        world_object,
        colour,
        opacity=1.0,
        is_ring=False,
        direction=None,
        is_facing=False,
        order=0.0,
    ):
        """
        Adds an object: drawn over everything, coloured, and part of a handle.

        Args:
            handle: The name of the handle it belongs to.
            world_object: The pygfx object.
            colour: Its colour, as red, green, blue and alpha.
            opacity: How opaque it is.
            is_ring: Whether each of its points has its own opacity.
            direction: Which way it points, or None if it does not fade.
            is_facing: Whether it turns with the camera.
            order: What has a higher one is drawn over what has a lower one.

        """
        material = world_object.material
        material.depth_test = False
        material.depth_write = False
        material.alpha_mode = "blend"
        material.opacity = opacity
        if not is_ring:
            material.color = colour
        world_object.render_order = skinned_alive.viewport.layers.ANNOTATION + order
        (self._facing if is_facing else self.root).add(world_object)
        self._parts.append(
            _Part(
                handle=handle,
                world_object=world_object,
                colour=tuple(colour),
                opacity=opacity,
                is_ring=is_ring,
                direction=direction,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _add_axis_line(self, axis, start, end):
        """
        Adds a thin line along an axis.

        Args:
            axis: "x", "y" or "z", which is also the handle.
            start: How far along the axis the line starts.
            end: How far along it ends.

        """
        direction = AXIS_DIRECTIONS[axis]
        points = np.array([direction * start, direction * end])
        self._add(
            handle=axis,
            world_object=gfx.Line(
                gfx.Geometry(positions=points.astype(np.float32)),
                gfx.LineMaterial(thickness=LINE_THICKNESS),
            ),
            colour=self._colour(key=axis),
            opacity=FRONT_OPACITY,
            direction=direction,
            order=0.2,
        )
        self._grabs.append(_Grab(handle=axis, shape="line", points=points, tier=_LINE_TIER))

    # ------------------------------------------------------------------------------------------------------------------
    def _add_dot(self, axis, distance):
        """
        Adds a dot on the positive side of an axis.

        Args:
            axis: "x", "y" or "z", which is also the handle.
            distance: How far along the axis it is.

        """
        point = AXIS_DIRECTIONS[axis] * distance
        self._add(
            handle=axis,
            world_object=gfx.Points(
                gfx.Geometry(positions=np.array([point], dtype=np.float32)),
                gfx.PointsMaterial(size=DOT_SIZE),
            ),
            colour=self._colour(key=axis),
            direction=AXIS_DIRECTIONS[axis],
            order=0.3,
        )
        self._grabs.append(
            _Grab(
                handle=axis,
                shape="point",
                points=point[np.newaxis],
                tier=_MARK_TIER,
                reach=DOT_SIZE * 0.5 + 3.0,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _add_ring(self, axis, radius):
        """
        Adds a thin ring around an axis, in its colour, which fades towards the back.

        Args:
            axis: "x", "y" or "z", which is also the handle.
            radius: The ring's radius.

        """
        points = _circle(radius=radius) @ _ALONG_AXIS[axis].T
        colour = tuple(self._colour(key=axis))
        self._add(
            handle=axis,
            world_object=gfx.Line(
                gfx.Geometry(
                    positions=points.astype(np.float32),
                    colors=np.tile(np.array(colour, dtype=np.float32), (len(points), 1)),
                ),
                gfx.LineMaterial(thickness=LINE_THICKNESS, color_mode="vertex"),
            ),
            colour=colour,
            is_ring=True,
            order=0.2,
        )
        self._grabs.append(_Grab(handle=axis, shape="line", points=points, tier=_LINE_TIER))

    # ------------------------------------------------------------------------------------------------------------------
    def _add_disc(self, handle, radius, colour, opacity, tier, order):
        """
        Adds a disc which faces the camera.

        Args:
            handle: The name of the handle.
            radius: The radius.
            colour: Its colour.
            opacity: How opaque it is.
            tier: Which other handles it wins over.
            order: What it is drawn over.

        """
        points = _circle(radius=radius)
        self._add(
            handle=handle,
            world_object=gfx.Mesh(
                gfx.Geometry(
                    positions=points.astype(np.float32),
                    indices=np.array(
                        [
                            (0, point, point + 1)
                            for point in range(1, len(points) - 2)
                        ],
                        dtype=np.uint32,
                    ),
                ),
                gfx.MeshBasicMaterial(side="both"),
            ),
            colour=colour,
            opacity=opacity,
            is_facing=True,
            order=order,
        )
        self._grabs.append(_Grab(handle=handle, shape="area", points=points, tier=tier, is_facing=True))

    # ------------------------------------------------------------------------------------------------------------------
    def _add_circle(self, handle, radius, thickness, colour, order):
        """
        Adds a thin circle which faces the camera. It can not be grabbed by itself.

        Args:
            handle: The name of the handle.
            radius: The radius.
            thickness: How thick it is, in logical pixels.
            colour: Its colour.
            order: What it is drawn over.

        """
        self._add(
            handle=handle,
            world_object=gfx.Line(
                gfx.Geometry(positions=_circle(radius=radius).astype(np.float32)),
                gfx.LineMaterial(thickness=thickness),
            ),
            colour=colour,
            opacity=FRONT_OPACITY,
            is_facing=True,
            order=order,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _add_middle(self, handle):
        """
        Adds the faint disc at the pivot.

        Args:
            handle: The name of the handle.

        """
        colour = self._colour(key="view")
        self._add_disc(
            handle=handle,
            radius=MIDDLE_RADIUS,
            colour=colour,
            opacity=FILL_OPACITY,
            tier=_MARK_TIER,
            order=0.3,
        )
        self._add_circle(
            handle=handle,
            radius=MIDDLE_RADIUS,
            thickness=OUTLINE_THICKNESS,
            colour=colour,
            order=0.4,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _add_triangles(self):
        """
        Adds a triangle for each pair of axes, with its square corner by the pivot. It
        has the colour of the axis at right angles to it.

        """
        for plane, normal_axis in (("xy", "z"), ("yz", "x"), ("xz", "y")):
            first, second = (
                AXIS_DIRECTIONS[axis]
                for axis in plane
            )
            near, far = TRIANGLE_CORNER, TRIANGLE_CORNER + TRIANGLE_SIDE
            corners = np.array(
                [
                    first * along + second * across
                    for along, across in ((near, near), (far, near), (near, far))
                ],
            )
            colour = self._colour(key=normal_axis)
            self._add(
                handle=plane,
                world_object=gfx.Mesh(
                    gfx.Geometry(
                        positions=corners.astype(np.float32),
                        indices=np.array([(0, 1, 2)], dtype=np.uint32),
                    ),
                    gfx.MeshBasicMaterial(side="both"),
                ),
                colour=colour,
                opacity=FILL_OPACITY,
            )
            self._add(
                handle=plane,
                world_object=gfx.Line(
                    gfx.Geometry(positions=corners[[0, 1, 2, 0]].astype(np.float32)),
                    gfx.LineMaterial(thickness=OUTLINE_THICKNESS),
                ),
                colour=colour,
                opacity=FRONT_OPACITY,
                order=0.1,
            )
            self._grabs.append(_Grab(handle=plane, shape="area", points=corners, tier=_AREA_TIER))

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _toward_camera(self, frame):
        """
        Gives which way the camera is from the pivot.

        Args:
            frame: The pivot as a 4x4 matrix.

        Returns:
            The unit direction, in the pivot's own axes.

        """
        if self.viewport.navigation.is_orthographic():
            direction = camera_rotation(viewport=self.viewport)[:, 2]
        else:
            direction = np.asarray(self.viewport.camera.world.position, dtype=np.float64) - frame[:3, 3]
        direction = np.asarray(frame[:3, :3], dtype=np.float64).T @ direction
        return direction / max(np.linalg.norm(direction), 1e-12)

    # ------------------------------------------------------------------------------------------------------------------
    def _fade(self, toward_camera):
        """
        Makes what is further away fainter.

        Args:
            toward_camera: Which way the camera is, in the pivot's own axes.

        """
        for part in self._parts:
            if part.is_ring:
                geometry = part.world_object.geometry
                depths = geometry.positions.data @ toward_camera
                nearness = np.clip(0.5 + 2.0 * depths / BALL_RADIUS, 0.0, 1.0)
                geometry.colors.data[:, 3] = BACK_OPACITY + (FRONT_OPACITY - BACK_OPACITY) * nearness
                geometry.colors.update_full()
                continue
            if part.direction is None:
                continue
            nearness = (float(part.direction @ toward_camera) + 1.0) * 0.5
            part.world_object.material.opacity = part.opacity * (
                FURTHEST_OPACITY + (1.0 - FURTHEST_OPACITY) * nearness
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_screen(self, points, matrix):
        """
        Projects points of the gizmo onto the screen.

        Args:
            points: An (n, 3) array.
            matrix: The 4x4 matrix which puts them in the world.

        Returns:
            An (n, 2) array in logical pixels, or None if any is behind the camera.

        """
        camera_matrix = np.asarray(self.viewport.camera.camera_matrix, dtype=np.float64)
        clip = np.column_stack([points, np.ones(len(points))]) @ (camera_matrix @ matrix).T
        if (clip[:, 3] <= 1e-9).any():
            return None
        size = np.asarray(self.viewport.renderer.logical_size, dtype=np.float64)
        return (clip[:, :2] / clip[:, 3:] * (1.0, -1.0) + 1.0) * 0.5 * size

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _distance(grab, screen, pointer):
        """
        Gives how far the pointer is from where a handle can be grabbed.

        Args:
            grab: The _Grab.
            screen: Its points on the screen.
            pointer: The pointer.

        Returns:
            The distance in logical pixels, which is 0 inside an area and infinite
            outside it, and the point of the gizmo which is nearest.

        """
        if grab.shape == "point":
            return float(np.linalg.norm(screen[0] - pointer)), grab.points[0]

        if grab.shape == "area":
            ends = np.roll(screen, -1, axis=0)
            spans = (screen[:, 1] > pointer[1]) != (ends[:, 1] > pointer[1])
            lines = ends[spans] - screen[spans]
            across = screen[spans, 0] + (pointer[1] - screen[spans, 1]) / lines[:, 1] * lines[:, 0]
            is_inside = np.count_nonzero(across > pointer[0]) % 2 == 1
            return 0.0 if is_inside else np.inf, grab.points.mean(axis=0)

        # -- The nearest place on each piece of the line
        starts, lines = screen[:-1], np.diff(screen, axis=0)
        along = np.einsum("ij,ij->i", pointer - starts, lines) / np.maximum((lines ** 2).sum(axis=1), 1e-12)
        along = np.clip(along, 0.0, 1.0)[:, np.newaxis]
        distances = np.linalg.norm(starts + along * lines - pointer, axis=1)
        nearest = int(np.argmin(distances))
        point = grab.points[nearest] + along[nearest] * (grab.points[nearest + 1] - grab.points[nearest])
        return float(distances[nearest]), point

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _colour(cls, key):
        """
        Reads one of the gizmo colours from the preferences.

        Args:
            key: "x", "y", "z", "view" or "highlight".

        Returns:
            The colour, as red, green, blue and alpha from 0.0 to 1.0.

        """
        return preferences.get_preference(preference_id=f"tools.transform.gizmo_{key}_colour")


# ----------------------------------------------------------------------------------------------------------------------
class MoveGizmo(Gizmo):
    """
    An arrow along each axis, a triangle for each pair of axes, and a disc in
    the middle for moving in the plane of the screen.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def build(self):
        """
        Adds the arrows, the triangles and the middle.

        """
        for axis, direction in AXIS_DIRECTIONS.items():
            self._add_axis_line(axis=axis, start=MIDDLE_RADIUS, end=0.88)
            arrow = gfx.Mesh(
                gfx.cone_geometry(radius=0.035, height=0.12, radial_segments=16),
                gfx.MeshBasicMaterial(side="front"),
            )
            matrix = _matrix_from_rotation(rotation=_ALONG_AXIS[axis])
            matrix[:3, 3] = direction * 0.94
            arrow.local.matrix = matrix
            self._add(
                handle=axis,
                world_object=arrow,
                colour=self._colour(key=axis),
                direction=direction,
                order=0.3,
            )
            self._grabs.append(
                _Grab(
                    handle=axis,
                    shape="line",
                    points=np.array([direction * 0.88, direction]),
                    tier=_LINE_TIER,
                    reach=GRAB_DISTANCE + 2.0,
                ),
            )

        self._add_triangles()
        self._add_middle(handle="view")


# ----------------------------------------------------------------------------------------------------------------------
class RotateGizmo(Gizmo):
    """
    A ball which turns every way, with a ring round it and a dot on it for each
    axis, inside a larger ring for turning around the direction the camera looks.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def build(self):
        """
        Adds the ball, its rings and dots, and the ring round it.

        """
        self._add_disc(
            handle="free",
            radius=BALL_RADIUS,
            colour=tuple(gfx.Color(BODY_COLOUR)),
            opacity=BODY_OPACITY,
            tier=_BODY_TIER,
            order=0.0,
        )
        self._parts[-1].highlighted_opacity = HIGHLIGHTED_BODY_OPACITY
        for axis in AXIS_DIRECTIONS:
            self._add_ring(axis=axis, radius=BALL_RADIUS)
            self._add_dot(axis=axis, distance=BALL_RADIUS)

        self._add_circle(
            handle="view",
            radius=RIM_RADIUS,
            thickness=LINE_THICKNESS,
            colour=self._colour(key="view"),
            order=0.1,
        )
        self._grabs.append(
            _Grab(
                handle="view",
                shape="line",
                points=_circle(radius=RIM_RADIUS),
                tier=_LINE_TIER,
                is_facing=True,
            ),
        )


# ----------------------------------------------------------------------------------------------------------------------
class ScaleGizmo(Gizmo):
    """
    A line along each axis ending in a dot, a triangle for each pair of axes, and a
    disc in the middle for scaling every axis at once.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def build(self):
        """
        Adds the axis lines, their dots, the triangles and the middle.

        """
        for axis in AXIS_DIRECTIONS:
            self._add_axis_line(axis=axis, start=MIDDLE_RADIUS, end=0.95)
            self._add_dot(axis=axis, distance=0.95)
        self._add_triangles()
        self._add_middle(handle="uniform")


# ----------------------------------------------------------------------------------------------------------------------
def camera_rotation(viewport):
    """
    Gives the rotation of a viewport's camera in the world. Its -z axis is the
    direction the camera looks.

    Args:
        viewport: The viewport.

    Returns:
        The 3x3 rotation.

    """
    matrix = np.asarray(viewport.camera.world.matrix, dtype=np.float64)[:3, :3]
    return matrix / np.linalg.norm(matrix, axis=0)


# ----------------------------------------------------------------------------------------------------------------------
def _circle(radius):
    """
    Gives the points of a circle round z, where the last is the first again.

    Args:
        radius: The radius.

    Returns:
        An (n, 3) array.

    """
    angles = np.linspace(0.0, 2.0 * np.pi, _RING_POINTS + 1)
    return np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles))) * radius


# ----------------------------------------------------------------------------------------------------------------------
def _matrix_from_rotation(rotation):
    """
    Builds a 4x4 matrix from a rotation.

    Args:
        rotation: The 3x3 rotation.

    Returns:
        The 4x4 float32 matrix.

    """
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation
    return matrix
