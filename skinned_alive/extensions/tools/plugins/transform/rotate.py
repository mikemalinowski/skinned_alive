"""
Rotates the selection by dragging the rotate gizmo: around an axis by its
ring or its dot, around the direction the camera looks by the outer ring, or
every way by the ball. For all but the ball the angle is how far the pointer has
gone around the pivot on the screen, so a ring seen edge on still turns. The ball
turns as if its surface was pushed. Ctrl snaps to steps of tools.rotate.snap_step
degrees.

See base.py for what the transform tools share.
"""
import math

import numpy as np

import skinned_alive
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.extensions.tools.plugins.transform.base import (
    DragContext,
    TransformToolMixin,
    SHARED_PREFERENCES,
    snapped,
)
from skinned_alive.extensions.tools.plugins.transform.gizmos import AXIS_DIRECTIONS, BALL_RADIUS, RotateGizmo

# -- Closer than this to the pivot on the screen, in pixels, the pointer's
# -- angle around it jumps about, so the drag waits for it to move further
_DEAD_ZONE = 4.0


# ----------------------------------------------------------------------------------------------------------------------
class RotateTool(TransformToolMixin, skinned_alive.Tool):
    """
    Rotates the selection of the chosen type with a gizmo at the pivot.
    """
    identifier = "rotate"
    label = "Rotate"
    icon = resources.icon("rotate")
    gizmo_class = RotateGizmo
    default_keys = ("e",)
    required_libraries = ["transforms", "skinning"]

    preferences = [
        *SHARED_PREFERENCES,

        # -- How many degrees each step is when ctrl snaps
        skinned_alive.preferences.Preference(
            preference_id="tools.rotate.snap_step",
            label="Rotate Snap Step",
            default_value=15.0,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def drag_delta(self, context: DragContext) -> np.ndarray | None:
        """
        Works out how far the pointer has turned around the pivot on the
        screen since the drag started, and rotates by that around the handle's
        axis. A drag of the ball rolls it instead.

        Args:
            context: The handle, the rays and the pointer positions.

        Returns:
            The rotation as a 4x4 matrix in the pivot's space, or None while
            the pointer is too close to the pivot to give an angle.

        """
        if context.handle == "free":
            rolled = self._rolled(context=context)
            if rolled is None:
                return None
            axis, degrees = rolled

        else:
            degrees = self._turned(context=context)
            if degrees is None:
                return None

            axis = AXIS_DIRECTIONS.get(context.handle, context.view_direction)

            # -- Going clockwise on the screen turns positively around an axis
            # -- pointing away from the camera, so turn the other way around one
            # -- pointing toward it
            if np.dot(axis, context.view_direction) < 0.0:
                degrees = -degrees

        if context.snap:
            degrees = float(
                snapped(
                    value=degrees,
                    step=preferences.get_preference(preference_id="tools.rotate.snap_step"),
                ),
            )

        delta = np.eye(4)
        delta[:3, :3] = axis_rotation(axis=axis, degrees=degrees)
        return delta

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _rolled(cls, context: DragContext) -> tuple[np.ndarray, float] | None:
        """
        Works out how the ball rolls when its surface is pushed from where the drag
        started to where the pointer is. The part of it nearest the viewer keeps up
        with the pointer, and going back to the start undoes it.

        Args:
            context: The handle, the rays and the pointer positions.

        Returns:
            The axis, which lies across the screen at right angles to the push, and
            the angle in degrees. None while the pointer is where it started.

        """
        across, down = context.pointer - context.start_pointer
        length = math.hypot(across, down)
        if length < 1e-6:
            return None
        right, up, _ = context.camera_axes.T
        return (
            (right * down + up * across) / length,
            math.degrees(length / (context.gizmo_pixels * BALL_RADIUS)),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _turned(cls, context: DragContext) -> float | None:
        """
        Adds up how far the pointer has gone around the pivot on the screen,
        clockwise, so a drag can go round more than once.

        Args:
            context: The handle, the rays and the pointer positions. Its state
                keeps the angle so far between moves.

        Returns:
            The angle in degrees, or None while the pointer is too close to the
            pivot.

        """
        state = context.state
        if "last_angle" not in state:
            start_angle = cls._screen_angle(
                pointer=context.start_pointer,
                pivot=context.pivot_on_screen,
            )
            if start_angle is None:
                return None
            state["last_angle"] = start_angle
            state["turned"] = 0.0

        angle = cls._screen_angle(
            pointer=context.pointer,
            pivot=context.pivot_on_screen,
        )
        if angle is None:
            return None

        # -- Only the change since the last move, brought within half a turn,
        # -- so crossing from +180 to -180 does not jump
        step = (angle - state["last_angle"] + 180.0) % 360.0 - 180.0
        state["turned"] += step
        state["last_angle"] = angle
        return state["turned"]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _screen_angle(cls, pointer: np.ndarray, pivot: np.ndarray) -> float | None:
        """
        Gives the angle of the pointer around the pivot on the screen. The
        screen's y goes down, so the angle grows clockwise.

        Args:
            pointer: The pointer, in logical pixels.
            pivot: The pivot, in logical pixels.

        Returns:
            The angle in degrees, or None when the pointer is on the pivot.

        """
        offset = pointer - pivot
        if np.linalg.norm(offset) < _DEAD_ZONE:
            return None
        return math.degrees(math.atan2(offset[1], offset[0]))


# ----------------------------------------------------------------------------------------------------------------------
def axis_rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    """
    Builds the rotation around an axis, by Rodrigues' formula.

    Args:
        axis: The unit axis.
        degrees: How far to turn, positive being anticlockwise looking down
            the axis toward the origin.

    Returns:
        The 3x3 rotation.

    """
    x, y, z = axis
    cross = np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
    )
    radians = math.radians(degrees)
    return np.eye(3) + math.sin(radians) * cross + (1.0 - math.cos(radians)) * (cross @ cross)
