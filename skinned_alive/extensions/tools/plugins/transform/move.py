"""
Moves the selection by dragging the move gizmo: along an axis by its arrow,
within a plane by its square, or across the screen by the disc in the middle. Ctrl
snaps to steps of tools.move.snap_step, in the pivot's axes.

See base.py for what the transform tools share.
"""
import numpy as np

import skinned_alive
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.extensions.tools.plugins.transform.base import (
    DragContext,
    TransformToolMixin,
    SHARED_PREFERENCES,
    closest_along_axis,
    ray_on_plane,
    snapped,
)
from skinned_alive.extensions.tools.plugins.transform.gizmos import AXIS_DIRECTIONS, MoveGizmo

# -- The axis at right angles to each plane handle
_PLANE_NORMALS = {
    "xy": "z",
    "yz": "x",
    "xz": "y",
}


# ----------------------------------------------------------------------------------------------------------------------
class MoveTool(TransformToolMixin, skinned_alive.Tool):
    """
    Moves the selection of the chosen type with a gizmo at the pivot.
    """
    identifier = "move"
    label = "Move"
    icon = resources.icon("domain_transformation")
    gizmo_class = MoveGizmo
    default_keys = ("w",)
    uses_pivot = False
    required_libraries = ["transforms", "skinning"]

    preferences = [
        *SHARED_PREFERENCES,

        # -- How far each step is when ctrl snaps
        skinned_alive.preferences.Preference(
            preference_id="tools.move.snap_step",
            label="Move Snap Step",
            default_value=0.1,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def drag_delta(self, context: DragContext) -> np.ndarray | None:
        """
        Works out how far the pointer has moved the handle: along its axis, in
        its plane, or in the plane facing the camera.

        Args:
            context: The handle, the rays and the pointer positions.

        Returns:
            The translation as a 4x4 matrix in the pivot's space, or None when
            the pointer cannot be followed, such as along an axis pointing at
            the camera.

        """
        offset = self._offset(context=context)
        if offset is None:
            return None

        if context.snap:
            offset = snapped(
                value=offset,
                step=preferences.get_preference(preference_id="tools.move.snap_step"),
            )

        delta = np.eye(4)
        delta[:3, 3] = offset
        return delta

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _offset(cls, context: DragContext) -> np.ndarray | None:
        """
        Works out how far the handle has moved, before any snapping.

        Args:
            context: The handle, the rays and the pointer positions.

        Returns:
            The offset as [x, y, z] in the pivot's space, or None.

        """
        handle = context.handle

        # -- An arrow follows the closest point on its axis to the pointer
        if handle in AXIS_DIRECTIONS:
            axis = AXIS_DIRECTIONS[handle]
            start = closest_along_axis(ray=context.start_ray, axis=axis)
            now = closest_along_axis(ray=context.ray, axis=axis)
            if start is None or now is None:
                return None
            return axis * (now - start)

        # -- A square follows the pointer across its plane, and the middle
        # -- across the plane facing the camera
        if handle in _PLANE_NORMALS:
            normal = AXIS_DIRECTIONS[_PLANE_NORMALS[handle]]
        else:
            normal = context.view_direction

        start = ray_on_plane(ray=context.start_ray, normal=normal)
        now = ray_on_plane(ray=context.ray, normal=normal)
        if start is None or now is None:
            return None

        offset = now - start

        # -- Keep a square to its plane, which rounding could leave
        if handle in _PLANE_NORMALS:
            offset = offset - normal * np.dot(offset, normal)
        return offset
