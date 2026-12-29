"""
Scales the selection by dragging the scale gizmo: along an axis by its line or
dot, along two axes equally by the triangle between them, or along every axis at
once by the disc in the middle, dragging right to grow and left to shrink. Ctrl
snaps the scale to steps of tools.scale.snap_step.

Scaling several items along axes which are not their own would shear them,
which a transform cannot hold, so each comes out with the nearest scale and
rotation instead.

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
    closest_along_axis,
    ray_on_plane,
    snapped,
)
from skinned_alive.extensions.tools.plugins.transform.gizmos import AXIS_DIRECTIONS, ScaleGizmo

# -- How many pixels across the screen double, or halve, a uniform scale
_PIXELS_PER_DOUBLING = 100.0

# -- The smallest scale a drag gives, so nothing is flattened to nothing
_SMALLEST_SCALE = 1e-3


# ----------------------------------------------------------------------------------------------------------------------
class ScaleTool(TransformToolMixin, skinned_alive.Tool):
    """
    Scales the selection of the chosen type with a gizmo at the pivot.
    """
    identifier = "scale"
    label = "Scale"
    icon = resources.icon("scale")
    gizmo_class = ScaleGizmo
    default_keys = ("r",)
    required_libraries = ["transforms", "skinning"]

    preferences = [
        *SHARED_PREFERENCES,

        # -- How far apart the scales are when ctrl snaps
        skinned_alive.preferences.Preference(
            preference_id="tools.scale.snap_step",
            label="Scale Snap Step",
            default_value=0.1,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def drag_delta(self, context: DragContext) -> np.ndarray | None:
        """
        Works out the scale a drag gives: how far along its axis the pointer
        now is compared with where it started, how far out in the plane of a
        triangle, or how far across the screen it has moved for the disc in the
        middle.

        Args:
            context: The handle, the rays and the pointer positions.

        Returns:
            The scale as a 4x4 matrix in the pivot's space, or None when the
            pointer cannot be followed.

        """
        if context.handle in AXIS_DIRECTIONS:
            axis = AXIS_DIRECTIONS[context.handle]
            factor = self._axis_factor(context=context, axis=axis)
            if factor is None:
                return None
            scale = np.ones(3)
            scale[np.argmax(axis)] = self._finished(factor=factor, snap=context.snap)

        elif len(context.handle) == 2:
            halfway = AXIS_DIRECTIONS[context.handle[0]] + AXIS_DIRECTIONS[context.handle[1]]
            factor = self._plane_factor(context=context, halfway=halfway)
            if factor is None:
                return None
            scale = np.where(halfway > 0.0, self._finished(factor=factor, snap=context.snap), 1.0)

        else:
            across = context.pointer[0] - context.start_pointer[0]
            factor = math.pow(2.0, across / _PIXELS_PER_DOUBLING)
            scale = np.full(3, self._finished(factor=factor, snap=context.snap))

        return np.diag(np.append(scale, 1.0))

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _axis_factor(cls, context: DragContext, axis: np.ndarray) -> float | None:
        """
        Works out the scale along an axis: where the pointer is along it now,
        over where it was when the drag started.

        Args:
            context: The handle, the rays and the pointer positions.
            axis: The axis's unit direction.

        Returns:
            The scale, or None when the drag started on the pivot itself or
            the axis points at the camera.

        """
        start = closest_along_axis(ray=context.start_ray, axis=axis)
        now = closest_along_axis(ray=context.ray, axis=axis)
        if start is None or now is None or abs(start) < 1e-9:
            return None
        return now / start

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _plane_factor(cls, context: DragContext, halfway: np.ndarray) -> float | None:
        """
        Works out the scale of a triangle: how far out the pointer is along the line
        halfway between its axes, over how far it was when the drag started.

        Args:
            context: The handle, the rays and the pointer positions.
            halfway: The two axes added together.

        Returns:
            The scale, or None when the plane is seen edge on.

        """
        normal = 1.0 - halfway
        start = ray_on_plane(ray=context.start_ray, normal=normal)
        now = ray_on_plane(ray=context.ray, normal=normal)
        if start is None or now is None or abs(start @ halfway) < 1e-9:
            return None
        return float(now @ halfway) / float(start @ halfway)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _finished(cls, factor: float, snap: bool) -> float:
        """
        Snaps a scale when asked to, and keeps it from reaching zero.

        Args:
            factor: The scale.
            snap: True to snap to tools.scale.snap_step.

        Returns:
            The scale to use.

        """
        if snap:
            factor = float(
                snapped(
                    value=factor,
                    step=preferences.get_preference(preference_id="tools.scale.snap_step"),
                ),
            )

        if abs(factor) < _SMALLEST_SCALE:
            return _SMALLEST_SCALE if factor >= 0.0 else -_SMALLEST_SCALE
        return factor
