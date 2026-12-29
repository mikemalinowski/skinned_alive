"""
The pygfx shapes which more than one bone draw style uses. They are all drawn
over meshes, as bones sit inside them, and can all be clicked.
"""
from typing import Any

import numpy as np
import pygfx as gfx

import skinned_alive.viewport


# ----------------------------------------------------------------------------------------------------------------------
def build_ball(radius: float) -> gfx.Mesh:
    """
    Creates a plain ball, such as for a joint.

    Args:
        radius: The radius of the ball.

    Returns:
        The ball, at the origin.

    """
    ball = gfx.Mesh(
        gfx.sphere_geometry(radius, 12, 8),
        gfx.MeshBasicMaterial(
            depth_test=False,
            pick_write=True,
        ),
    )
    ball.render_order = skinned_alive.viewport.layers.XRAY
    return ball


# ----------------------------------------------------------------------------------------------------------------------
def build_screen_size_ball(diameter: float) -> gfx.Points:
    """
    Creates a ball which is the same size on the screen however far away it is,
    so that it can always be seen and clicked, whatever the scale of the scene.

    Args:
        diameter: How wide it is, in pixels.

    Returns:
        The ball, at the origin.

    """
    ball = gfx.Points(
        gfx.Geometry(positions=np.zeros((1, 3), dtype=np.float32)),
        gfx.PointsMaterial(
            size=diameter,
            size_space="screen",
            depth_test=False,
            pick_write=True,
        ),
    )
    ball.render_order = skinned_alive.viewport.layers.XRAY
    return ball


# ----------------------------------------------------------------------------------------------------------------------
def build_lines(thickness: float, dash_pattern: tuple = ()) -> gfx.Line:
    """
    Creates the lines from a bone to its children, which are hidden until
    place_lines is given somewhere to draw them.

    Args:
        thickness: How thick they are, in pixels.
        dash_pattern: The lengths of the dashes and the gaps, as multiples of
            the thickness, or nothing for solid lines.

    Returns:
        The lines, as one world object.

    """
    lines = gfx.Line(
        gfx.Geometry(positions=np.zeros((2, 3), dtype=np.float32)),
        gfx.LineSegmentMaterial(
            thickness=thickness,
            dash_pattern=dash_pattern,
            depth_test=False,
            pick_write=True,
        ),
    )
    lines.render_order = skinned_alive.viewport.layers.XRAY
    lines.visible = False
    return lines


# ----------------------------------------------------------------------------------------------------------------------
def place_lines(lines: gfx.Line, start: Any, ends: np.ndarray) -> None:
    """
    Draws the lines from one position to each of some others.

    Args:
        lines: The lines, from build_lines.
        start: The world position they all start from.
        ends: The world position each one ends at, with one row for each. With
            none the lines are hidden.

    """
    lines.visible = len(ends) > 0
    if not lines.visible:
        return

    # -- Each line is a pair of positions
    positions = np.empty((len(ends) * 2, 3), dtype=np.float32)
    positions[0::2] = start
    positions[1::2] = ends
    set_positions(world_object=lines, positions=positions)


# ----------------------------------------------------------------------------------------------------------------------
def set_positions(world_object: Any, positions: np.ndarray, **buffers: np.ndarray) -> None:
    """
    Changes the positions of a world object. The geometry is only replaced when
    there are more or fewer of them, as a pygfx buffer can not change size.

    Args:
        world_object: The pygfx world object.
        positions: The new positions, as float32 with one row for each.
        **buffers: Whatever else a new geometry needs to match the positions,
            such as indices.

    """
    current = world_object.geometry.positions
    if current.data.shape != positions.shape:
        world_object.geometry = gfx.Geometry(positions=positions, **buffers)
        return

    current.data[:] = positions
    current.update_full()
