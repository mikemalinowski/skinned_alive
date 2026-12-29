"""
Shows the cells of a voxel grid in the viewports.
"""
import weakref
from typing import Any

import numpy as np
import pygfx as gfx

import skinned_alive
import skinned_alive.viewport
from . import voxels

# -- The most cells which are drawn. With more, only every nth one is.
MOST_POINTS = 300_000

SURFACE_COLOUR = (0.2, 0.5, 1.0, 0.35)
INSIDE_COLOUR = (1.0, 0.25, 0.2, 0.35)


# ----------------------------------------------------------------------------------------------------------------------
class VoxelDrawing:
    """
    Draws the filled cells as points, blue on the surface and red inside.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts with nothing drawn.

        """
        self._points: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    # ------------------------------------------------------------------------------------------------------------------
    def show(self, viewports: list, grid: voxels.VoxelGrid) -> None:
        """
        Draws a grid, in place of any other.

        Args:
            viewports: The viewports to draw it in.
            grid: The grid.

        """
        self.hide()
        positions, colours = points_of(grid=grid)
        if not len(positions):
            return
        for viewport in viewports:
            points = gfx.Points(
                gfx.Geometry(positions=positions, colors=colours),
                gfx.PointsMaterial(
                    size=grid.cell_size * 0.5,
                    size_space="world",
                    color_mode="vertex",
                    depth_test=False,
                    depth_write=False,
                    alpha_mode="blend",
                ),
            )
            points.render_order = skinned_alive.viewport.layers.XRAY
            viewport.interaction_drawn.add(points)
            viewport.request_draw()
            self._points[viewport] = points

    # ------------------------------------------------------------------------------------------------------------------
    def hide(self) -> None:
        """
        Stops drawing it.

        """
        for viewport, points in list(self._points.items()):
            if not viewport.is_closed():
                viewport.interaction_drawn.remove(points)
                viewport.request_draw()
        self._points.clear()

    # ------------------------------------------------------------------------------------------------------------------
    def viewports(self) -> list[Any]:
        """
        Gives where it is drawn.

        Returns:
            The viewports.

        """
        return list(self._points)


# ----------------------------------------------------------------------------------------------------------------------
def points_of(grid: voxels.VoxelGrid) -> tuple[np.ndarray, np.ndarray]:
    """
    Gives what to draw for a grid.

    Args:
        grid: The grid.

    Returns:
        The middle of each cell which is drawn, and its colour.

    """
    states = grid.states.reshape(-1)
    cells = np.flatnonzero(states)
    cells = cells[::max(int(np.ceil(len(cells) / MOST_POINTS)), 1)]
    is_inside = (states[cells] == voxels.INSIDE)[:, np.newaxis]
    return (
        grid.centres(cells=cells).astype(np.float32),
        np.where(is_inside, INSIDE_COLOUR, SURFACE_COLOUR).astype(np.float32),
    )
