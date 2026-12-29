"""
Shows how far through the selected polygons a tool looks for the other side.
"""
import weakref

import numpy as np
import pygfx as gfx

import skinned_alive.viewport

# -- The lines which reach the other side, and those which find nothing
FOUND_COLOUR = (0.45, 0.9, 0.45, 1.0)
MISSED_COLOUR = (1.0, 0.55, 0.15, 1.0)
LINE_THICKNESS = 1.5


# ----------------------------------------------------------------------------------------------------------------------
class DepthLines:
    """
    Draws a line inwards from the middle of each polygon, which ends where it reaches the
    other side.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts with nothing drawn.

        """
        # -- {viewport: the line which is in it}
        self._drawn: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._starts = np.zeros((0, 3))
        self._directions = np.zeros((0, 3))
        self._distances = np.zeros(0)

    # ------------------------------------------------------------------------------------------------------------------
    def show(
        self,
        viewports: list,
        starts: np.ndarray,
        directions: np.ndarray,
        distances: np.ndarray,
        depths: np.ndarray,
    ) -> None:
        """
        Draws the lines, in place of any others.

        Args:
            viewports: The viewports to draw them in.
            starts: Where each line starts, shape (L, 3).
            directions: Which way each goes, shape (L, 3).
            distances: How far the other side is from each, or infinity.
            depths: How far through to look, for each.

        """
        self.hide()
        if not len(starts):
            return
        self._starts, self._directions, self._distances = starts, directions, distances
        positions, colours = self._lines(depths=depths)
        for viewport in viewports:
            line = gfx.Line(
                gfx.Geometry(positions=positions.copy(), colors=colours.copy()),
                gfx.LineSegmentMaterial(
                    thickness=LINE_THICKNESS,
                    color_mode="vertex",
                    depth_test=False,
                    pick_write=False,
                ),
            )
            line.render_order = skinned_alive.viewport.layers.ANNOTATION
            viewport.interaction_drawn.add(line)
            viewport.request_draw()
            self._drawn[viewport] = line

    # ------------------------------------------------------------------------------------------------------------------
    def move(self, depths: np.ndarray) -> None:
        """
        Changes how far through the lines go.

        Args:
            depths: How far through to look, for each.

        """
        if not self._drawn:
            return
        positions, colours = self._lines(depths=depths)
        for viewport, line in list(self._drawn.items()):
            if viewport.is_closed():
                continue
            for buffer, values in ((line.geometry.positions, positions), (line.geometry.colors, colours)):
                buffer.data[:] = values
                buffer.update_full()
            viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def hide(self) -> None:
        """
        Stops drawing them.

        """
        for viewport, line in list(self._drawn.items()):
            if not viewport.is_closed():
                viewport.interaction_drawn.remove(line)
                viewport.request_draw()
        self._drawn.clear()

    # ------------------------------------------------------------------------------------------------------------------
    def _lines(self, depths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Works out what to draw.

        Args:
            depths: How far through to look, for each.

        Returns:
            Both ends of each line, and the colour at each end.

        """
        is_found = self._distances <= depths
        lengths = np.where(is_found, self._distances, depths)
        ends = self._starts + self._directions * lengths[:, np.newaxis]
        colours = np.where(is_found[:, np.newaxis], FOUND_COLOUR, MISSED_COLOUR)
        return (
            np.stack([self._starts, ends], axis=1).reshape(-1, 3).astype(np.float32),
            np.repeat(colours, 2, axis=0).astype(np.float32),
        )
