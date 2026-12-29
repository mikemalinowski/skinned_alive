"""
What the plugins which work with positions on the screen share.
"""
from typing import Any

import numpy as np

import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class ScreenSpaceLibrary(skinned_alive.Library):
    """
    Goes between the world and the screen of a viewport. Screen positions are in
    logical pixels from the top left corner, as those of pointer events are.
    """
    identifier = "screen_space"

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def to_screen(viewport: Any, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Gives where world positions are on the screen.

        Args:
            viewport: The viewport.
            positions: The world positions, shape (N, 3).

        Returns:
            The screen positions, shape (N, 2), and whether each is in front of the
            camera. One which is not has no sensible screen position.

        """
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        homogeneous = np.column_stack([positions, np.ones(len(positions))])
        clip = homogeneous @ np.asarray(viewport.camera.camera_matrix, dtype=np.float64).T

        # -- Depth starts at 0 at the near plane, which is what tells for an
        # -- orthographic camera
        in_front = (clip[:, 3] > 1e-9) & (clip[:, 2] >= 0.0)
        device = clip[:, :2] / np.where(in_front, clip[:, 3], 1.0)[:, np.newaxis]
        size = np.asarray(viewport.renderer.logical_size, dtype=np.float64)
        return (device * (1.0, -1.0) + 1.0) * 0.5 * size, in_front

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def from_screen(viewport: Any, positions: np.ndarray, depth: float = 0.5) -> np.ndarray:
        """
        Gives world positions which are seen at some places on the screen, such as
        to draw a line there.

        Args:
            viewport: The viewport.
            positions: The screen positions, shape (N, 2).
            depth: How deep they are, from 0.0 at the near plane to 1.0 at the far.

        Returns:
            The world positions, shape (N, 3).

        """
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        size = np.maximum(np.asarray(viewport.renderer.logical_size, dtype=np.float64), 1.0)
        device = (positions / size * 2.0 - 1.0) * (1.0, -1.0)
        clip = np.column_stack([device, np.full(len(device), depth), np.ones(len(device))])
        world = clip @ np.linalg.inv(np.asarray(viewport.camera.camera_matrix, dtype=np.float64)).T
        return world[:, :3] / world[:, 3:4]

    # ------------------------------------------------------------------------------------------------------------------
    def ray(self, viewport: Any, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Gives the ray from the camera through a place on the screen.

        Args:
            viewport: The viewport.
            x: The x position.
            y: The y position.

        Returns:
            Where it starts, on the near plane, and its unit direction.

        """
        near = self.from_screen(viewport=viewport, positions=[[x, y]], depth=0.0)[0]
        far = self.from_screen(viewport=viewport, positions=[[x, y]], depth=1.0)[0]
        direction = far - near
        return near, direction / np.linalg.norm(direction)

    # ------------------------------------------------------------------------------------------------------------------
    def units_per_pixel(self, viewport: Any, positions: np.ndarray) -> np.ndarray:
        """
        Gives how far one pixel is in the world at some positions, so that something
        can be drawn the same size however far away it is.

        Args:
            viewport: The viewport.
            positions: The world positions, shape (N, 3).

        Returns:
            The distance at each, shape (N,), which is 0 behind the camera.

        """
        _, in_front = self.to_screen(viewport=viewport, positions=positions)
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        right = np.asarray(viewport.camera.world.right, dtype=np.float64)
        beside, _ = self.to_screen(viewport=viewport, positions=positions + right)
        here, _ = self.to_screen(viewport=viewport, positions=positions)
        pixels = np.linalg.norm(beside - here, axis=1)
        return np.where(in_front & (pixels > 0.0), 1.0 / np.maximum(pixels, 1e-12), 0.0)
