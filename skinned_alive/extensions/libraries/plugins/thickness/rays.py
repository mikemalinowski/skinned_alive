"""
Finds the first triangle each of many rays goes through.
"""
import numpy as np

# -- How many rays are followed at once, so that no table is too large
RAYS_AT_ONCE = 4096

# -- How many steps along each axis triangles are sorted by, as a power of two
GRID_BITS = 10


# ----------------------------------------------------------------------------------------------------------------------
class RayCaster:
    """
    Some triangles in a tree of boxes, where each box holds two smaller ones, so that a
    ray only has to be tried with the few triangles near it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, corners: np.ndarray, groups: np.ndarray):
        """
        Builds the tree.

        Args:
            corners: The corners of the triangles, shape (T, 3, 3).
            groups: A number for each triangle, such as the polygon it is part of. A ray
                can leave out one group, which is what it starts on.

        """
        # -- Neighbours in this order are close together, so they share a small box
        order = _along_curve(points=corners.mean(axis=1))
        self._corners = corners[order]
        self._groups = groups[order]
        self._order = order

        # -- The boxes of each level, from the one around everything to one for each
        # -- triangle. The two in box n of a level are 2n and 2n + 1 of the next.
        lows, highs = self._corners.min(axis=1), self._corners.max(axis=1)
        self._levels = [(lows, highs)]
        while len(lows) > 1:
            if len(lows) % 2:
                lows, highs = np.vstack([lows, lows[-1:]]), np.vstack([highs, highs[-1:]])
            lows = np.minimum(lows[::2], lows[1::2])
            highs = np.maximum(highs[::2], highs[1::2])
            self._levels.insert(0, (lows, highs))

        # -- A box with no size could be missed through rounding
        self._margin = 1e-7 * float(np.ptp(corners.reshape(-1, 3), axis=0).max()) if len(corners) else 0.0

    # ------------------------------------------------------------------------------------------------------------------
    def cast(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        left_out: np.ndarray,
        reach: float = np.inf,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Follows rays to the first triangle each goes through, from either side of it.

        Args:
            origins: Where each starts, shape (R, 3).
            directions: Which way each goes, of length one, shape (R, 3).
            left_out: The group each ray goes straight through.
            reach: How far to follow them, which is much quicker when it is short.

        Returns:
            The triangle of each ray, or -1, and how far away it is, or infinity.

        """
        triangles = np.full(len(origins), -1, dtype=np.int64)
        distances = np.full(len(origins), np.inf)
        if not len(self._corners):
            return triangles, distances
        for start in range(0, len(origins), RAYS_AT_ONCE):
            block = slice(start, start + RAYS_AT_ONCE)
            triangles[block], distances[block] = self._cast_block(
                origins=origins[block],
                directions=directions[block],
                left_out=left_out[block],
                reach=reach,
            )
        return triangles, distances

    # ------------------------------------------------------------------------------------------------------------------
    def _cast_block(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        left_out: np.ndarray,
        reach: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Follows a few rays, see cast.

        Args:
            origins: Where each starts.
            directions: Which way each goes.
            left_out: The group each ray goes straight through.
            reach: How far to follow them.

        Returns:
            The triangle of each ray, and how far away it is.

        """
        inverses = 1.0 / np.where(np.abs(directions) < 1e-12, 1e-12, directions)

        # -- Pairs of a ray and a box it may go through, one level after another
        rays, boxes = np.arange(len(origins)), np.zeros(len(origins), dtype=np.int64)
        for index, (lows, highs) in enumerate(self._levels):
            if index:
                rays, boxes = np.repeat(rays, 2), (boxes[:, np.newaxis] * 2 + [0, 1]).ravel()
                is_there = boxes < len(lows)
                rays, boxes = rays[is_there], boxes[is_there]
            first = (lows[boxes] - self._margin - origins[rays]) * inverses[rays]
            second = (highs[boxes] + self._margin - origins[rays]) * inverses[rays]
            enters = np.minimum(first, second).max(axis=1)
            leaves = np.maximum(first, second).min(axis=1)
            is_through = (leaves >= enters) & (leaves >= 0.0) & (enters <= reach)
            rays, boxes = rays[is_through], boxes[is_through]

        # -- The boxes of the last level are the triangles
        is_other = self._groups[boxes] != left_out[rays]
        rays, boxes = rays[is_other], boxes[is_other]
        along = _distances(
            origins=origins[rays],
            directions=directions[rays],
            corners=self._corners[boxes],
        )
        is_hit = (along > self._margin) & (along <= reach)
        rays, boxes, along = rays[is_hit], boxes[is_hit], along[is_hit]

        triangles = np.full(len(origins), -1, dtype=np.int64)
        distances = np.full(len(origins), np.inf)
        order = np.lexsort((along, rays))
        hit_rays, firsts = np.unique(rays[order], return_index=True)
        triangles[hit_rays] = self._order[boxes[order][firsts]]
        distances[hit_rays] = along[order][firsts]
        return triangles, distances


# ----------------------------------------------------------------------------------------------------------------------
def _along_curve(points: np.ndarray) -> np.ndarray:
    """
    Sorts points along a line which winds through all of space, so that those which are
    close together are mostly close in the order (a Morton order).

    Args:
        points: The points, shape (P, 3).

    Returns:
        The order.

    """
    if not len(points):
        return np.zeros(0, dtype=np.int64)
    low, size = points.min(axis=0), np.maximum(np.ptp(points, axis=0).max(), 1e-300)
    cells = ((points - low) / size * (2 ** GRID_BITS - 1)).astype(np.int64)
    codes = np.zeros(len(points), dtype=np.int64)
    for bit in range(GRID_BITS):
        for axis in range(3):
            codes |= ((cells[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.argsort(codes, kind="stable")


# ----------------------------------------------------------------------------------------------------------------------
def _distances(origins: np.ndarray, directions: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    Works out where each ray goes through its triangle (Moller and Trumbore).

    Args:
        origins: Where each ray starts, shape (N, 3).
        directions: Which way each goes, shape (N, 3).
        corners: One triangle for each, shape (N, 3, 3).

    Returns:
        How far along the ray it is, which is below 0 for one behind it, or minus infinity
        for a ray which misses.

    """
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    across = np.cross(directions, second)
    scale = np.einsum("nd,nd->n", first, across)
    is_flat = np.abs(scale) < 1e-300
    inverse = 1.0 / np.where(is_flat, 1.0, scale)
    away = origins - corners[:, 0]
    of_first = np.einsum("nd,nd->n", away, across) * inverse
    beside = np.cross(away, first)
    of_second = np.einsum("nd,nd->n", directions, beside) * inverse

    # -- With a little to spare, so that no ray slips between two triangles
    is_inside = (of_first >= -1e-9) & (of_second >= -1e-9) & (of_first + of_second <= 1.0 + 1e-9) & ~is_flat
    return np.where(is_inside, np.einsum("nd,nd->n", second, beside) * inverse, -np.inf)
