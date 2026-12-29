"""
Works out the first weights of a mesh from how far its vertices are from each joint. This
runs in the background, so it only uses arrays and never the scene.
"""
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from . import voxels

# -- Nothing is closer to a joint than this, as distances are divided by
SHORTEST = 1e-6


# ----------------------------------------------------------------------------------------------------------------------
class Shape(NamedTuple):
    """
    A mesh and some joints in the world at rest.
    """
    positions: np.ndarray

    # -- Wound so that they face the way the normals of the mesh do
    triangles: np.ndarray

    # -- For each joint, the lines from its head to each of its children's, shape
    # -- (N, 2, 3). A joint with none is one line with no length.
    segments: list[np.ndarray]

    # -- The most joints a vertex may have
    limit: int

    # ------------------------------------------------------------------------------------------------------------------
    def diagonal(self) -> float:
        """
        Gives the size of the mesh, from one corner of its bounds to the other.

        Returns:
            The length.

        """
        return float(np.linalg.norm(np.ptp(self.positions, axis=0)))


# ----------------------------------------------------------------------------------------------------------------------
class Solved(NamedTuple):
    """
    The weights which were worked out.
    """
    # -- One row per vertex and one column per joint
    rows: np.ndarray

    # -- How many vertices no joint reached, which went to their nearest
    unreached: int

    # -- How many took the nearest vertex, as the surface was too far away
    far: int = 0

    # -- What to keep for the next solve, for a voxel solve
    cache: "VoxelCache | None" = None


# ----------------------------------------------------------------------------------------------------------------------
class VoxelCache(NamedTuple):
    """
    The slow part of a voxel solve, and what it was made from.
    """
    shape: Shape
    resolution: int
    grid: voxels.VoxelGrid

    # -- None when only the grid was asked for
    distances: np.ndarray | None

    # ------------------------------------------------------------------------------------------------------------------
    def has_grid_for(self, shape: Shape, resolution: int) -> bool:
        """
        Says whether the grid can be used again.

        Args:
            shape: What is being solved.
            resolution: How many cells are along the longest side.

        Returns:
            True if it can.

        """
        return (
            resolution == self.resolution
            and np.array_equal(shape.positions, self.shape.positions)
            and np.array_equal(shape.triangles, self.shape.triangles)
        )

    # ------------------------------------------------------------------------------------------------------------------
    def has_distances_for(self, shape: Shape, resolution: int) -> bool:
        """
        Says whether the distances can be used again.

        Args:
            shape: What is being solved.
            resolution: How many cells are along the longest side.

        Returns:
            True if they can.

        """
        return (
            self.distances is not None
            and self.has_grid_for(shape=shape, resolution=resolution)
            and len(shape.segments) == len(self.shape.segments)
            and all(map(np.array_equal, shape.segments, self.shape.segments))
        )


# ----------------------------------------------------------------------------------------------------------------------
def linear_distance(shape: Shape, falloff: float, report: Callable[[float], None]) -> Solved:
    """
    Weights each vertex by how far it is from each joint, straight through the air.

    Args:
        shape: The mesh and the joints.
        falloff: How quickly a joint loses its hold. Higher is stiffer.
        report: Called with how much is done. It raises to stop.

    Returns:
        The weights.

    """
    distances = np.maximum(joint_distances(points=shape.positions, segments=shape.segments, report=report), SHORTEST)

    # -- Against the nearest joint, so that no power is too large to hold
    scores = (distances.min(axis=1, keepdims=True) / distances) ** falloff
    return strongest(shape=shape, scores=scores)


# ----------------------------------------------------------------------------------------------------------------------
def geodesic_voxel(
    shape: Shape,
    resolution: int,
    alpha: float,
    cache: VoxelCache | None,
    report: Callable[[float], None],
) -> Solved:
    """
    Weights each vertex by how far it is from each joint through the inside of the mesh
    (Dionne and de Lasa, Geodesic Voxel Binding for Production Character Meshes, 2013).

    Args:
        shape: The mesh and the joints.
        resolution: How many cells are along the longest side.
        alpha: From 0 to 1. Higher takes less from distant joints.
        cache: What the last solve kept, or None.
        report: Called with how much is done. It raises to stop.

    Returns:
        The weights.

    """
    if cache is None or not cache.has_distances_for(shape=shape, resolution=resolution):
        cache = voxel_grid(
            shape=shape,
            resolution=resolution,
            cache=cache,
            report=lambda done: report(done * 0.3),
        )
        cache = cache._replace(
            shape=shape,
            distances=voxels.distances_inside(
                grid=cache.grid,
                points=shape.positions,
                segments=shape.segments,
                report=lambda done: report(0.3 + done * 0.7),
            ),
        )

    # -- By the diagonal of the bounds, so that alpha does the same at any scale. The
    # -- proof of concept used their volume, which does not.
    reached = np.isfinite(cache.distances)
    nearness = np.clip(np.where(reached, cache.distances, 0.0) / shape.diagonal(), SHORTEST, 1.0)
    scores = np.where(reached, (1.0 / ((1.0 - alpha) * nearness + alpha * nearness ** 2)) ** 2, 0.0)
    return strongest(shape=shape, scores=scores)._replace(cache=cache)


# ----------------------------------------------------------------------------------------------------------------------
def voxel_grid(
    shape: Shape,
    resolution: int,
    cache: VoxelCache | None,
    report: Callable[[float], None],
) -> VoxelCache:
    """
    Fills a grid with a mesh, unless that has been done already.

    Args:
        shape: The mesh.
        resolution: How many cells are along the longest side.
        cache: What the last solve kept, or None.
        report: Called with how much is done. It raises to stop.

    Returns:
        The grid, with no distances.

    """
    if cache is not None and cache.has_grid_for(shape=shape, resolution=resolution):
        return cache
    return VoxelCache(
        shape=shape,
        resolution=resolution,
        grid=voxels.build_grid(
            positions=shape.positions,
            triangles=shape.triangles,
            resolution=resolution,
            report=report,
        ),
        distances=None,
    )


# ----------------------------------------------------------------------------------------------------------------------
def joint_distances(
    points: np.ndarray,
    segments: list[np.ndarray],
    report: Callable[[float], None] | None = None,
) -> np.ndarray:
    """
    Measures how far points are from each joint, in a straight line.

    Args:
        points: The points, shape (P, 3).
        segments: The lines of each joint.
        report: Called with how much is done, or None.

    Returns:
        The distances, shape (P, number of joints).

    """
    distances = np.full((len(points), len(segments)), np.inf)
    for column, lines in enumerate(segments):
        for start, end in lines:
            along = end - start
            length = float(along @ along)
            places = np.clip((points - start) @ along / length, 0.0, 1.0) if length > 0.0 else np.zeros(len(points))
            offsets = points - start - places[:, np.newaxis] * along
            distances[:, column] = np.minimum(distances[:, column], np.linalg.norm(offsets, axis=1))
        if report is not None:
            report((column + 1) / len(segments))
    return distances


# ----------------------------------------------------------------------------------------------------------------------
def strongest(shape: Shape, scores: np.ndarray) -> Solved:
    """
    Keeps the joints with the highest scores on each vertex, and makes them add up to one.
    A vertex with none goes to its nearest joint.

    Args:
        shape: The mesh and the joints.
        scores: One row per vertex and one column per joint.

    Returns:
        The weights.

    """
    rows = np.array(scores, dtype=np.float64)
    if rows.shape[1] > shape.limit:
        dropped = np.argpartition(rows, -shape.limit, axis=1)[:, :-shape.limit]
        np.put_along_axis(rows, dropped, 0.0, axis=1)

    totals = rows.sum(axis=1)
    unreached = np.flatnonzero(totals <= 0.0)
    if len(unreached):
        nearest = joint_distances(points=shape.positions[unreached], segments=shape.segments).argmin(axis=1)
        rows[unreached, nearest] = 1.0
        totals[unreached] = 1.0
    return Solved(
        rows=(rows / totals[:, np.newaxis]).astype(np.float32),
        unreached=len(unreached),
    )
