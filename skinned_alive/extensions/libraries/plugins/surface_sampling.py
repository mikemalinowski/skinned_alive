"""
Finds what is at a point on another mesh, or on the other side of the same one, so that
weights can be taken from it.
"""
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial import cKDTree

import skinned_alive

# -- How many of the nearest triangles, or of the nearest vertices of a point cloud, are
# -- looked at for each point
NEIGHBOURS = 8

# -- How many points are worked out at once, so that no table is as large as a mesh
BLOCK_SIZE = 4096


# ----------------------------------------------------------------------------------------------------------------------
class Samples(NamedTuple):
    """
    What some points were matched with: a few vertices of the source each, and how much
    of each one there is, which adds up to one.
    """
    vertices: np.ndarray
    factors: np.ndarray

    # -- How far each point is from what it was matched with
    distances: np.ndarray

    # ------------------------------------------------------------------------------------------------------------------
    def blended(self, rows: np.ndarray) -> np.ndarray:
        """
        Blends something each vertex of the source has, such as its weights.

        Args:
            rows: One row per vertex of the source.

        Returns:
            One row per point.

        """
        result = np.zeros((len(self.vertices), rows.shape[1]))
        for start in range(0, len(result), BLOCK_SIZE):
            block = slice(start, start + BLOCK_SIZE)
            result[block] = np.einsum("pk,pkb->pb", self.factors[block], rows[self.vertices[block]])
        return result


# ----------------------------------------------------------------------------------------------------------------------
class SurfaceSource:
    """
    The shape which is sampled. What makes searching it quick is only built once, so
    keep one for every mesh which takes from it.

    Make one with SurfaceSamplingLibrary.mesh_source or SurfaceSamplingLibrary.source.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, positions: np.ndarray, triangles: np.ndarray):
        """
        Prepares a shape.

        Args:
            positions: Where its vertices are, shape (V, 3).
            triangles: The vertices of its triangles, shape (T, 3).

        """
        self.positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        self.triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        self.normals = triangle_normals(positions=self.positions, triangles=self.triangles)
        self._vertex_tree = cKDTree(self.positions) if len(self.positions) else None

        bounds = np.ptp(self.positions, axis=0) if len(self.positions) else np.zeros(3)
        self.size = float(bounds.max())
        self.diagonal = float(np.linalg.norm(bounds))
        if not len(self.triangles):
            return

        self._centre_tree = cKDTree(self.positions[self.triangles].mean(axis=1))

        # -- The triangles of each vertex, one vertex after another. Only vertices with
        # -- a triangle are searched for one.
        corners = self.triangles.ravel()
        self._touching = np.argsort(corners, kind="stable") // 3
        self._touching_counts = np.bincount(corners, minlength=len(self.positions))
        self._touching_starts = np.cumsum(self._touching_counts) - self._touching_counts
        self._used = np.unique(corners)
        self._used_tree = cKDTree(self.positions[self._used])

    # ------------------------------------------------------------------------------------------------------------------
    def nearest_vertices(self, points: np.ndarray) -> Samples:
        """
        Matches each point with the nearest vertex.

        Args:
            points: The points, shape (P, 3).

        Returns:
            The samples.

        """
        distances, vertices = self._vertex_tree.query(points)
        return Samples(
            vertices=vertices.reshape(-1, 1),
            factors=np.ones((len(points), 1)),
            distances=distances,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def nearby_vertices(self, points: np.ndarray, normals: np.ndarray | None) -> Samples:
        """
        Matches each point with the vertices nearest to it, by one over the square of
        how far each one is.

        Args:
            points: The points, shape (P, 3).
            normals: Which way each one faces, to leave out what faces the other way,
                or None to use everything.

        Returns:
            The samples.

        """
        count = min(NEIGHBOURS, len(self.positions))
        distances, vertices = self._vertex_tree.query(points, k=count)
        distances, vertices = distances.reshape(-1, count), vertices.reshape(-1, count)
        is_used = np.ones(vertices.shape, dtype=bool)
        if normals is not None:
            vertex_normals = summed_normals(
                normals=self.normals,
                triangles=self.triangles,
                vertex_count=len(self.positions),
            )
            is_used = np.einsum("pkc,pc->pk", vertex_normals[vertices], normals) >= 0.0
            is_used |= ~is_used.any(axis=1, keepdims=True)

        # -- A point on a vertex takes that one alone, as it would be divided by zero
        is_on_vertex = distances[:, 0] <= 1e-9 * self.diagonal
        factors = np.where(is_used, 1.0 / np.maximum(distances, 1e-150) ** 2, 0.0)
        factors[is_on_vertex] = np.eye(1, count)
        return Samples(
            vertices=vertices,
            factors=factors / factors.sum(axis=1, keepdims=True),
            distances=distances[:, 0],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def nearest_surface(self, points: np.ndarray, normals: np.ndarray | None) -> Samples:
        """
        Matches each point with the closest point on the triangles.

        Args:
            points: The points, shape (P, 3).
            normals: Which way each one faces, to leave out what faces the other way,
                or None to use everything.

        Returns:
            The samples, of the three corners of a triangle. Without any triangles it is
            the nearest vertex.

        """
        if not len(self.triangles):
            return self.nearest_vertices(points=points)

        owners, candidates = self._candidates(points=points)
        corners = self.positions[self.triangles[candidates]]
        factors = closest_on_triangles(points=points[owners], corners=corners)
        distances = np.linalg.norm(
            np.einsum("ck,ckd->cd", factors, corners) - points[owners],
            axis=1,
        )

        # -- One which faces away only counts when nothing else is there, or when the
        # -- point is on it
        is_away = np.zeros(len(owners), dtype=bool)
        if normals is not None:
            is_away = np.einsum("cd,cd->c", self.normals[candidates], normals[owners]) < 0.0
            is_away &= distances > 1e-6 * max(self.size, 1.0)

        # -- The first of each point's candidates once they are in order
        order = np.lexsort((distances, is_away, owners))
        best = order[np.searchsorted(owners[order], np.arange(len(points)))]
        return Samples(
            vertices=self.triangles[candidates[best]],
            factors=factors[best],
            distances=distances[best],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _candidates(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Gathers the triangles which may be closest to each point. Those with the nearest
        centres are not enough where triangles are long and thin, so everything touching
        the nearest vertex is looked at too.

        Args:
            points: The points.

        Returns:
            Which point each candidate is for, and its triangle.

        """
        count = min(NEIGHBOURS, len(self.triangles))
        _, by_centre = self._centre_tree.query(points, k=count)
        _, nearest = self._used_tree.query(points)
        nearest = self._used[nearest]

        # -- Each vertex has its own number of triangles
        counts = self._touching_counts[nearest]
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        by_vertex = self._touching[np.repeat(self._touching_starts[nearest], counts) + within]
        indices = np.arange(len(points))
        return (
            np.concatenate([np.repeat(indices, count), np.repeat(indices, counts)]),
            np.concatenate([np.asarray(by_centre).ravel(), by_vertex]),
        )


# ----------------------------------------------------------------------------------------------------------------------
class SurfaceSamplingLibrary(skinned_alive.Library):
    """
    Matches points with a mesh in one of three ways. Everything is in world space at
    rest, so how the bones are posed makes no difference.

        library = skinned_alive.library("surface_sampling")
        source = library.mesh_source(mesh)
        samples = library.sample(source, positions, normals, method="surface")
        rows = samples.blended(rows=weights_of_the_source)
    """
    identifier = "surface_sampling"
    required_libraries = ["skinning"]

    # -- {what is stored: what is shown}
    METHODS = {
        "surface": "Surface",
        "point_cloud": "Point Cloud",
        "closest_vertex": "Closest Vertex",
    }

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def source(positions: np.ndarray, triangles: np.ndarray) -> SurfaceSource:
        """
        Prepares a shape which may not be in the scene.

        Args:
            positions: Where its vertices are, shape (V, 3).
            triangles: The vertices of its triangles, shape (T, 3).

        Returns:
            The source.

        """
        return SurfaceSource(positions=positions, triangles=triangles)

    # ------------------------------------------------------------------------------------------------------------------
    def mesh_source(self, mesh: Any) -> SurfaceSource:
        """
        Prepares a mesh.

        Args:
            mesh: The mesh item.

        Returns:
            The source.

        """
        return SurfaceSource(
            positions=skinned_alive.library("skinning").rest_positions(mesh=mesh),
            triangles=self.triangles(mesh=mesh),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def triangles(mesh: Any) -> np.ndarray:
        """
        Splits the faces of a mesh into triangles, each from its first corner.

        Args:
            mesh: The mesh item.

        Returns:
            The vertices of each one, shape (T, 3), which go round it anticlockwise when
            it is seen in the world from the front.

        """
        mesh_data = mesh.trait("mesh").get_mesh_data()
        corners = skinned_alive.lib.types.mesh.triangulate(mesh_data=mesh_data)
        triangles = np.asarray(mesh_data.face_vertex_indices, dtype=np.int64)[corners].reshape(-1, 3)

        # -- A mesh which is mirrored by its scale is turned inside out
        matrix = mesh.trait("transform").base_world_matrix().raw()
        return triangles[:, ::-1] if np.linalg.det(matrix[:3, :3]) < 0.0 else triangles

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def vertex_normals(source: SurfaceSource) -> np.ndarray:
        """
        Gives which way each vertex of a shape faces, which is the average of the
        triangles round it by their area.

        Args:
            source: The shape.

        Returns:
            The normals, shape (V, 3), which are zero for a vertex with no triangles.

        """
        normals = summed_normals(
            normals=source.normals,
            triangles=source.triangles,
            vertex_count=len(source.positions),
        )
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        return np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0.0)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def sample(
        source: SurfaceSource,
        points: np.ndarray,
        normals: np.ndarray | None = None,
        method: str = "surface",
        on_progress: Callable[[float], None] | None = None,
    ) -> Samples:
        """
        Matches points with a shape.

        Args:
            source: The shape, which must have vertices.
            points: The points, shape (P, 3).
            normals: Which way each one faces, so that a sleeve does not take from the
                arm inside it, or None to use what faces the other way as well.
            method: One of METHODS.
            on_progress: Called with how much is done, from 0 to 1. It may raise to stop.

        Returns:
            The samples.

        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        parts = []
        for block in _blocks(count=len(points)):
            block_normals = None if normals is None else normals[block]
            if method == "surface":
                part = source.nearest_surface(points=points[block], normals=block_normals)
            elif method == "point_cloud":
                part = source.nearby_vertices(points=points[block], normals=block_normals)
            else:
                part = source.nearest_vertices(points=points[block])
            parts.append(part)
            if on_progress is not None:
                on_progress(min(block.stop / max(len(points), 1), 1.0))
        return Samples(*[
            np.concatenate(columns)
            for columns in zip(*parts)
        ])

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def normalised(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Makes each row of weights add up to one.

        Args:
            rows: The weights.

        Returns:
            The rows, and which of them have any weight. The others are left as zeros,
            and should not be written.

        """
        totals = rows.sum(axis=1, keepdims=True)
        has_weight = totals[:, 0] > 1e-6
        return np.divide(rows, totals, out=np.zeros_like(rows), where=totals > 1e-6), has_weight


# ----------------------------------------------------------------------------------------------------------------------
def closest_on_triangles(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    Finds the closest point on each triangle, by which of its corners, edges or middle it
    is nearest to (Ericson, Real-Time Collision Detection, 5.1.5).

    Args:
        points: One point for each triangle, shape (N, 3).
        corners: The triangles, shape (N, 3, 3).

    Returns:
        How much of each corner there is, shape (N, 3).

    """
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    ab, ac = b - a, c - a
    d1, d2 = _dot(ab, points - a), _dot(ac, points - a)
    d3, d4 = _dot(ab, points - b), _dot(ac, points - b)
    d5, d6 = _dot(ab, points - c), _dot(ac, points - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    along_ab = _ratio(d1, d1 - d3)
    along_ac = _ratio(d2, d2 - d6)
    along_bc = _ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    total = va + vb + vc
    zero, one = np.zeros(len(points)), np.ones(len(points))

    # -- The first of these which is true is where it is, and otherwise it is inside
    regions = [
        (d1 <= 0.0) & (d2 <= 0.0),
        (d3 >= 0.0) & (d4 <= d3),
        (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0),
        (d6 >= 0.0) & (d5 <= d6),
        (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0),
        (va <= 0.0) & (d4 >= d3) & (d5 >= d6),
    ]
    of_b = np.select(regions, [zero, one, along_ab, zero, zero, 1.0 - along_bc], _ratio(vb, total))
    of_c = np.select(regions, [zero, zero, zero, one, along_ac, along_bc], _ratio(vc, total))

    # -- Rounding on a triangle with no area must not give a point off it
    factors = np.clip(np.column_stack([1.0 - of_b - of_c, of_b, of_c]), 0.0, 1.0)
    return factors / factors.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------------------------------------------------
def triangle_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """
    Gives which way triangles face.

    Args:
        positions: Where the vertices are.
        triangles: The vertices of each triangle.

    Returns:
        The normals, whose lengths are twice the areas.

    """
    corners = positions[triangles]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


# ----------------------------------------------------------------------------------------------------------------------
def summed_normals(normals: np.ndarray, triangles: np.ndarray, vertex_count: int) -> np.ndarray:
    """
    Adds up the normals of the triangles round each vertex.

    Args:
        normals: One per triangle.
        triangles: The vertices of each triangle.
        vertex_count: How many vertices there are.

    Returns:
        One per vertex.

    """
    corners = triangles.ravel()
    return np.column_stack(
        [
            np.bincount(corners, weights=np.repeat(normals[:, axis], 3), minlength=vertex_count)
            for axis in range(3)
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def _dot(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """
    Gives the dot product of each pair of rows.

    Args:
        first: Some rows.
        second: As many more.

    Returns:
        One number per row.

    """
    return np.einsum("ij,ij->i", first, second)


# ----------------------------------------------------------------------------------------------------------------------
def _ratio(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """
    Divides, giving zero where that is not possible.

    Args:
        part: What to divide.
        whole: What to divide it by.

    Returns:
        The ratios.

    """
    return np.divide(part, whole, out=np.zeros_like(part), where=whole != 0.0)


# ----------------------------------------------------------------------------------------------------------------------
def _blocks(count: int) -> Iterator[slice]:
    """
    Splits a number of points into blocks.

    Args:
        count: How many points there are.

    Yields:
        The blocks, of which there is always one.

    """
    for start in range(0, max(count, 1), BLOCK_SIZE):
        yield slice(start, start + BLOCK_SIZE)
