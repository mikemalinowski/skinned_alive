"""
MeshData, the numbers which describe a mesh held as numpy arrays, and functions
which work things out from its faces: triangles, edges and normals.

MeshData is a type in the same way Vector3 or Matrix4 are, so anything can use
it: the mesh trait stores it, deformers change it, drawables read it. See the
mesh trait for the layout and terms used. Nothing here needs pygfx.
"""
import numpy as np
from numpy.typing import NDArray

from ..vector import normalised

# ----------------------------------------------------------------------------------------------------------------------
class MeshData:
    """
    The numbers which describe a mesh, as numpy arrays

        positions             : (vertices, 3)   float64
        face_vertex_counts    : (faces,)        int32
        face_offsets          : (faces,)        int32, first corner of each face
        face_material_indices : (faces,)        int32
        face_vertex_indices   : (corners,)      int32
        corner_normals        : (corners, 3)    float64
        uv_sets               : {name: (corners, 2)} float64

    A corner normal or uv which has not been set is stored as NaN.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Creates empty data, with no vertices, faces or uv sets.

        """
        # -- Per vertex
        self.positions: NDArray[np.float64] = np.zeros((0, 3), dtype=np.float64)

        # -- Per face
        self.face_vertex_counts: NDArray[np.int32] = np.zeros(0, dtype=np.int32)
        self.face_offsets: NDArray[np.int32] = np.zeros(0, dtype=np.int32)
        self.face_material_indices: NDArray[np.int32] = np.zeros(0, dtype=np.int32)

        # -- Per corner
        self.face_vertex_indices: NDArray[np.int32] = np.zeros(0, dtype=np.int32)
        self.corner_normals: NDArray[np.float64] = self.unset(count=0, size=3)
        self.uv_sets: dict[str, NDArray[np.float64]] = {}

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def unset(count: int, size: int) -> NDArray[np.float64]:
        """
        Returns an array of count vectors which have not been given a value.

        Args:
            count: The number of vectors.
            size: The number of values in each vector.

        Returns:
            A (count, size) float64 array filled with NaN.

        """
        return np.full((count, size), np.nan, dtype=np.float64)

    # ------------------------------------------------------------------------------------------------------------------
    def deformable_copy(self) -> "MeshData":
        """
        Returns data which a deformer can safely change. The positions and
        corner normals are copies. Everything else is shared with this mesh to
        avoid the cost of copying it, and is read-only.

        Returns:
            A new MeshData.

        """
        # -- The parts a deformer may change are copied
        result = MeshData()
        result.positions = self.positions.copy()
        result.corner_normals = self.corner_normals.copy()

        # -- Everything else is shared, but locked so it cannot be changed by mistake
        result.face_vertex_counts = self._read_only(array=self.face_vertex_counts)
        result.face_offsets = self._read_only(array=self.face_offsets)
        result.face_material_indices = self._read_only(array=self.face_material_indices)
        result.face_vertex_indices = self._read_only(array=self.face_vertex_indices)
        result.uv_sets = {
            name: self._read_only(array=uvs)
            for name, uvs in self.uv_sets.items()
        }
        return result

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _read_only(array: NDArray) -> NDArray:
        """
        Returns a read-only view of the given array.

        Args:
            array: The array to view.

        Returns:
            A view which shares the values of the array but cannot be written to.

        """
        # -- A view shares its values with the array, but can be locked without
        # -- locking the array itself
        view = array.view()
        view.flags.writeable = False
        return view


# ----------------------------------------------------------------------------------------------------------------------
def triangulate(mesh_data: MeshData) -> NDArray[np.uint32]:
    """
    Splits each face of the mesh data into a fan of triangles.

    Args:
        mesh_data: The MeshData to triangulate.

    Returns:
        A (triangles, 3) array of corner ids.

    """
    counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
    offsets = np.asarray(mesh_data.face_offsets, dtype=np.int64)

    # -- A face with n corners makes n - 2 triangles, and anything smaller
    # -- makes none
    triangle_counts = np.maximum(counts - 2, 0)
    total = int(triangle_counts.sum())
    if total == 0:
        return np.zeros((0, 3), dtype=np.uint32)

    face_ids = np.repeat(np.arange(len(counts)), triangle_counts)

    # -- Which triangle of its face each one is, 0 for the first
    starts = np.cumsum(triangle_counts) - triangle_counts
    within = np.arange(total) - np.repeat(starts, triangle_counts)

    # -- Every triangle of the fan shares the first corner of its face
    first = offsets[face_ids]
    second = first + within + 1
    return np.stack([first, second, second + 1], axis=1).astype(np.uint32)


# ----------------------------------------------------------------------------------------------------------------------
def following_corners(mesh_data: MeshData) -> NDArray[np.int64]:
    """
    Gives the next corner round the face of every corner, wrapping the last
    corner of each face back to its first.

    Args:
        mesh_data: The MeshData whose faces to use.

    Returns:
        A (corners,) array of corner ids.

    """
    counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
    offsets = np.asarray(mesh_data.face_offsets, dtype=np.int64)

    following = np.arange(len(mesh_data.face_vertex_indices)) + 1
    if len(counts):
        following[offsets + counts - 1] = offsets
    return following


# ----------------------------------------------------------------------------------------------------------------------
def polygon_edges(
    mesh_data: MeshData,
    face_visibility: NDArray[np.bool_] | None = None,
) -> NDArray[np.int64]:
    """
    Gives every edge of the polygons once, as the topology was built rather
    than as it is triangulated, so a quad has four edges and not five.

    Args:
        mesh_data: The MeshData whose faces to use.
        face_visibility: Whether to use each face, or None to use all of them.

    Returns:
        An (edges, 2) array of vertex ids, the lower id first.

    """
    corner_vertices = np.asarray(mesh_data.face_vertex_indices, dtype=np.int64)
    if len(corner_vertices) == 0:
        return np.zeros((0, 2), dtype=np.int64)

    # -- Each corner and the next one round its face make an edge. Faces
    # -- which share an edge give it twice, so sort each pair and keep one.
    pairs = np.stack(
        [
            corner_vertices,
            corner_vertices[following_corners(mesh_data=mesh_data)],
        ],
        axis=1,
    )
    if face_visibility is not None:
        pairs = pairs[np.repeat(face_visibility, mesh_data.face_vertex_counts)]
    pairs.sort(axis=1)
    return np.unique(pairs, axis=0)


# ----------------------------------------------------------------------------------------------------------------------
def face_normals(mesh_data: MeshData, positions: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Works out a unit normal for every face, using Newell's method so that faces
    which are not flat still get a sensible normal.

    Args:
        mesh_data: The MeshData whose faces to use.
        positions: The (vertices, 3) positions to work the normals out from.

    Returns:
        A (faces, 3) array of unit normals.

    """
    counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
    offsets = np.asarray(mesh_data.face_offsets, dtype=np.int64)
    if len(counts) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    corner_vertices = np.asarray(mesh_data.face_vertex_indices, dtype=np.int64)
    following = following_corners(mesh_data=mesh_data)

    # -- Each edge adds its part of Newell's sum, and the parts are then
    # -- totalled per face
    p = positions[corner_vertices]
    q = positions[corner_vertices[following]]
    contributions = np.stack(
        [
            (p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2]),
            (p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0]),
            (p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]),
        ],
        axis=1,
    )

    return normalised(vectors=np.add.reduceat(contributions, offsets, axis=0))
