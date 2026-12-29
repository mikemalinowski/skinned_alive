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
def triangulate(mesh_data: MeshData, fan: NDArray[np.uint32] | None = None) -> NDArray[np.uint32]:
    """
    Splits each face of the mesh data into triangles. A face is a fan from its
    first corner, unless that would go outside a face which has a corner pointing
    inwards. Such a face is cut to stay within its outline.

    The cut depends on the positions, so it can change as a mesh deforms. Which
    triangles belong to which face never does: they are in the order of the faces,
    two fewer for each than it has corners.

    Args:
        mesh_data: The MeshData to triangulate.
        fan: What fan_triangles gives for these faces, to save working it out again
            each time the points move. It is not changed.

    Returns:
        A (triangles, 3) array of corner ids, which is the fan itself if no face had
        to be cut another way.

    """
    if fan is None:
        fan = fan_triangles(mesh_data=mesh_data)

    # -- A triangle on its own cannot be cut any other way
    counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
    if not len(fan) or counts.max() < 4:
        return fan

    quad_rows, quad_cuts = _recut_quads(mesh_data=mesh_data)
    larger_rows, larger_cuts = _recut_larger_faces(mesh_data=mesh_data, fan=fan)
    if not len(quad_rows) and not len(larger_rows):
        return fan

    triangles = fan.copy()
    triangles[quad_rows] = quad_cuts
    triangles[larger_rows] = larger_cuts
    return triangles


# ----------------------------------------------------------------------------------------------------------------------
def fan_triangles(mesh_data: MeshData) -> NDArray[np.uint32]:
    """
    Splits each face of the mesh data into a fan of triangles from its first corner,
    whatever its shape.

    Args:
        mesh_data: The MeshData to split.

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
    within = np.arange(total) - np.repeat(_first_triangles(counts=counts), triangle_counts)

    # -- Every triangle of the fan shares the first corner of its face
    first = offsets[face_ids]
    second = first + within + 1
    return np.stack([first, second, second + 1], axis=1).astype(np.uint32)


# ----------------------------------------------------------------------------------------------------------------------
def _first_triangles(counts: NDArray[np.int64]) -> NDArray[np.int64]:
    """
    Gives where the triangles of each face start.

    Args:
        counts: How many corners each face has.

    Returns:
        A (faces,) array of positions within the triangles.

    """
    triangle_counts = np.maximum(counts - 2, 0)
    return np.cumsum(triangle_counts) - triangle_counts


# ----------------------------------------------------------------------------------------------------------------------
def _recut_quads(mesh_data: MeshData) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """
    Cuts the quads whose fan folds back over itself along their other diagonal.

    Args:
        mesh_data: The MeshData whose faces to use.

    Returns:
        (the triangles which are different, the three corner ids of each).

    """
    counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
    corners = np.asarray(mesh_data.face_offsets, dtype=np.int64)[counts == 4]
    positions = np.asarray(mesh_data.positions, dtype=np.float64)
    vertices = np.asarray(mesh_data.face_vertex_indices)
    first = positions.take(vertices[corners], axis=0)
    a, b, c = [
        positions.take(vertices[corners + i], axis=0) - first
        for i in (1, 2, 3)
    ]

    # -- This is the dot product of the normals of the two triangles. It runs each time
    # -- the points move, and leaves next to none of the quads for what follows.
    opposition = np.einsum("ij,ij->i", a, b) * np.einsum("ij,ij->i", b, c)
    opposition -= np.einsum("ij,ij->i", a, c) * np.einsum("ij,ij->i", b, b)
    is_opposed = opposition < 0.0
    corners = corners[is_opposed]

    # -- Both cuts of each, as (quads, cuts, triangles, corners)
    cuts = corners[:, np.newaxis, np.newaxis, np.newaxis] + np.array([
        [[0, 1, 2], [0, 2, 3]],
        [[1, 2, 3], [1, 3, 0]],
    ])
    normals = _triangle_normals(points=positions, triangles=vertices[cuts.reshape(-1, 3)]).reshape(-1, 2, 2, 3)

    # -- The normals of a cut add up to the normal of the quad, whichever cut it is. A
    # -- triangle which faces away from its quad lies outside the outline.
    facing = normals[:, 0].sum(axis=1)
    is_folded = (np.einsum("ijkl,il->ijk", normals, facing) < 0.0).any(axis=2)
    is_better = is_folded[:, 0] & ~is_folded[:, 1]

    rows = _first_triangles(counts=counts)[counts == 4][is_opposed][is_better]
    return np.stack([rows, rows + 1], axis=1).ravel(), cuts[is_better, 1].reshape(-1, 3)


# ----------------------------------------------------------------------------------------------------------------------
def _recut_larger_faces(
    mesh_data: MeshData,
    fan: NDArray[np.uint32],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """
    Cuts the faces with more than four corners whose fan folds back over itself
    another way. There are many ways to, so each is done on its own.

    Args:
        mesh_data: The MeshData whose faces to use.
        fan: The fan of every face.

    Returns:
        (the triangles which are different, the three corner ids of each).

    """
    counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
    offsets = np.asarray(mesh_data.face_offsets, dtype=np.int64)
    faces = np.flatnonzero(counts > 4)
    if not len(faces):
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.int64)

    # -- The normals of the triangles add up to the normal of their face, and one which
    # -- faces away from it lies outside the outline
    is_larger = np.repeat(counts > 4, np.maximum(counts - 2, 0))
    owners = np.repeat(np.arange(len(faces)), counts[faces] - 2)
    positions = np.asarray(mesh_data.positions, dtype=np.float64)
    vertices = np.asarray(mesh_data.face_vertex_indices)
    normals = _triangle_normals(points=positions, triangles=vertices[fan[is_larger]])
    facing = np.add.reduceat(normals, _first_triangles(counts=counts[faces]), axis=0)
    is_folded = np.einsum("ij,ij->i", normals, facing[owners]) < 0.0

    starts = _first_triangles(counts=counts)
    rows, cuts = [np.zeros(0, dtype=np.int64)], [np.zeros((0, 3), dtype=np.int64)]
    for folded in np.unique(owners[is_folded]):
        face = faces[folded]
        corners = np.arange(offsets[face], offsets[face] + counts[face])
        rows.append(starts[face] + np.arange(counts[face] - 2))
        cuts.append(corners[_clip_ears(points=positions[vertices[corners]], facing=facing[folded])])
    return np.concatenate(rows), np.concatenate(cuts)


# ----------------------------------------------------------------------------------------------------------------------
def _triangle_normals(points: NDArray[np.float64], triangles: NDArray[np.int64]) -> NDArray[np.float64]:
    """
    Works out the normal of each triangle, as long as twice its area.

    Args:
        points: The (points, 3) positions.
        triangles: The (triangles, 3) ids of the points of each.

    Returns:
        A (triangles, 3) array of normals.

    """
    first = points[triangles[:, 0]]
    a = points[triangles[:, 1]] - first
    b = points[triangles[:, 2]] - first

    # -- Written out, as np.cross is several times slower
    return np.stack(
        [
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ],
        axis=1,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _clip_ears(points: NDArray[np.float64], facing: NDArray[np.float64]) -> NDArray[np.int64]:
    """
    Cuts one face into triangles by taking off a corner at a time, each time one
    which points outwards and whose triangle has no other corner in it.

    Args:
        points: The (corners, 3) positions round the face.
        facing: The normal of the face, of any length.

    Returns:
        A (corners - 2, 3) array of positions within points.

    """
    # -- Look straight at the face, along whichever axis it faces the most, so that
    # -- it goes round anticlockwise
    axis = int(np.argmax(np.abs(facing)))
    flat = points[:, [(axis + 1) % 3, (axis + 2) % 3]]
    if facing[axis] < 0.0:
        flat = flat[:, ::-1]
    flat = flat.tolist()

    def _turn(a: int, b: int, c: int) -> float:
        """
        Gives twice the area of a triangle, which is negative if it is clockwise.

        """
        (ax, ay), (bx, by), (cx, cy) = flat[a], flat[b], flat[c]
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _is_clear(a: int, b: int, c: int) -> bool:
        """
        Says whether no other corner which is left is in the triangle.

        """
        return not any(
            _turn(a, b, other) >= 0.0 and _turn(b, c, other) >= 0.0 and _turn(c, a, other) >= 0.0
            for other in left
            if other not in (a, b, c) and flat[other] not in (flat[a], flat[b], flat[c])
        )

    left = list(range(len(flat)))
    triangles = []
    while len(left) > 3:
        ears = [
            (left[i - 1], left[i], left[(i + 1) % len(left)])
            for i in range(len(left))
        ]

        # -- A face which crosses itself can run out of ears, and then the corner
        # -- which points outwards the most does the least harm
        clear_ears = (
            ear
            for ear in ears
            if _turn(*ear) > 0.0 and _is_clear(*ear)
        )
        ear = next(clear_ears, None)
        if ear is None:
            ear = max(ears, key=lambda corners: _turn(*corners))
        triangles.append(ear)
        left.remove(ear[1])

    triangles.append(tuple(left))
    return np.array(triangles, dtype=np.int64)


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
