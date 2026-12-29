"""
Mesh trait, describing polygonal geometry as an indexed mesh.

Layout (the same flat layout used by USD, FBX and Blender):

    vertex_positions    = [[x, y, z], ...]          # one per vertex
    face_vertex_counts  = [4, 4, 3]                  # corners per face
    face_vertex_indices = [0, 1, 2, 3,  1, 4, 5, 2,  2, 5, 6]

Terms:
    * Vertex : a point, its id is its index into vertex_positions.
    * Face   : a polygon, its id is its index into face_vertex_counts.
    * Corner : one entry in face_vertex_indices (a "face-vertex" in Maya or
               a "loop" in Blender). Its id is its index into that list.
               Normals and uvs are stored per corner so a vertex can have a
               different value in each face it touches (hard edges, seams).
    * Edge   : derived from the faces, never stored. An edge is the pair of
               vertex ids (low, high) of two neighbouring corners in a face.
               Edge ids follow the order edges are first found when walking
               the faces, so they are stable while the topology is unchanged.

Faces wind counter-clockwise when looking at their front, so the face
normal follows the right-hand rule.

Materials are stored as slots, with each face holding the index of the
slot it uses. Slots never move, a material which has been deleted leaves
its slot as None so that face indices remain valid.

Positions are held twice. The vertex positions are the rest shape, which is
what gets modelled and what deformers read. The deformed positions are the
result of the deformers, and are what should be drawn or exported. Normals
are computed from the rest shape, and deformers can turn them to follow the deformed one.

The numbers are held in numpy arrays by MeshData, which lives in
skinned_alive.lib so that anything can use it. The methods of the trait take
and return plain python values, so numpy is only seen by code which asks for it.
"""
import bisect
import math
import weakref
from collections.abc import Sequence
from typing import Any

import numpy as np
import signalling
from numpy.typing import NDArray

import skinned_alive
from skinned_alive import resources
from skinned_alive.lib import MeshData
from . import ui


# ----------------------------------------------------------------------------------------------------------------------
class MeshTrait(skinned_alive.ItemTrait):
    """
    Gives an item polygonal geometry, held as an indexed mesh. See the top of
    this module for the layout and terms used.
    """

    identifier = 'mesh'
    icon = resources.icon("mesh")

    required_traits = [
        "hierarchical",
        "transform",
    ]

    default_uv_set = "map1"

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates an empty mesh, with no materials and no deformed data.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(MeshTrait, self).__init__(*args, **kwargs)

        # -- Emitted, before changed, when something a deformer reads is edited:
        # -- the positions, normals or topology of the rest shape. It is not
        # -- emitted when only the deformed data is set, so a deformer stack can
        # -- listen to it without hearing its own result.
        self.shape_changed = signalling.WeakSignal()

        # -- Emitted when vertices are hidden or shown. The shape is the same, so
        # -- neither of the signals above are.
        self.vertex_visibility_changed = signalling.WeakSignal()

        # -- The rest shape, faces, normals and uvs
        self._data: MeshData = MeshData()

        # -- Whether each vertex is visible, or None when all of them are. It is
        # -- part of how the mesh is looked at rather than of the mesh, so it is
        # -- not saved and can not be undone.
        self._vertex_visibility: NDArray[np.bool_] | None = None

        # -- The result of the deformers, or None when there is no result for
        # -- the current rest shape
        self._deformed_data: MeshData | None = None

        # -- Collection of weakref materials, indexed by slot
        self._materials = []

        # -- Edges and adjacency, built on demand from the faces
        self._topology_cache = None

        # -- The rest shape and the deformed shape, for other items to read.
        # -- Both are read-only: the rest shape is edited through the methods
        # -- of this trait, and the deformed shape comes from the deformers.
        self.declare_parameter(
            label="mesh",
            parameter_type="mesh",
            readonly=self._get_mesh_parameter,
        )
        self.declare_parameter(
            label="deformed_mesh",
            parameter_type="mesh",
            readonly=self._get_deformed_mesh_parameter,
        )

        # -- Every edit, to either shape, emits changed
        self.changed.connect(self._on_mesh_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self) -> ui.MeshMaterialsWidget:
        """
        Gives the materials of the mesh as a widget.

        Returns:
            A new MeshMaterialsWidget for this mesh.

        """
        return ui.MeshMaterialsWidget(mesh=self)

    # -- Parameters
    # ------------------------------------------------------------------------------------------------------------------
    def _get_mesh_parameter(self, time: int = None) -> MeshData:
        """
        Returns a copy of the rest shape, for the mesh parameter.

        Args:
            time: The time to read the value at.

        Returns:
            The rest shape.

        """
        return self.get_mesh_data()

    # ------------------------------------------------------------------------------------------------------------------
    def _get_deformed_mesh_parameter(self, time: int = None) -> MeshData:
        """
        Returns a copy of the deformed shape, for the deformed_mesh parameter.

        Args:
            time: The time to read the value at.

        Returns:
            The deformed shape, or the rest shape when there is no deformer.

        """
        return self.get_deformed_data()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_mesh_changed(self, *args: Any) -> None:
        """
        Tells everything reading the mesh parameters that they have changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.parameter("mesh").notify_changed()
        self.parameter("deformed_mesh").notify_changed()

    # -- Counts
    # ------------------------------------------------------------------------------------------------------------------
    def vertex_count(self) -> int:
        """
        Returns the number of vertices.

        Returns:
            The number of vertices as an int.

        """
        return len(self._data.positions)

    # ------------------------------------------------------------------------------------------------------------------
    def face_count(self) -> int:
        """
        Returns the number of faces.

        Returns:
            The number of faces as an int.

        """
        return len(self._data.face_vertex_counts)

    # ------------------------------------------------------------------------------------------------------------------
    def corner_count(self) -> int:
        """
        Returns the number of corners. This is the sum of the corners of
        every face, e.g. 11 for two quads and a triangle.

        Returns:
            The number of corners as an int.

        """
        return len(self._data.face_vertex_indices)

    # ------------------------------------------------------------------------------------------------------------------
    def edge_count(self) -> int:
        """
        Returns the number of unique edges. An edge shared by two faces is
        only counted once.

        Returns:
            The number of edges as an int.

        """
        return len(self._topology()["edges"])

    # -- Building
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add vertex")
    def add_vertex(self, position: Sequence[float]) -> int:
        """
        Adds a vertex to the rest shape. This clears the deformed positions.

        Args:
            position: The position of the vertex as [x, y, z].

        Returns:
            The vertex id of the new vertex as an int.

        """
        positions = np.vstack([self._data.positions, self._to_vector(value=position, size=3)])
        self._replace_data(
            data=self._changed_data(positions=positions),
            deformed_data=None,
        )
        return self.vertex_count() - 1

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add face")
    def add_face(self, vertex_ids: Sequence[int], material_index: int = 0) -> int:
        """
        Adds a polygon from a list of vertex ids, given counter-clockwise
        when looking at its front.

            mesh.add_face([0, 1, 2, 3])  ->  0

        Args:
            vertex_ids: The vertex ids of the face, in winding order.
            material_index: The material slot the face uses.

        Returns:
            The face id of the new face as an int.

        """
        # -- Validate everything before changing anything
        vertex_ids = [
            int(vertex_id)
            for vertex_id in vertex_ids
        ]
        self._validate_face(vertex_ids=vertex_ids)

        material_index = self._validate_material_index(index=material_index)

        old = self._data
        face_id = self.face_count()
        corner_count = len(vertex_ids)

        # -- New corners have no normal or uv until they are given one
        data = self._changed_data(
            face_offsets=self._extended(array=old.face_offsets, values=[self.corner_count()]),
            face_vertex_counts=self._extended(array=old.face_vertex_counts, values=[corner_count]),
            face_material_indices=self._extended(array=old.face_material_indices, values=[material_index]),
            face_vertex_indices=self._extended(array=old.face_vertex_indices, values=vertex_ids),
            corner_normals=np.vstack([old.corner_normals, old.unset(count=corner_count, size=3)]),
            uv_sets={
                name: np.vstack([uvs, old.unset(count=corner_count, size=2)])
                for name, uvs in old.uv_sets.items()
            },
        )

        # -- No vertex has moved, so the deformed positions are kept
        self._replace_data(
            data=data,
            deformed_data=self._refreshed_deformed_data(data=data),
        )
        return face_id

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set topology")
    def set_topology(
        self,
        vertex_positions: Sequence[Sequence[float]],
        face_vertex_counts: Sequence[int],
        face_vertex_indices: Sequence[int],
        material_indices: Sequence[int] | None = None,
    ) -> None:
        """
        Replaces the whole mesh in one go using the flat layout. This
        clears all normals, uvs and deformed positions.

        Args:
            vertex_positions: The position of every vertex as [x, y, z].
            face_vertex_counts: The number of corners in each face.
            face_vertex_indices: The vertex id of every corner, face by face.
            material_indices: The material slot of each face. Every face uses
                slot 0 if this is not given.

        """
        vertex_positions = self._to_vectors(values=vertex_positions, size=3)
        face_vertex_counts = [
            int(count)
            for count in face_vertex_counts
        ]
        face_vertex_indices = [
            int(vertex_id)
            for vertex_id in face_vertex_indices
        ]

        # -- The faces must use exactly the corners which were given
        if sum(face_vertex_counts) != len(face_vertex_indices):
            raise ValueError(
                f"face_vertex_counts add up to {sum(face_vertex_counts)} corners "
                f"but face_vertex_indices has {len(face_vertex_indices)}"
            )

        if material_indices is None:
            material_indices = [0] * len(face_vertex_counts)

        if len(material_indices) != len(face_vertex_counts):
            raise ValueError("material_indices must have one entry per face")

        # -- Validate every face before changing anything, noting the first
        # -- corner of each as we go
        offsets = []
        offset = 0
        for count in face_vertex_counts:
            offsets.append(offset)
            self._validate_face(
                vertex_ids=face_vertex_indices[offset:offset + count],
                vertex_count=len(vertex_positions),
            )
            offset += count

        material_indices = [
            self._validate_material_index(index=index)
            for index in material_indices
        ]

        # -- Build the new data from scratch, so it starts with no uv sets
        data = MeshData()
        data.positions = vertex_positions
        data.face_vertex_counts = np.array(face_vertex_counts, dtype=np.int32)
        data.face_offsets = np.array(offsets, dtype=np.int32)
        data.face_material_indices = np.array(material_indices, dtype=np.int32)
        data.face_vertex_indices = np.array(face_vertex_indices, dtype=np.int32)
        data.corner_normals = data.unset(count=len(face_vertex_indices), size=3)
        self._replace_data(data=data, deformed_data=None)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set faces")
    def set_faces(
        self,
        vertex_positions: Sequence[Sequence[float]],
        faces: Sequence[Sequence[int]],
        material_indices: Sequence[int] | None = None,
    ) -> None:
        """
        Replaces the whole mesh from a list of vertex id lists, one list per
        face, e.g. [[0, 1, 2, 3], [1, 4, 5, 2], [2, 5, 6]]

        Args:
            vertex_positions: The position of every vertex as [x, y, z].
            faces: The vertex ids of each face, in winding order.
            material_indices: The material slot of each face. Every face uses
                slot 0 if this is not given.

        """
        # -- Flatten the faces into the layout set_topology takes
        faces = [
            list(face)
            for face in faces
        ]
        self.set_topology(
            vertex_positions=vertex_positions,
            face_vertex_counts=[
                len(face)
                for face in faces
            ],
            face_vertex_indices=[
                vertex_id
                for face in faces
                for vertex_id in face
            ],
            material_indices=material_indices,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set mesh data")
    def set_mesh_data(self, mesh_data: MeshData) -> None:
        """
        Replaces the whole mesh in one go: positions, faces, material slots of
        the faces, normals and uvs. This is for importers, as setting normals
        and uvs one corner at a time is slow. It clears the deformed positions,
        and the materials themselves are left alone.

        The arrays are copied, and the face offsets are worked out from the
        counts. Normals are used as they are, so they should be unit length.

        Args:
            mesh_data: The new mesh. A ValueError or IndexError is raised, and
                nothing changes, if its faces are not valid or its arrays do
                not match each other.

        """
        data = MeshData()
        data.positions = self._to_vectors(values=mesh_data.positions, size=3)
        data.face_vertex_counts = np.array(mesh_data.face_vertex_counts, dtype=np.int32)
        data.face_vertex_indices = np.array(mesh_data.face_vertex_indices, dtype=np.int32)
        data.face_material_indices = np.array(mesh_data.face_material_indices, dtype=np.int32)
        data.corner_normals = self._to_vectors(values=mesh_data.corner_normals, size=3)
        data.uv_sets = {
            name: self._to_vectors(values=uvs, size=2)
            for name, uvs in mesh_data.uv_sets.items()
        }

        # -- The first corner of each face follows from the counts
        counts = data.face_vertex_counts
        data.face_offsets = (np.cumsum(counts) - counts).astype(np.int32)

        corner_count = len(data.face_vertex_indices)
        if counts.sum() != corner_count:
            raise ValueError(f"The faces have {counts.sum()} corners but there are {corner_count} vertex indices")

        if len(data.face_material_indices) != len(counts):
            raise ValueError("face_material_indices must have one entry per face")

        if (data.face_material_indices < 0).any():
            raise ValueError("Material indices cannot be negative")

        for label, values in {"corner_normals": data.corner_normals, **data.uv_sets}.items():
            if len(values) != corner_count:
                raise ValueError(f"{label} must have one entry per corner, {corner_count}, not {len(values)}")

        for offset, count in zip(data.face_offsets.tolist(), counts.tolist()):
            self._validate_face(
                vertex_ids=data.face_vertex_indices[offset:offset + count].tolist(),
                vertex_count=len(data.positions),
            )

        self._replace_data(data=data, deformed_data=None)

    # -- Vertices
    # ------------------------------------------------------------------------------------------------------------------
    def get_vertex_positions(self) -> list[list[float]]:
        """
        Returns the rest position of every vertex, indexed by vertex id. The
        result is a copy, so changing it does not change the mesh.

            [[x, y, z], [x, y, z], ...]

            e.g. [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]

        Returns:
            A list of [x, y, z] lists.

        """
        return self._data.positions.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set vertex positions")
    def set_vertex_positions(self, positions: Sequence[Sequence[float]]) -> None:
        """
        Sets the rest position of every vertex at once, taking the same
        layout that get_vertex_positions returns. This clears the deformed
        positions.

            [[x, y, z], [x, y, z], ...]

        The number of positions must match vertex_count(), as this moves
        the existing vertices rather than changing the topology.

        Args:
            positions: The new position of every vertex.

        """
        positions = self._validate_positions(positions=positions)
        self._replace_data(
            data=self._changed_data(positions=positions),
            deformed_data=None,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def get_vertex_position(self, vertex_id: int) -> list[float]:
        """
        Returns the rest position of a single vertex as a copy

            [x, y, z]

        Args:
            vertex_id: The vertex to read.

        Returns:
            The position as an [x, y, z] list.

        """
        return self._data.positions[vertex_id].tolist()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set vertex position")
    def set_vertex_position(self, vertex_id: int, position: Sequence[float]) -> None:
        """
        Sets the rest position of a single vertex. This clears the deformed
        positions.

        Args:
            vertex_id: The vertex to move.
            position: The new position as [x, y, z].

        """
        self._set_vertex_row(
            vertex_id=int(vertex_id),
            position=self._to_vector(value=position, size=3),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def get_deformed_positions(self) -> list[list[float]]:
        """
        Returns the deformed position of every vertex as a copy, in the same
        layout as get_vertex_positions. This is the rest shape if the mesh
        has not been deformed since it was last edited. Out of date deformer
        stacks are evaluated first.

        Returns:
            A list of [x, y, z] lists.

        """
        self._evaluate_deformer_stacks()
        if self._deformed_data is None:
            return self.get_vertex_positions()
        return self._deformed_data.positions.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    def set_deformed_positions(self, positions: Sequence[Sequence[float]]) -> None:
        """
        Sets the deformed position of every vertex, leaving the rest shape
        as it is. The number of positions must match vertex_count().

        Args:
            positions: The deformed position of every vertex.

        """
        data = self._data.deformable_copy()
        data.positions = self._validate_positions(positions=positions)
        self._deformed_data = data
        self.changed.emit()

    # -- Visibility
    # ------------------------------------------------------------------------------------------------------------------
    def set_visible_vertices(self, vertex_ids: Sequence[int] | None) -> None:
        """
        Hides every vertex apart from those given, and with them each face which
        uses a hidden vertex. This is only about what is seen and worked on: it is
        not saved, is not an undo step, and every vertex is visible again when the
        vertices or faces of the mesh change.

        Args:
            vertex_ids: The vertices to leave visible, which can be none of them,
                or None for all of them.

        """
        visibility = None
        if vertex_ids is not None:
            visibility = np.zeros(self.vertex_count(), dtype=bool)
            visibility[np.asarray(vertex_ids, dtype=np.int64)] = True

            # -- Hiding nothing is the same as all of them being visible
            if visibility.all():
                visibility = None

        if visibility is None and self._vertex_visibility is None:
            return

        self._vertex_visibility = visibility
        self.vertex_visibility_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def has_hidden_vertices(self) -> bool:
        """
        Returns whether any vertex is hidden.

        Returns:
            True if set_visible_vertices left some out.

        """
        return self._vertex_visibility is not None

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_visibility(self) -> NDArray[np.bool_]:
        """
        Returns whether each vertex is visible. Anything which draws vertices, or
        lets the user point at them, should leave out those which are not.

        Returns:
            A (vertices,) array of bools, which can be changed freely.

        """
        if self._vertex_visibility is None:
            return np.ones(self.vertex_count(), dtype=bool)
        return self._vertex_visibility.copy()

    # ------------------------------------------------------------------------------------------------------------------
    def face_visibility(self) -> NDArray[np.bool_]:
        """
        Returns whether each face is visible, which is when all of its vertices are.

        Returns:
            A (faces,) array of bools, which can be changed freely.

        """
        data = self._data
        if self._vertex_visibility is None or not self.face_count():
            return np.ones(self.face_count(), dtype=bool)
        return np.logical_and.reduceat(
            self._vertex_visibility[data.face_vertex_indices],
            data.face_offsets,
        )

    # -- Mesh data, for deformers and anything else which works with numpy
    # ------------------------------------------------------------------------------------------------------------------
    def get_mesh_data(self) -> MeshData:
        """
        Returns the rest shape as a MeshData. Its positions and normals are
        copies which can be changed freely, and the rest of it is read-only.

        Returns:
            A MeshData of the rest shape.

        """
        return self._data.deformable_copy()

    # ------------------------------------------------------------------------------------------------------------------
    def get_deformed_data(self) -> MeshData:
        """
        The same as get_mesh_data, but for the result of the deformers. This is
        the rest shape if the mesh has not been deformed since it was last
        edited.

        Any deformer stack below the mesh which is out of date is evaluated
        first, so whoever asks (the viewport, an exporter, picking) gets the
        current shape.

        Returns:
            A MeshData of the deformed shape.

        """
        self._evaluate_deformer_stacks()
        return (self._deformed_data or self._data).deformable_copy()

    # ------------------------------------------------------------------------------------------------------------------
    def _evaluate_deformer_stacks(self) -> None:
        """
        Evaluates every deformer stack directly below the mesh which is out of
        date, so the deformed data is current before it is read.

        """
        # -- Evaluating only does work when something the stack depends on
        # -- has changed since it last ran
        for child in self.item().children():
            if child.has_trait("deformer_stack"):
                child.trait("deformer_stack").ensure_evaluated()

    # ------------------------------------------------------------------------------------------------------------------
    def set_deformed_data(self, mesh_data: MeshData) -> None:
        """
        Sets the result of the deformers, leaving the rest shape as it is. Only
        the positions and corner normals are used, as deformers cannot change
        anything else.

        Args:
            mesh_data: The deformed data, such as from get_mesh_data after the
                deformers have run on it.

        """
        if mesh_data.corner_normals.shape != self._data.corner_normals.shape:
            raise ValueError(
                f"Expected corner normals of shape {self._data.corner_normals.shape}, "
                f"got {mesh_data.corner_normals.shape}"
            )

        # -- Take only the positions and normals, sharing everything else with
        # -- the rest shape
        data = self._data.deformable_copy()
        data.positions = self._validate_positions(positions=mesh_data.positions)
        data.corner_normals = self._to_vectors(values=mesh_data.corner_normals, size=3)
        self._deformed_data = data
        self.changed.emit()

    # -- Faces and corners
    # ------------------------------------------------------------------------------------------------------------------
    def face_vertex_counts(self) -> list[int]:
        """
        Returns the number of corners in each face, indexed by face id

            [4, 4, 3]       # two quads and a triangle

        Returns:
            A list of ints.

        """
        return self._data.face_vertex_counts.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    def face_vertex_indices(self) -> list[int]:
        """
        Returns the vertex id of every corner, indexed by corner id. Use
        face_vertex_counts to split it back into faces.

            [0, 1, 2, 3,  1, 4, 5, 2,  2, 5, 6]
             -- face 0 -- -- face 1 -- face 2

        Returns:
            A list of ints.

        """
        return self._data.face_vertex_indices.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    def faces(self) -> list[list[int]]:
        """
        Returns the vertex ids of every face, indexed by face id

            [[0, 1, 2, 3], [1, 4, 5, 2], [2, 5, 6]]

        Returns:
            A list of vertex id lists.

        """
        return [
            self.face_vertices(face_id=face_id)
            for face_id in range(self.face_count())
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def face_vertices(self, face_id: int) -> list[int]:
        """
        Returns the vertex ids of the given face, in winding order

            face_vertices(1)  ->  [1, 4, 5, 2]

        Args:
            face_id: The face to read.

        Returns:
            A list of vertex ids.

        """
        offset = self._data.face_offsets[face_id]
        count = self._data.face_vertex_counts[face_id]
        return self._data.face_vertex_indices[offset:offset + count].tolist()

    # ------------------------------------------------------------------------------------------------------------------
    def face_corners(self, face_id: int) -> list[int]:
        """
        Returns the corner ids of the given face, in winding order. These
        index into face_vertex_indices, normals and uvs.

            face_corners(1)  ->  [4, 5, 6, 7]

        Args:
            face_id: The face to read.

        Returns:
            A list of corner ids.

        """
        offset = int(self._data.face_offsets[face_id])
        return list(range(offset, offset + int(self._data.face_vertex_counts[face_id])))

    # ------------------------------------------------------------------------------------------------------------------
    def corner_vertex(self, corner_id: int) -> int:
        """
        Returns the vertex id the given corner uses

            corner_vertex(7)  ->  2

        Args:
            corner_id: The corner to read.

        Returns:
            The vertex id as an int.

        """
        return int(self._data.face_vertex_indices[corner_id])

    # ------------------------------------------------------------------------------------------------------------------
    def corner_face(self, corner_id: int) -> int:
        """
        Returns the id of the face the given corner belongs to

            corner_face(7)  ->  1

        Args:
            corner_id: The corner to look up.

        Returns:
            The face id as an int.

        """
        if not 0 <= corner_id < self.corner_count():
            raise IndexError(f"Corner {corner_id} is out of range")

        # -- The face offsets are sorted, so the face is the last one which
        # -- starts at or before the corner
        return bisect.bisect_right(self._data.face_offsets, corner_id) - 1

    # ------------------------------------------------------------------------------------------------------------------
    def face_normal(self, face_id: int) -> list[float]:
        """
        Returns the unit normal of a face, using Newell's method so that
        it also works for n-gons which are not perfectly flat.

            [x, y, z]       # e.g. [0.0, 0.0, 1.0] for a face pointing up Z

        A face with no area returns [0.0, 0.0, 0.0].

        Args:
            face_id: The face to read.

        Returns:
            The normal as an [x, y, z] list.

        """
        positions = self._data.positions[self.face_vertices(face_id=face_id)].tolist()

        # -- Newell's method sums a term for each edge of the face, from each
        # -- corner to the next, wrapping back to the first
        normal = [0.0, 0.0, 0.0]
        for index, current in enumerate(positions):
            following = positions[(index + 1) % len(positions)]
            normal[0] += (current[1] - following[1]) * (current[2] + following[2])
            normal[1] += (current[2] - following[2]) * (current[0] + following[0])
            normal[2] += (current[0] - following[0]) * (current[1] + following[1])

        return self._normalised(vector=normal)

    # -- Edges and adjacency
    # ------------------------------------------------------------------------------------------------------------------
    def edges(self) -> list[tuple[int, int]]:
        """
        Returns every edge as a (low, high) vertex id tuple, indexed by
        edge id. The lower vertex id always comes first.

            [(0, 1), (1, 2), (2, 3), (0, 3), (1, 4), ...]

        Returns:
            A list of (low, high) tuples.

        """
        return list(self._topology()["edges"])

    # ------------------------------------------------------------------------------------------------------------------
    def edge_vertices(self, edge_id: int) -> tuple[int, int]:
        """
        Returns the two vertex ids of an edge as a (low, high) tuple

            edge_vertices(1)  ->  (1, 2)

        Args:
            edge_id: The edge to read.

        Returns:
            A (low, high) tuple of vertex ids.

        """
        return self._topology()["edges"][edge_id]

    # ------------------------------------------------------------------------------------------------------------------
    def find_edge(self, vertex_a: int, vertex_b: int) -> int | None:
        """
        Returns the id of the edge between two vertices. The order of the
        vertices does not matter.

            find_edge(2, 1)  ->  1

        Args:
            vertex_a: One vertex of the edge.
            vertex_b: The other vertex of the edge.

        Returns:
            The edge id as an int, or None if the vertices are not joined by
            an edge.

        """
        return self._topology()["edge_lookup"].get(self._edge_key(vertex_a=vertex_a, vertex_b=vertex_b))

    # ------------------------------------------------------------------------------------------------------------------
    def face_edges(self, face_id: int) -> list[int]:
        """
        Returns the edge ids of a face, in winding order. Edge n runs from
        corner n to corner n + 1, and the last edge wraps back to corner 0.

            face_edges(0)  ->  [0, 1, 2, 3]

        Args:
            face_id: The face to read.

        Returns:
            A list of edge ids.

        """
        return list(self._topology()["face_edges"][face_id])

    # ------------------------------------------------------------------------------------------------------------------
    def edge_faces(self, edge_id: int) -> list[int]:
        """
        Returns the ids of the faces which use an edge. A border edge has
        one face, an inner edge has two.

            edge_faces(1)  ->  [0, 1]

        Args:
            edge_id: The edge to look up.

        Returns:
            A list of face ids.

        """
        return list(self._topology()["edge_faces"][edge_id])

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_faces(self, vertex_id: int) -> list[int]:
        """
        Returns the ids of the faces which use a vertex

            vertex_faces(2)  ->  [0, 1, 2]

        Args:
            vertex_id: The vertex to look up.

        Returns:
            A list of face ids.

        """
        return list(self._topology()["vertex_faces"][vertex_id])

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_edges(self, vertex_id: int) -> list[int]:
        """
        Returns the ids of the edges connected to a vertex

            vertex_edges(0)  ->  [0, 3]

        Args:
            vertex_id: The vertex to look up.

        Returns:
            A list of edge ids.

        """
        return list(self._topology()["vertex_edges"][vertex_id])

    # ------------------------------------------------------------------------------------------------------------------
    def is_border_edge(self, edge_id: int) -> bool:
        """
        Returns whether the edge is on the border of the mesh.

        Args:
            edge_id: The edge to test.

        Returns:
            True if the edge is used by only one face.

        """
        return len(self._topology()["edge_faces"][edge_id]) == 1

    # -- Normals
    # ------------------------------------------------------------------------------------------------------------------
    def get_corner_normal(self, corner_id: int) -> list[float] | None:
        """
        Returns the normal of a corner as a copy

            [x, y, z]

        Args:
            corner_id: The corner to read.

        Returns:
            The normal as an [x, y, z] list, or None if it has not been set or
            computed yet.

        """
        return self._to_list_or_none(vector=self._data.corner_normals[corner_id])

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set corner normal")
    def set_corner_normal(self, corner_id: int, normal: Sequence[float]) -> None:
        """
        Sets the normal of a corner, on both the rest shape and the deformed
        data. The normal is normalised first.

        Args:
            corner_id: The corner to change.
            normal: The new normal as [x, y, z].

        """
        self._set_corner_normal_row(
            corner_id=int(corner_id),
            normal=self._normalised(vector=self._to_vector(value=normal, size=3)),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Compute normals")
    def compute_normals(self, hard_edges: Sequence[int | tuple[int, int]] | None = None) -> None:
        """
        Fills every corner normal from the face normals. Normals are averaged
        across faces which share a soft edge.

        Pass every edge as hard for a faceted look.

        Args:
            hard_edges: An optional list of edge ids or (vertex, vertex) pairs
                which should stay sharp.

        """
        topology = self._topology()

        # -- Turn the hard edges into edge ids, skipping any vertex pair which
        # -- is not joined by an edge
        hard = set()
        for edge in hard_edges or []:
            if isinstance(edge, int):
                hard.add(edge)
            else:
                edge_id = self.find_edge(*edge)
                if edge_id is not None:
                    hard.add(edge_id)

        face_normals = [
            self.face_normal(face_id=face_id)
            for face_id in range(self.face_count())
        ]

        # -- Around each vertex, group the faces which are joined by a soft
        # -- edge through that vertex. Each group shares one normal.
        groups = {}

        def find(key: tuple[int, int]) -> tuple[int, int]:
            """
            Returns the root of the group a (vertex id, face id) key belongs
            to, adding the key as a group of its own if it has not been seen,
            and shortening the path to the root as it goes.

            Args:
                key: A (vertex id, face id) tuple.

            Returns:
                The (vertex id, face id) key at the root of its group.

            """
            while groups.setdefault(key, key) != key:
                groups[key] = groups[groups[key]]
                key = groups[key]
            return key

        # -- Join the groups of the faces either side of every soft edge, at
        # -- both of its vertices
        for edge_id, (vertex_a, vertex_b) in enumerate(topology["edges"]):
            if edge_id in hard:
                continue

            edge_faces = topology["edge_faces"][edge_id]
            for vertex_id in (vertex_a, vertex_b):
                for face_id in edge_faces[1:]:
                    groups[find((vertex_id, face_id))] = find((vertex_id, edge_faces[0]))

        # -- Add up the normals of the faces in each group
        sums = {}
        for face_id, normal in enumerate(face_normals):
            for vertex_id in self.face_vertices(face_id=face_id):
                root = find((vertex_id, face_id))
                total = sums.setdefault(root, [0.0, 0.0, 0.0])
                for axis in range(3):
                    total[axis] += normal[axis]

        # -- Corners are stored face by face, so this visits them in order
        corner_normals = [
            self._normalised(vector=sums[find((vertex_id, face_id))])
            for face_id in range(self.face_count())
            for vertex_id in self.face_vertices(face_id=face_id)
        ]
        data = self._changed_data(corner_normals=self._to_vectors(values=corner_normals, size=3))
        self._replace_data(
            data=data,
            deformed_data=self._refreshed_deformed_data(data=data),
        )

    # -- UVs
    # ------------------------------------------------------------------------------------------------------------------
    def uv_sets(self) -> list[str]:
        """
        Returns the names of the uv sets on this mesh

            ["map1", "lightmap"]

        Returns:
            A list of uv set names.

        """
        return list(self._data.uv_sets.keys())

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add uv set")
    def add_uv_set(self, name: str) -> None:
        """
        Adds a uv set with no uvs set on any corner. Nothing changes if the
        set already exists.

        Args:
            name: The name of the uv set.

        """
        if name in self._data.uv_sets:
            return

        # -- Every corner starts with no uv in the new set
        uv_sets = {**self._data.uv_sets, name: self._data.unset(count=self.corner_count(), size=2)}
        data = self._changed_data(uv_sets=uv_sets)
        self._replace_data(
            data=data,
            deformed_data=self._refreshed_deformed_data(data=data),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def get_corner_uv(self, corner_id: int, uv_set: str | None = None) -> list[float] | None:
        """
        Returns the uv of a corner as a copy

            [u, v]

        Args:
            corner_id: The corner to read.
            uv_set: The uv set to read from, map1 by default.

        Returns:
            The uv as a [u, v] list, or None if it has not been set yet.

        """
        uvs = self._data.uv_sets[uv_set or self.default_uv_set]
        return self._to_list_or_none(vector=uvs[corner_id])

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set corner uv")
    def set_corner_uv(self, corner_id: int, uv: Sequence[float], uv_set: str | None = None) -> None:
        """
        Sets the uv of a corner, adding the uv set if it does not exist yet.

        Args:
            corner_id: The corner to change.
            uv: The new uv as [u, v].
            uv_set: The uv set to write to, map1 by default.

        """
        uv_set = uv_set or self.default_uv_set
        uv = self._to_vector(value=uv, size=2)

        # -- Make sure the set exists before writing into it
        self.add_uv_set(name=uv_set)
        self._set_corner_uv_row(
            uv_set=uv_set,
            corner_id=int(corner_id),
            uv=uv,
        )

    # -- Materials
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add material")
    def add_material(self, material: skinned_alive.Item | None) -> int:
        """
        Adds a material slot

            add_material(material)  ->  0

        Args:
            material: The material item to put in the slot, or None.

        Returns:
            The slot index as an int.

        """
        self._set_material_slots(materials=self._material_slots() + [material])
        return len(self._materials) - 1

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set material")
    def set_material(self, slot: int, material: skinned_alive.Item | None) -> None:
        """
        Sets the material in an existing slot.

        Args:
            slot: The index of the slot.
            material: The material item to put in the slot, or None.

        """
        slots = self._material_slots()
        slots[slot] = material
        self._set_material_slots(materials=slots)

    # ------------------------------------------------------------------------------------------------------------------
    def materials(self) -> list[skinned_alive.Item | None]:
        """
        Returns the material in each slot. A slot whose material has been
        deleted returns None, so slot indices never shift.

            [<my_material [...]>, None, <other_material [...]>]
             -- slot 0 --          1     -- slot 2 --

        Returns:
            A list of material items or None, indexed by slot.

        """
        return [
            reference() if reference is not None else None
            for reference in self._materials
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def get_face_material(self, face_id: int) -> int:
        """
        Returns the material slot index the face uses. Use materials()[slot]
        to get the material itself.

            get_face_material(2)  ->  1

        Args:
            face_id: The face to read.

        Returns:
            The slot index as an int.

        """
        return int(self._data.face_material_indices[face_id])

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set face material")
    def set_face_material(self, face_id: int, slot: int) -> None:
        """
        Sets the material slot a face uses.

        Args:
            face_id: The face to change.
            slot: The index of the material slot. It must not be negative.

        """
        self._set_face_material_row(
            face_id=int(face_id),
            slot=self._validate_material_index(index=slot),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def faces_with_material(self, slot: int) -> list[int]:
        """
        Returns the ids of the faces which use the given material slot

            faces_with_material(0)  ->  [0, 1, 3]

        Args:
            slot: The index of the material slot.

        Returns:
            A list of face ids.

        """
        return np.flatnonzero(self._data.face_material_indices == slot).tolist()

    # -- Saving
    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        Returns the rest shape and material slots. The deformed data and the
        topology cache are worked out from these, so they are not saved. Unset
        normals and uvs are saved as None, as JSON cannot hold NaN.

        Returns:
            A dictionary which can be saved as JSON.

        """
        data = self._data
        return {
            "positions": data.positions.tolist(),
            "face_vertex_counts": data.face_vertex_counts.tolist(),
            "face_vertex_indices": data.face_vertex_indices.tolist(),
            "face_material_indices": data.face_material_indices.tolist(),
            "corner_normals": _rows_or_none(array=data.corner_normals),
            "uv_sets": {
                name: _rows_or_none(array=uvs)
                for name, uvs in data.uv_sets.items()
            },
            "materials": [
                material.guid() if material is not None else None
                for material in self.materials()
            ],
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        Rebuilds the rest shape and material slots. Materials are found by
        guid, so they must already be in the scene. A material which cannot be
        found leaves its slot empty, so that the faces keep pointing at the
        right slots.

        Args:
            data: A dictionary given by serialise.

        Returns:
            A warning for each material which could not be found.

        """
        mesh_data = MeshData()
        mesh_data.positions = np.array(data["positions"], dtype=np.float64).reshape(-1, 3)
        mesh_data.face_vertex_counts = np.array(data["face_vertex_counts"], dtype=np.int32)
        mesh_data.face_vertex_indices = np.array(data["face_vertex_indices"], dtype=np.int32)
        mesh_data.face_material_indices = np.array(data["face_material_indices"], dtype=np.int32)

        # -- The first corner of each face follows from the counts
        mesh_data.face_offsets = np.concatenate(
            [[0], np.cumsum(mesh_data.face_vertex_counts)[:-1]],
        ).astype(np.int32)

        mesh_data.corner_normals = _array_from_rows(rows=data["corner_normals"], size=3)
        mesh_data.uv_sets = {
            name: _array_from_rows(rows=rows, size=2)
            for name, rows in data.get("uv_sets", {}).items()
        }

        # -- Resolve the material slots, leaving a slot empty when its material
        # -- cannot be found
        scene = self.item().scene()
        warnings = []
        materials = []

        for slot, guid in enumerate(data.get("materials", [])):
            material = None if guid is None else scene.find_item(guid)

            if guid is not None and material is None:
                warnings.append(
                    f"{self.item()}: the material {guid} in slot {slot} could not be found, so the slot is empty",
                )

            materials.append(None if material is None else weakref.ref(material))

        self._materials = materials

        self._data = mesh_data
        self._deformed_data = None
        self._invalidate_topology()
        self.set_visible_vertices(vertex_ids=None)
        self.shape_changed.emit()
        self.changed.emit()
        return warnings

    # -- The changes themselves, which the methods above are built from.
    #
    # -- Rebuilding the mesh makes a new MeshData which shares every array it
    # -- does not change, so the undo keeps the old one without copying it.
    # -- Changing a single value changes the array in place, and the undo keeps
    # -- only the value it replaced. Both are safe together because steps are
    # -- always undone in order, so an array is back as it was by the time an
    # -- older step needs it.
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Change mesh")
    def _replace_data(self, data: MeshData, deformed_data: MeshData | None) -> None:
        """
        Replaces the rest shape and deformed data.

        Args:
            data: The new rest shape.
            deformed_data: The new deformed data, or None if there is none.

        Returns:
            None for the caller, and the previous (data, deformed data) as the
            undo data.

        """
        original = (self._data, self._deformed_data)
        self._data = data
        self._deformed_data = deformed_data
        self._invalidate_topology()
        self._show_vertices_if_topology_changed(previous_data=original[0])
        self.shape_changed.emit()
        self.changed.emit()
        return None, original

    # ------------------------------------------------------------------------------------------------------------------
    @_replace_data.undoer
    def _undo_replace_data(self, data: MeshData, deformed_data: MeshData | None, undo_data: tuple) -> None:
        """
        Puts back the rest shape and deformed data which _replace_data replaced.

        Args:
            data: The rest shape which was set.
            deformed_data: The deformed data which was set.
            undo_data: The previous (data, deformed data).

        """
        previous_data = self._data
        self._data, self._deformed_data = undo_data
        self._invalidate_topology()
        self._show_vertices_if_topology_changed(previous_data=previous_data)
        self.shape_changed.emit()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set vertex position")
    def _set_vertex_row(self, vertex_id: int, position: list[float]) -> None:
        """
        Sets the rest position of one vertex in place and clears the deformed
        data. Nothing is recorded if the position is unchanged.

        Args:
            vertex_id: The vertex to move.
            position: The new position as [x, y, z].

        Returns:
            None for the caller, and the previous (position, deformed data) as
            the undo data.

        """
        original_position = self._data.positions[vertex_id].copy()
        if np.array_equal(original_position, position):
            return None, skinned_alive.IgnoreUndo

        # -- The deformed data was made from the old position, so it is dropped
        # -- rather than changed, and the undo puts it back
        original_deformed_data = self._deformed_data
        self._data.positions[vertex_id] = position
        self._deformed_data = None
        self.shape_changed.emit()
        self.changed.emit()
        return None, (original_position, original_deformed_data)

    # ------------------------------------------------------------------------------------------------------------------
    @_set_vertex_row.undoer
    def _undo_set_vertex_row(self, vertex_id: int, position: list[float], undo_data: tuple) -> None:
        """
        Puts back the vertex position and deformed data which _set_vertex_row
        replaced.

        Args:
            vertex_id: The vertex which was moved.
            position: The position which was set.
            undo_data: The previous (position, deformed data).

        """
        self._data.positions[vertex_id], self._deformed_data = undo_data
        self.shape_changed.emit()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set corner normal")
    def _set_corner_normal_row(self, corner_id: int, normal: list[float]) -> None:
        """
        Sets the normal of one corner in place, on the rest shape and on the
        deformed data if there is any.

        Args:
            corner_id: The corner to change.
            normal: The new normal as [x, y, z].

        Returns:
            None for the caller, and the previous (rest normal, deformed
            normal) as the undo data. The deformed normal is None when there
            is no deformed data.

        """
        # -- Keep copies of the old values, as the arrays are changed in place
        deformed = self._deformed_data
        original = (
            self._data.corner_normals[corner_id].copy(),
            deformed.corner_normals[corner_id].copy() if deformed is not None else None,
        )

        self._data.corner_normals[corner_id] = normal
        if deformed is not None:
            deformed.corner_normals[corner_id] = normal
        self.shape_changed.emit()
        self.changed.emit()
        return None, original

    # ------------------------------------------------------------------------------------------------------------------
    @_set_corner_normal_row.undoer
    def _undo_set_corner_normal_row(self, corner_id: int, normal: list[float], undo_data: tuple) -> None:
        """
        Puts back the corner normals which _set_corner_normal_row replaced.

        Args:
            corner_id: The corner which was changed.
            normal: The normal which was set.
            undo_data: The previous (rest normal, deformed normal).

        """
        rest_normal, deformed_normal = undo_data
        self._data.corner_normals[corner_id] = rest_normal
        if deformed_normal is not None:
            self._deformed_data.corner_normals[corner_id] = deformed_normal
        self.shape_changed.emit()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set corner uv")
    def _set_corner_uv_row(self, uv_set: str, corner_id: int, uv: list[float]) -> None:
        """
        Sets the uv of one corner in place. Nothing is recorded if the uv is
        unchanged.

        Args:
            uv_set: The uv set to write to, which must exist.
            corner_id: The corner to change.
            uv: The new uv as [u, v].

        Returns:
            None for the caller, and the previous uv as the undo data.

        """
        uvs = self._data.uv_sets[uv_set]
        original_uv = uvs[corner_id].copy()
        if np.array_equal(original_uv, uv):
            return None, skinned_alive.IgnoreUndo

        uvs[corner_id] = uv
        self.changed.emit()
        return None, original_uv

    # ------------------------------------------------------------------------------------------------------------------
    @_set_corner_uv_row.undoer
    def _undo_set_corner_uv_row(self, uv_set: str, corner_id: int, uv: list[float], undo_data: NDArray) -> None:
        """
        Puts back the corner uv which _set_corner_uv_row replaced.

        Args:
            uv_set: The uv set which was written to.
            corner_id: The corner which was changed.
            uv: The uv which was set.
            undo_data: The previous uv.

        """
        self._data.uv_sets[uv_set][corner_id] = undo_data
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set face material")
    def _set_face_material_row(self, face_id: int, slot: int) -> None:
        """
        Sets the material slot of one face in place. Nothing is recorded if
        the slot is unchanged.

        Args:
            face_id: The face to change.
            slot: The index of the material slot.

        Returns:
            None for the caller, and the previous slot as the undo data.

        """
        original_slot = int(self._data.face_material_indices[face_id])
        if original_slot == slot:
            return None, skinned_alive.IgnoreUndo

        self._data.face_material_indices[face_id] = slot
        self.changed.emit()
        return None, original_slot

    # ------------------------------------------------------------------------------------------------------------------
    @_set_face_material_row.undoer
    def _undo_set_face_material_row(self, face_id: int, slot: int, undo_data: int) -> None:
        """
        Puts back the material slot which _set_face_material_row replaced.

        Args:
            face_id: The face which was changed.
            slot: The slot which was set.
            undo_data: The previous slot.

        """
        self._data.face_material_indices[face_id] = undo_data
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set materials")
    def _set_material_slots(self, materials: list) -> None:
        """
        Sets the material of every slot. Each is an item, None, or the weakref
        of a material which has already been collected. The arguments hold the
        materials, so they stay alive while the step is in the history.

        Args:
            materials: The contents of every slot.

        Returns:
            None for the caller, and the previous slots as the undo data.

        """
        original_materials = self._material_slots()

        # -- Hold each material weakly, so a slot does not keep it alive
        self._materials = [
            material if material is None or isinstance(material, weakref.ref) else weakref.ref(material)
            for material in materials
        ]
        self.changed.emit()
        return None, original_materials

    # ------------------------------------------------------------------------------------------------------------------
    @_set_material_slots.undoer
    def _undo_set_material_slots(self, materials: list, undo_data: list) -> None:
        """
        Puts back the material slots which _set_material_slots replaced.

        Args:
            materials: The slots which were set.
            undo_data: The previous slots.

        """
        self._materials = [
            material if material is None or isinstance(material, weakref.ref) else weakref.ref(material)
            for material in undo_data
        ]
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _material_slots(self) -> list:
        """
        Returns each slot as its material, None, or its weakref when the
        material has been collected, so that the slots can be given back to
        _set_material_slots

        Returns:
            A list with one entry per slot.

        """
        return [
            None if reference is None else (reference() or reference)
            for reference in self._materials
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _changed_data(self, **changes: Any) -> MeshData:
        """
        Returns a new MeshData which shares every array of the current one,
        apart from those given

        Args:
            **changes: The attributes of MeshData to replace, by name.

        Returns:
            The new MeshData.

        """
        # -- The uv set dict is copied too, so that adding a set to the new
        # -- data does not add it to the current data
        data = MeshData()
        data.__dict__.update(self._data.__dict__)
        data.uv_sets = dict(self._data.uv_sets)
        data.__dict__.update(changes)
        return data

    # ------------------------------------------------------------------------------------------------------------------
    def _refreshed_deformed_data(self, data: MeshData) -> MeshData | None:
        """
        Returns new deformed data which matches the faces, normals and uvs of
        the given rest shape, keeping the current deformed positions

        Args:
            data: The rest shape to match.

        Returns:
            The new deformed data, or None if there is no deformed data.

        """
        if self._deformed_data is None:
            return None

        deformed_data = data.deformable_copy()
        deformed_data.positions = self._deformed_data.positions
        return deformed_data

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _topology(self) -> dict[str, Any]:
        """
        Builds and caches the edges and adjacency tables from the faces

        Returns:
            A dict of the edges, edge_lookup, edge_faces, face_edges,
            vertex_faces and vertex_edges tables.

        """
        if self._topology_cache is not None:
            return self._topology_cache

        edges = []
        edge_lookup = {}
        edge_faces = []
        face_edges = []
        vertex_faces = [
            []
            for _ in range(self.vertex_count())
        ]
        vertex_edges = [
            []
            for _ in range(self.vertex_count())
        ]

        # -- Walk the corners of every face, recording which faces use each
        # -- vertex and the edge from each corner to the next
        for face_id in range(self.face_count()):
            vertex_ids = self.face_vertices(face_id=face_id)
            this_face_edges = []

            for index, vertex_id in enumerate(vertex_ids):
                if face_id not in vertex_faces[vertex_id]:
                    vertex_faces[vertex_id].append(face_id)

                key = self._edge_key(
                    vertex_a=vertex_id,
                    vertex_b=vertex_ids[(index + 1) % len(vertex_ids)],
                )
                edge_id = edge_lookup.get(key)

                # -- The first time an edge is found it is given the next id
                if edge_id is None:
                    edge_id = len(edges)
                    edge_lookup[key] = edge_id
                    edges.append(key)
                    edge_faces.append([])
                    vertex_edges[key[0]].append(edge_id)
                    vertex_edges[key[1]].append(edge_id)

                if face_id not in edge_faces[edge_id]:
                    edge_faces[edge_id].append(face_id)
                this_face_edges.append(edge_id)

            face_edges.append(this_face_edges)

        self._topology_cache = dict(
            edges=edges,
            edge_lookup=edge_lookup,
            edge_faces=edge_faces,
            face_edges=face_edges,
            vertex_faces=vertex_faces,
            vertex_edges=vertex_edges,
        )
        return self._topology_cache

    # ------------------------------------------------------------------------------------------------------------------
    def _validate_positions(self, positions: Sequence[Sequence[float]] | NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Checks there is one position for every vertex.

        Args:
            positions: The positions to check.

        Returns:
            The positions as a float64 array.

        """
        positions = self._to_vectors(values=positions, size=3)

        if len(positions) != self.vertex_count():
            raise ValueError(
                f"Expected {self.vertex_count()} positions, got {len(positions)}. "
                f"Use set_topology to change the number of vertices."
            )
        return positions

    # ------------------------------------------------------------------------------------------------------------------
    def _invalidate_topology(self) -> None:
        """
        Clears the cached edges and adjacency, so they are built again when
        next needed.

        """
        self._topology_cache = None

    # ------------------------------------------------------------------------------------------------------------------
    def _show_vertices_if_topology_changed(self, previous_data: MeshData) -> None:
        """
        Makes every vertex visible again if the mesh has other vertices or faces
        than it had, as the ids may then be of something else. Moving vertices
        leaves them as they are.

        Args:
            previous_data: The rest shape before the change.

        """
        # -- Data shares every array which was not changed
        is_same = (
            len(previous_data.positions) == len(self._data.positions)
            and previous_data.face_vertex_counts is self._data.face_vertex_counts
            and previous_data.face_vertex_indices is self._data.face_vertex_indices
        )
        if not is_same:
            self.set_visible_vertices(vertex_ids=None)

    # ------------------------------------------------------------------------------------------------------------------
    def _validate_face(self, vertex_ids: Sequence[int], vertex_count: int | None = None) -> None:
        """
        Raises an error if the vertex ids do not make a valid face: fewer than
        three, the same vertex used twice, or a vertex which does not exist.

        Args:
            vertex_ids: The vertex ids of the face.
            vertex_count: The number of vertices the face can use. This is the
                current vertex count if not given.

        """
        if vertex_count is None:
            vertex_count = self.vertex_count()

        if len(vertex_ids) < 3:
            raise ValueError(f"A face needs at least 3 vertices, got {vertex_ids}")

        if len(set(vertex_ids)) != len(vertex_ids):
            raise ValueError(f"A face cannot use the same vertex twice, got {vertex_ids}")

        for vertex_id in vertex_ids:
            if not 0 <= vertex_id < vertex_count:
                raise IndexError(f"Vertex {vertex_id} does not exist, there are {vertex_count} vertices")

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _validate_material_index(index: int) -> int:
        """
        Raises an error if a material slot index is negative.

        Args:
            index: The slot index to check.

        Returns:
            The index as an int.

        """
        index = int(index)
        if index < 0:
            raise ValueError(f"Material index cannot be negative, got {index}")
        return index

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _edge_key(vertex_a: int, vertex_b: int) -> tuple[int, int]:
        """
        Returns the key of the edge between two vertices.

        Args:
            vertex_a: One vertex of the edge.
            vertex_b: The other vertex of the edge.

        Returns:
            The two vertex ids as a (low, high) tuple.

        """
        return (vertex_a, vertex_b) if vertex_a < vertex_b else (vertex_b, vertex_a)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _to_vector(value: Sequence[float], size: int) -> list[float]:
        """
        Converts a vector to a list of floats, checking its size.

        Args:
            value: The vector to convert.
            size: The number of values it must have.

        Returns:
            The vector as a list of floats.

        """
        vector = [
            float(component)
            for component in value
        ]
        if len(vector) != size:
            raise ValueError(f"Expected {size} values, got {len(vector)}")
        return vector

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _to_vectors(values: Sequence[Sequence[float]] | NDArray[np.float64], size: int) -> NDArray[np.float64]:
        """
        Returns a float64 copy of a list of vectors, with one per row

        Args:
            values: The vectors to convert.
            size: The number of values each vector must have.

        Returns:
            A (count, size) float64 array.

        """
        vectors = np.array(values if isinstance(values, np.ndarray) else list(values), dtype=np.float64)

        # -- An empty list has no second dimension to check, so is given one
        if len(vectors) == 0:
            return np.zeros((0, size), dtype=np.float64)

        if vectors.ndim != 2 or vectors.shape[1] != size:
            raise ValueError(f"Expected {size} values per vector, got an array of shape {vectors.shape}")
        return vectors

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _to_list_or_none(vector: NDArray[np.float64]) -> list[float] | None:
        """
        Converts a vector to a list, unless it has not been set.

        Args:
            vector: The vector to convert.

        Returns:
            The vector as a list of floats, or None if it has not been set.

        """
        # -- NaN marks a vector which has not been set
        return None if np.isnan(vector).any() else vector.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _extended(array: NDArray[np.int32], values: Sequence[int]) -> NDArray[np.int32]:
        """
        Returns a copy of an array with the given values added to the end.

        Args:
            array: The array to extend.
            values: The values to add.

        Returns:
            A new array of the same dtype.

        """
        # -- Keeps the type of the array, rather than growing to fit the values
        return np.concatenate([array, np.array(values, dtype=array.dtype)])

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _normalised(vector: Sequence[float]) -> list[float]:
        """
        Returns a vector scaled to unit length.

        Args:
            vector: The vector to normalise.

        Returns:
            The unit vector as a list of floats, or [0.0, 0.0, 0.0] if the
            vector has no length.

        """
        length = math.sqrt(sum(
            component * component
            for component in vector
        ))
        if length < 1e-12:
            return [0.0, 0.0, 0.0]

        return [
            component / length
            for component in vector
        ]


# ----------------------------------------------------------------------------------------------------------------------
def _rows_or_none(array: NDArray[np.float64]) -> list:
    """
    Returns the rows of the array as lists, with an unset (NaN) row as None.

    Args:
        array: A (count, size) array.

    Returns:
        A list with one list or None per row.

    """
    return [
        None if np.isnan(row).any() else row.tolist()
        for row in array
    ]


# ----------------------------------------------------------------------------------------------------------------------
def _array_from_rows(rows: list, size: int) -> NDArray[np.float64]:
    """
    Builds an array from rows given by _rows_or_none, leaving None rows unset.

    Args:
        rows: One list or None per row.
        size: The number of values in each row.

    Returns:
        A (len(rows), size) float64 array.

    """
    array = MeshData.unset(count=len(rows), size=size)
    for index, row in enumerate(rows):
        if row is not None:
            array[index] = row
    return array
