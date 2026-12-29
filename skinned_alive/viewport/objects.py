"""
Pygfx objects built from model data, for drawables to share. Plugins must not
import each other, so anything two drawables both need lives in
skinned_alive.viewport: objects here and pygfx conversions in conversion.py.

Working things out from a MeshData, such as its triangles or edges, needs no
pygfx and lives with MeshData in skinned_alive.lib.types.mesh.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np
import pygfx as gfx
from numpy.typing import NDArray

from ..lib.types.mesh import MeshData, face_normals, fan_triangles, polygon_edges, triangulate
from . import layers
from .conversion import to_gfx_matrix


# ----------------------------------------------------------------------------------------------------------------------
def _is_same_visibility(first: NDArray[np.bool_] | None, second: NDArray[np.bool_] | None) -> bool:
    """
    Says whether the same faces are visible in both.

    Args:
        first: Whether each face is visible, or None when all of them are.
        second: The one to compare it with.

    Returns:
        True if they are the same.

    """
    if first is None or second is None:
        return first is second
    return np.array_equal(first, second)


# ----------------------------------------------------------------------------------------------------------------------
class MeshObject:
    """
    A pygfx mesh which follows a MeshData. Every corner gets its own vertex, so
    that corner normals can differ where faces meet. Corners without a normal
    use the normal of their face.

    How the surface is coloured is set separately, with set_uniform_colour,
    set_vertex_colours, set_vertex_scalars, set_material or set_see_through. Values are given
    per vertex and spread to the corners here. The last colouring is kept and
    applied again when the geometry is rebuilt. The mesh is hidden until one is set.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, material: Any) -> None:
        """
        Creates the pygfx mesh, empty until set_mesh_data() is called.

        Args:
            material: The pygfx material to draw the mesh with.

        """
        self.world_object = gfx.Mesh(
            self._build_geometry(
                positions=np.zeros((0, 3)),
                normals=np.zeros((0, 3)),
                triangles=np.zeros((0, 3)),
            ),
            material,
        )

        # -- What it is drawn with while the lights make no difference
        self._lit_material = material
        self._constant_material = gfx.MeshBasicMaterial(
            alpha_mode=material.alpha_mode,
            pick_write=material.pick_write,
            side=material.side,
        )

        # -- What makes it see-through. It is still drawn, as that is what a click finds,
        # -- and the nearest part of it has to be in front for that.
        self._see_through_material = gfx.MeshBasicMaterial(
            alpha_mode="auto",
            opacity=0.0,
            depth_write=True,
            pick_write=material.pick_write,
            side=material.side,
        )

        # -- The topology the geometry was built for, so it is only built again
        # -- when it changes
        self._topology_key: tuple | None = None
        self._fan = np.zeros((0, 3), dtype=np.uint32)
        self._triangles = np.zeros((0, 3), dtype=np.uint32)

        # -- Whether each face was drawn last time, or None when all of them were
        self._face_visibility: NDArray[np.bool_] | None = None

        # -- The vertex of every corner, for spreading per vertex values
        self._corner_vertices = np.zeros(0, dtype=np.int64)
        self._vertex_count = 0

        # -- The last colouring set, as (kind, values, ramp, value_range, is_lit),
        # -- so it can be applied again to rebuilt geometry. The values are the
        # -- material when the kind is one.
        self._colouring: tuple | None = None
        self.world_object.visible = False
        self.world_object.render_order = layers.SURFACE

    # ------------------------------------------------------------------------------------------------------------------
    def set_mesh_data(
        self,
        mesh_data: MeshData,
        world_matrix: Sequence[Sequence[float]],
        face_visibility: NDArray[np.bool_] | None = None,
    ) -> bool:
        """
        Updates the pygfx mesh to match the mesh data and places it in the world.

        Args:
            mesh_data: The MeshData to draw.
            world_matrix: The world matrix of the mesh.
            face_visibility: Whether to draw each face, or None to draw them all.

        Returns:
            True if the topology changed, so the geometry was rebuilt.

        """
        corner_vertices = np.asarray(mesh_data.face_vertex_indices, dtype=np.int64)
        positions = np.asarray(mesh_data.positions, dtype=np.float64)

        # -- Corners without a normal are given the normal of their face
        normals = np.array(mesh_data.corner_normals, dtype=np.float64)
        missing = np.isnan(normals).any(axis=1)
        if missing.any():
            corner_faces = np.repeat(
                np.arange(len(mesh_data.face_vertex_counts)),
                mesh_data.face_vertex_counts,
            )
            normals[missing] = face_normals(mesh_data=mesh_data, positions=positions)[corner_faces[missing]]

        topology_key = (
            id(mesh_data.face_vertex_indices.base),
            len(corner_vertices),
            len(mesh_data.face_vertex_counts),
        )

        # -- How a face is cut depends on its shape, so moving the points can change it
        if topology_key != self._topology_key:
            self._fan = fan_triangles(mesh_data=mesh_data)
        triangles = triangulate(mesh_data=mesh_data, fan=self._fan)
        is_recut = not np.array_equal(triangles, self._triangles)
        self._triangles = triangles

        corner_positions = positions[corner_vertices]
        geometry = self.world_object.geometry
        self._corner_vertices = corner_vertices
        self._vertex_count = len(positions)

        # -- Change the buffers in place when the shape is the same, which is
        # -- the common case of a deformer moving the points
        rebuilt = not (topology_key == self._topology_key and geometry.positions.nitems == len(corner_positions))
        if not rebuilt:
            geometry.positions.data[:] = corner_positions
            geometry.normals.data[:] = normals
            geometry.positions.update_full()
            geometry.normals.update_full()

            if is_recut or not _is_same_visibility(face_visibility, self._face_visibility):
                geometry.indices.data[:] = self._drawn_triangles(
                    mesh_data=mesh_data,
                    face_visibility=face_visibility,
                )
                geometry.indices.update_full()
        else:
            self.world_object.geometry = self._build_geometry(
                positions=corner_positions,
                normals=normals,
                triangles=self._drawn_triangles(
                    mesh_data=mesh_data,
                    face_visibility=face_visibility,
                ),
            )
            self._topology_key = topology_key

            # -- New geometry has none of the colouring buffers
            self._apply_colouring()

        self._face_visibility = None if face_visibility is None else face_visibility.copy()
        self.world_object.local.matrix = to_gfx_matrix(matrix=world_matrix)
        return rebuilt

    # ------------------------------------------------------------------------------------------------------------------
    def set_uniform_colour(self, colour: Any) -> None:
        """
        Colours the whole surface with one colour, and shows it.

        Args:
            colour: Any colour pygfx accepts, such as "#9a9a9a" or (r, g, b, a).

        """
        self._colouring = ("uniform", colour, None, None, True)
        self._apply_colouring()

    # ------------------------------------------------------------------------------------------------------------------
    def set_vertex_colours(self, colours: NDArray) -> None:
        """
        Colours the surface with a colour per vertex, blended across each face,
        and shows it.

        Args:
            colours: A (vertices, 3) or (vertices, 4) array of colours from 0.0
                to 1.0. Missing vertices are black.

        """
        colours = np.asarray(colours, dtype=np.float32)

        # -- pygfx wants four channels
        if colours.ndim == 2 and colours.shape[1] == 3:
            colours = np.concatenate([colours, np.ones((len(colours), 1), dtype=np.float32)], axis=1)

        self._colouring = ("colours", colours, None, None, True)
        self._apply_colouring()

    # ------------------------------------------------------------------------------------------------------------------
    def set_vertex_scalars(
        self,
        values: NDArray,
        ramp: Any,
        value_range: tuple[float, float] = (0.0, 1.0),
        is_lit: bool = True,
    ) -> None:
        """
        Colours the surface with a value per vertex, looked up in a colour ramp,
        and shows it.

        Args:
            values: A (vertices,) array of values. Missing vertices are given
                the low end of the range.
            ramp: A pygfx TextureMap, such as gfx.cm.inferno.
            value_range: The values given the first and last colours of the
                ramp. Values outside it are clamped.
            is_lit: False to show the colours exactly as they are, whatever the lights.

        """
        self._colouring = ("scalars", np.asarray(values, dtype=np.float32), ramp, value_range, is_lit)
        self._apply_colouring()

    # ------------------------------------------------------------------------------------------------------------------
    def set_material(self, material: Any) -> None:
        """
        Draws the surface with a material which works its colours out itself, and
        shows it. Its shader can read which vertex of the mesh each vertex of the
        geometry is from the vertex_ids buffer of the geometry.

        Args:
            material: The pygfx material. How it is blended, picked and which sides
                of it are seen are made the same as for the other colourings.

        """
        material.alpha_mode = self._lit_material.alpha_mode
        material.pick_write = self._lit_material.pick_write
        material.side = self._lit_material.side
        self._colouring = ("material", material, None, None, True)
        self._apply_colouring()

    # ------------------------------------------------------------------------------------------------------------------
    def set_see_through(self) -> None:
        """
        Shows whatever is behind the surface as if it was not there. Unlike with
        clear_surface, it can still be clicked and painted on.

        """
        self._colouring = ("see_through", None, None, None, False)
        self._apply_colouring()

    # ------------------------------------------------------------------------------------------------------------------
    def clear_surface(self) -> None:
        """
        Hides the surface and forgets its colouring, until one is set again.

        """
        self._colouring = None
        self.world_object.visible = False

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_from_pick(self, pick_info: dict) -> int | None:
        """
        Gives the mesh vertex nearest to where this mesh was picked. pygfx
        gives the triangle which was hit and where in it, and each triangle
        corner maps back to a mesh vertex.

        Args:
            pick_info: What pygfx's get_pick_info gave for a pick on this mesh.

        Returns:
            The vertex id, or None if the pick does not say where on the
            surface it landed.

        """
        face_index = pick_info.get("face_index")
        face_coord = pick_info.get("face_coord")
        if face_index is None or face_coord is None or face_index >= len(self._triangles):
            return None

        # -- The corner with the largest barycentric weight is the nearest
        corners = self._triangles[face_index]
        nearest_corner = corners[int(np.argmax(face_coord[:3]))]
        return int(self._corner_vertices[nearest_corner])

    # ------------------------------------------------------------------------------------------------------------------
    def _drawn_triangles(
        self,
        mesh_data: MeshData,
        face_visibility: NDArray[np.bool_] | None,
    ) -> NDArray[np.uint32]:
        """
        Gives the triangles with those of hidden faces shrunk to a point, so that
        nothing of them is drawn or picked. They are not left out, as a pick and a
        shader give the number of a triangle, which has to stay the same.

        Args:
            mesh_data: The MeshData the triangles are of.
            face_visibility: Whether to draw each face, or None to draw them all.

        Returns:
            A (triangles, 3) array of corner ids, which is always a copy.

        """
        triangles = self._triangles.copy()
        if face_visibility is None or not len(triangles):
            return triangles

        # -- The triangles are in the order of the faces, two fewer than its corners
        # -- for each
        counts = np.maximum(np.asarray(mesh_data.face_vertex_counts, dtype=np.int64) - 2, 0)
        is_hidden = np.repeat(~face_visibility, counts)
        triangles[is_hidden] = triangles[is_hidden, :1]
        return triangles

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_colouring(self) -> None:
        """
        Puts the last colouring set into the material and geometry.

        """
        if self._colouring is None:
            self.world_object.visible = False
            return

        kind, values, ramp, value_range, is_lit = self._colouring
        material = self._lit_material if is_lit else self._constant_material
        if kind == "see_through":
            material = self._see_through_material

        elif kind == "material":
            material = values

            # -- An empty mesh still has the three vertices of one triangle
            vertex_ids = self._corner_vertices if len(self._corner_vertices) else np.zeros(3)
            self._set_geometry_buffer(
                geometry=self.world_object.geometry,
                name="vertex_ids",
                data=np.ascontiguousarray(vertex_ids, dtype=np.uint32),
            )

        # -- Only once it has all it needs, as the shader may be made for it at any time
        if self.world_object.material is not material:
            self.world_object.material = material
        self.world_object.render_order = layers.SEE_THROUGH if kind == "see_through" else layers.SURFACE
        geometry = self.world_object.geometry

        if kind == "uniform":
            material.color_mode = "uniform"
            material.color = values

        elif kind == "colours":
            corner_colours = self._spread_to_corners(values=values, width=4)
            self._set_geometry_buffer(geometry=geometry, name="colors", data=corner_colours)
            material.color_mode = "vertex"

        elif kind == "scalars":
            low, high = value_range
            span = (high - low) or 1.0
            normalised_values = np.clip((values - low) / span, 0.0, 1.0)
            self._set_geometry_buffer(
                geometry=geometry,
                name="texcoords",
                data=self._spread_to_corners(values=normalised_values),
            )
            material.map = ramp
            material.color_mode = "vertex_map"

        self.world_object.visible = True

    # ------------------------------------------------------------------------------------------------------------------
    def _spread_to_corners(self, values: NDArray, width: int | None = None) -> NDArray[np.float32]:
        """
        Spreads per vertex values to the corners, padding with zeros if there
        are fewer values than vertices, such as when the topology has changed
        but the colouring has not caught up yet.

        Args:
            values: The per vertex values, (vertices,) or (vertices, width).
            width: The number of channels per value, or None for one.

        Returns:
            The per corner values as float32. With no corners yet, a single
            row of zeros, as pygfx needs at least one.

        """
        shape = (self._vertex_count,) if width is None else (self._vertex_count, width)
        padded = np.zeros(shape, dtype=np.float32)
        count = min(len(values), self._vertex_count)
        padded[:count] = values[:count]

        corner_values = padded[self._corner_vertices]
        if len(corner_values) == 0:
            # -- Matches the single degenerate triangle of an empty mesh
            return np.zeros((3,) + shape[1:], dtype=np.float32)
        return np.ascontiguousarray(corner_values)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _set_geometry_buffer(geometry: Any, name: str, data: NDArray) -> None:
        """
        Writes a vertex buffer of the geometry, in place when it is already
        the right size and given a new buffer otherwise.

        Args:
            geometry: The pygfx Geometry.
            name: The buffer, such as "colors" or "texcoords".
            data: The values, one row per vertex of the geometry.

        """
        existing = getattr(geometry, name, None)
        if existing is not None and existing.data.shape == data.shape:
            existing.data[:] = data
            existing.update_full()
            return

        setattr(geometry, name, gfx.Buffer(data))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _build_geometry(positions: NDArray, normals: NDArray, triangles: NDArray) -> Any:
        """
        Builds a pygfx geometry from per vertex positions and normals and the
        triangles between them.

        Args:
            positions: The (vertices, 3) positions.
            normals: The (vertices, 3) normals.
            triangles: The (triangles, 3) vertex ids.

        Returns:
            A pygfx Geometry.

        """
        # -- pygfx needs at least one of everything, so an empty mesh gets a
        # -- single degenerate triangle
        if len(positions) == 0 or len(triangles) == 0:
            positions = np.zeros((3, 3))
            normals = np.tile([0.0, 1.0, 0.0], (3, 1))
            triangles = np.array([[0, 1, 2]])

        return gfx.Geometry(
            positions=np.ascontiguousarray(positions, dtype=np.float32),
            normals=np.ascontiguousarray(normals, dtype=np.float32),
            indices=np.ascontiguousarray(triangles, dtype=np.uint32),
        )

# ----------------------------------------------------------------------------------------------------------------------
class EdgesObject:
    """
    A pygfx line for every edge of the polygons of a MeshData as they were built,
    so a quad has four rather than the five of the two triangles it is drawn with.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, colour: Any, thickness: float) -> None:
        """
        Creates the pygfx line, empty until set_mesh_data() is called.

        Args:
            colour: Any colour pygfx accepts.
            thickness: How thick the lines are, in logical pixels.

        """
        # -- "<=" so that lines lying exactly on the surface are not hidden by it
        self.material = gfx.LineSegmentMaterial(
            thickness=thickness,
            color=colour,
            depth_compare="<=",
        )
        self.world_object = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), dtype=np.float32)),
            self.material,
        )
        self.world_object.render_order = layers.EDGES

        # -- The edges as vertex pairs, worked out again when the faces change or
        # -- others are visible
        self._edges: NDArray[np.int64] | None = None
        self._face_visibility: NDArray[np.bool_] | None = None

    # ------------------------------------------------------------------------------------------------------------------
    def set_mesh_data(
        self,
        mesh_data: MeshData,
        world_matrix: Sequence[Sequence[float]],
        face_visibility: NDArray[np.bool_] | None = None,
    ) -> None:
        """
        Moves the lines to the positions of the mesh data, and places them in the
        world.

        Args:
            mesh_data: The MeshData whose edges to draw.
            world_matrix: The world matrix of the mesh.
            face_visibility: Whether to draw the edges of each face, or None to
                draw them all. An edge is drawn if either of its faces is.

        """
        if self._edges is None or not _is_same_visibility(face_visibility, self._face_visibility):
            self._edges = polygon_edges(
                mesh_data=mesh_data,
                face_visibility=face_visibility,
            )
            self._face_visibility = None if face_visibility is None else face_visibility.copy()

        # -- A line segment material draws a line between each pair of points
        positions = np.asarray(mesh_data.positions, dtype=np.float32)[self._edges].reshape(-1, 3)
        self.world_object.visible = len(positions) > 0
        if not self.world_object.visible:
            return

        buffer = self.world_object.geometry.positions
        if buffer.nitems == len(positions):
            buffer.data[:] = positions
            buffer.update_full()
        else:
            self.world_object.geometry = gfx.Geometry(positions=positions)

        self.world_object.local.matrix = to_gfx_matrix(matrix=world_matrix)

    # ------------------------------------------------------------------------------------------------------------------
    def forget_edges(self) -> None:
        """
        Forgets which vertices have an edge between them, so that it is worked out
        again. Call this when the faces change.

        """
        self._edges = None
