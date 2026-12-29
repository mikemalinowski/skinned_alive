"""
What the plugins which follow the edges of a mesh share: the vertices beside others, the
surface a vertex is part of, and edge loops.

Vertices are neighbours when a polygon has an edge between them, so the diagonal across a
quad never counts.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class TopologyLibrary(skinned_alive.Library):
    """
    Finds vertices by how they are joined. Every mesh given to it is a mesh trait, which
    keeps the tables of what is beside what for as long as its faces stay the same.
    """
    identifier = "topology"

    # -- Areas
    # ------------------------------------------------------------------------------------------------------------------
    def expanded(self, mesh: Any, vertices: Sequence[int]) -> np.ndarray:
        """
        Adds the neighbours of some vertices to them.

        Args:
            mesh: The mesh trait.
            vertices: The vertex ids.

        Returns:
            The vertex ids, sorted.

        """
        edges = self._edges(mesh=mesh)
        is_inside = self._mask(mesh=mesh, vertices=vertices)

        # -- Both ends of every edge which has either end inside. They are looked up
        # -- before any are added, so that it only ever goes one step.
        result = is_inside.copy()
        result[edges[is_inside[edges].any(axis=1)]] = True
        return np.flatnonzero(result)

    # ------------------------------------------------------------------------------------------------------------------
    def contracted(self, mesh: Any, vertices: Sequence[int]) -> np.ndarray:
        """
        Takes away those of some vertices which have a neighbour that is not one of
        them. The open border of a mesh is not a reason to take one away.

        Args:
            mesh: The mesh trait.
            vertices: The vertex ids.

        Returns:
            The vertex ids which are left, sorted.

        """
        edges = self._edges(mesh=mesh)
        is_inside = self._mask(mesh=mesh, vertices=vertices)

        # -- Both ends of every edge which has either end outside
        result = is_inside.copy()
        result[edges[~is_inside[edges].all(axis=1)]] = False
        return np.flatnonzero(result)

    # ------------------------------------------------------------------------------------------------------------------
    def surface(self, mesh: Any, vertex: int) -> np.ndarray:
        """
        Finds the whole surface a vertex is part of, which is every vertex that can be
        reached from it along edges.

        Args:
            mesh: The mesh trait.
            vertex: The vertex id.

        Returns:
            The vertex ids, sorted.

        """
        edges = self._edges(mesh=mesh)
        count = mesh.vertex_count()
        joined = sparse.coo_array(
            (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
            shape=(count, count),
        )
        _, labels = csgraph.connected_components(joined, directed=False)
        return np.flatnonzero(labels == labels[vertex])

    # -- Edges
    # ------------------------------------------------------------------------------------------------------------------
    def neighbours(self, mesh: Any, vertex: int) -> list[int]:
        """
        Gives the vertices beside one.

        Args:
            mesh: The mesh trait.
            vertex: The vertex id.

        Returns:
            The vertex ids, sorted.

        """
        return sorted(
            self._other_end(mesh=mesh, edge=edge, vertex=vertex)
            for edge in mesh.vertex_edges(vertex)
        )

    # ------------------------------------------------------------------------------------------------------------------
    def next_along(self, mesh: Any, before: int, vertex: int) -> int | None:
        """
        Finds the way straight on through a vertex, for walking an edge loop.

        Args:
            mesh: The mesh trait.
            before: The vertex which was come from, which is beside the other.
            vertex: The vertex.

        Returns:
            The next vertex, or None at a border, at a pole or beside a polygon which is
            not a quad.

        """
        arrived = mesh.find_edge(before, vertex)
        if arrived is None:
            raise ValueError(f"There is no edge between vertices {before} and {vertex}")

        polygons = mesh.edge_faces(arrived)
        edges = mesh.vertex_edges(vertex)
        if len(edges) != 4 or any(
            len(mesh.face_vertices(polygon)) != 4
            for polygon in polygons
        ):
            return None

        ahead = [
            edge
            for edge in edges
            if edge != arrived and set(polygons).isdisjoint(mesh.edge_faces(edge))
        ]
        return self._other_end(mesh=mesh, edge=ahead[0], vertex=vertex) if len(ahead) == 1 else None

    # ------------------------------------------------------------------------------------------------------------------
    def edge_loop(self, mesh: Any, first: int, second: int) -> np.ndarray:
        """
        Follows the edge loop through two neighbours, both ways, until it ends or comes
        back round.

        Args:
            mesh: The mesh trait.
            first: One vertex.
            second: The one beside it.

        Returns:
            The vertex ids, sorted, which always have both of these.

        """
        found = {first, second}
        for before, vertex in ((first, second), (second, first)):
            following = self.next_along(mesh=mesh, before=before, vertex=vertex)
            while following is not None and following not in found:
                found.add(following)
                before, vertex = vertex, following
                following = self.next_along(mesh=mesh, before=before, vertex=vertex)
        return np.array(sorted(found), dtype=np.int64)

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _other_end(mesh: Any, edge: int, vertex: int) -> int:
        """
        Gives the vertex at the other end of an edge.

        Args:
            mesh: The mesh trait.
            edge: The edge id.
            vertex: The vertex at one end.

        Returns:
            The vertex id.

        """
        start, end = mesh.edge_vertices(edge)
        return end if start == vertex else start

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _edges(mesh: Any) -> np.ndarray:
        """
        Gives the edges of a mesh as an array.

        Args:
            mesh: The mesh trait.

        Returns:
            The pairs of vertex ids, shape (E, 2).

        """
        return np.array(mesh.edges(), dtype=np.int64).reshape(-1, 2)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _mask(mesh: Any, vertices: Sequence[int]) -> np.ndarray:
        """
        Says which vertices of a mesh are among some.

        Args:
            mesh: The mesh trait.
            vertices: The vertex ids.

        Returns:
            A bool for each vertex of the mesh.

        """
        mask = np.zeros(mesh.vertex_count(), dtype=bool)
        mask[np.asarray(vertices, dtype=np.int64)] = True
        return mask
