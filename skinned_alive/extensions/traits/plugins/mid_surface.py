from typing import Any

import numpy as np
from numpy.typing import NDArray

import skinned_alive
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class MidSurfaceTrait(skinned_alive.ItemTrait):
    """
    Marks a mesh as lying half way through the thickness of another, and remembers which
    of its vertices each vertex of that one goes with. That is how weights painted on it
    can be given back to both sides, also after the scene was saved and loaded.
    """

    identifier = 'mid_surface'
    icon = resources.icon("mid_surface")

    required_traits = [
        "mesh",
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates the trait, which is not linked to anything yet.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(MidSurfaceTrait, self).__init__(*args, **kwargs)

        # -- By guid, so that it does not matter if that mesh is deleted and undone
        self._source_guid: str | None = None

        # -- How many vertices both meshes had, as the ids mean nothing if that changes
        self._vertex_counts: tuple[int, int] = (0, 0)

        # -- Some vertices of the source, the vertices here each goes with, and how much
        # -- of each one
        self._source_vertices: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self._vertices: NDArray[np.int64] = np.zeros((0, 1), dtype=np.int64)
        self._factors: NDArray[np.float64] = np.zeros((0, 1), dtype=np.float64)

    # ------------------------------------------------------------------------------------------------------------------
    def source(self) -> skinned_alive.Item | None:
        """
        Returns the mesh this lies within.

        Returns:
            The mesh item, or None if it is not linked or that mesh is not in the scene.

        """
        if self._source_guid is None:
            return None
        found = self.item().scene().find_item(self._source_guid)
        return found if found is not None and found.has_trait("mesh") else None

    # ------------------------------------------------------------------------------------------------------------------
    def is_up_to_date(self) -> bool:
        """
        Returns whether the vertices it remembers are still the same ones.

        Returns:
            False if there is no source, or either mesh has another number of vertices
            than it had.

        """
        source = self.source()
        return source is not None and self._vertex_counts == (
            source.trait("mesh").vertex_count(),
            self.item().trait("mesh").vertex_count(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def links(self) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        """
        Returns what each vertex of the source goes with.

        Returns:
            The vertex ids of the source, shape (L,), the vertex ids here for each, shape
            (L, K), and how much of each there is, which adds up to one.

        """
        return self._source_vertices.copy(), self._vertices.copy(), self._factors.copy()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Link mid surface")
    def set_links(
        self,
        source: skinned_alive.Item,
        source_vertices: NDArray[np.int64],
        vertices: NDArray[np.int64],
        factors: NDArray[np.float64],
    ) -> tuple[None, tuple]:
        """
        Remembers the mesh this lies within, and what each of its vertices goes with.

        Args:
            source: The mesh item.
            source_vertices: Some of its vertex ids, shape (L,).
            vertices: The vertex ids here which each goes with, shape (L, K).
            factors: How much of each one there is, shape (L, K).

        Returns:
            Nothing, and the previous links as the undo data.

        """
        previous = self._state()
        self._source_guid = source.guid()
        self._vertex_counts = (
            source.trait("mesh").vertex_count(),
            self.item().trait("mesh").vertex_count(),
        )
        self._source_vertices = np.array(source_vertices, dtype=np.int64)
        self._vertices = np.array(vertices, dtype=np.int64)
        self._factors = np.array(factors, dtype=np.float64)
        self.changed.emit()
        return None, previous

    # ------------------------------------------------------------------------------------------------------------------
    @set_links.undoer
    def _undo_set_links(
        self,
        source: skinned_alive.Item,
        source_vertices: NDArray[np.int64],
        vertices: NDArray[np.int64],
        factors: NDArray[np.float64],
        undo_data: tuple,
    ) -> None:
        """
        Puts back the links which set_links replaced.

        Args:
            source: The mesh item which was given.
            source_vertices: The vertex ids which were given.
            vertices: The vertex ids here which were given.
            factors: The amounts which were given.
            undo_data: The previous links.

        """
        (
            self._source_guid,
            self._vertex_counts,
            self._source_vertices,
            self._vertices,
            self._factors,
        ) = undo_data
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        Returns the links, with the mesh by its guid.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "source": self._source_guid,
            "vertex_counts": list(self._vertex_counts),
            "source_vertices": self._source_vertices.tolist(),
            "vertices": self._vertices.tolist(),
            "factors": self._factors.tolist(),
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        Restores the links.

        Args:
            data: A dictionary given by serialise.

        Returns:
            A warning if the mesh it lies within is not there, and otherwise nothing.

        """
        self._source_guid = data.get("source")
        self._vertex_counts = tuple(data.get("vertex_counts", (0, 0)))
        self._source_vertices = np.array(data.get("source_vertices", []), dtype=np.int64)
        count = len(self._source_vertices)
        self._vertices = np.array(data.get("vertices", []), dtype=np.int64).reshape(count, -1 if count else 1)
        self._factors = np.array(data.get("factors", []), dtype=np.float64).reshape(count, -1 if count else 1)
        if self._source_guid is not None and self.source() is None:
            return [f"{self.item()}: the mesh it was made from could not be found, so weights can not be copied back"]
        return []

    # ------------------------------------------------------------------------------------------------------------------
    def _state(self) -> tuple:
        """
        Gives everything this holds, to put back later.

        Returns:
            The attributes.

        """
        return (
            self._source_guid,
            self._vertex_counts,
            self._source_vertices,
            self._vertices,
            self._factors,
        )
