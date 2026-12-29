"""
Selects vertices of meshes. Tools which work on vertex data, such as skin
weights, read this.
"""
import numpy as np
from numpy.typing import NDArray

import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class VertexSelection(skinned_alive.SelectionType):
    """
    The "vertices" selection: vertex ids of items with a mesh trait.
    """
    identifier = "vertices"
    required_traits = ["mesh"]
    holds_components = True

    # ------------------------------------------------------------------------------------------------------------------
    def valid_components(self, item: skinned_alive.Item, components: NDArray[np.int64]) -> NDArray[np.int64]:
        """
        Keeps only the vertex ids which the mesh still has, as its topology
        may have changed since they were selected.

        Args:
            item: The mesh item.
            components: The sorted, unique vertex ids.

        Returns:
            The ids which are still vertices of the mesh.

        """
        vertex_count = item.trait("mesh").vertex_count()
        return components[(components >= 0) & (components < vertex_count)]

    # ------------------------------------------------------------------------------------------------------------------
    def components_from_pick(
        self,
        item: skinned_alive.Item,
        pick_info: dict,
        drawable: skinned_alive.Drawable | None,
    ) -> list[int] | None:
        """
        Gives the vertex which was picked. A pick on a vertex point gives
        that vertex exactly. A pick on the mesh surface gives the nearest
        vertex. The drawable is asked for it, as it knows how its triangles or
        points map back to vertices.

        Args:
            item: The mesh item which was picked.
            pick_info: What pygfx's get_pick_info gave for the pick.
            drawable: The drawable which built the picked world object.

        Returns:
            The id of the picked vertex, or None if the pick was not on a
            vertex point or a mesh surface.

        """
        if drawable is None or drawable.identifier not in ("mesh", "mesh.vertices"):
            return None

        vertex_id = drawable.vertex_from_pick(pick_info=pick_info)
        if vertex_id is None:
            return None

        return [vertex_id]
