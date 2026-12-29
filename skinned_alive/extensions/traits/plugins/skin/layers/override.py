import numpy as np
from numpy.typing import NDArray

from skinned_alive import resources
from skinned_alive.extensions.traits.plugins.skin.layer_factory import SkinLayer


# ----------------------------------------------------------------------------------------------------------------------
class OverrideLayer(SkinLayer):
    """
    Replaces the layers below wherever a vertex has any weight at all
    """
    identifier = 'override'
    icon = resources.icon("layer_override")

    # ------------------------------------------------------------------------------------------------------------------
    def opacity(self, totals: NDArray[np.float32]) -> NDArray:
        """
        Returns full opacity for every vertex with any weight on this layer, and
        none for vertices without weights.

        Args:
            totals: The total weight of each vertex on this layer, as a single column.

        Returns:
            An array of the same shape holding 1.0 or 0.0 for each vertex.

        """
        return np.where(totals > 0.0, 1.0, 0.0)
