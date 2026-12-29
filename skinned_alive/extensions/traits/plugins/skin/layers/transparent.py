import numpy as np
from numpy.typing import NDArray

from skinned_alive import resources
from skinned_alive.extensions.traits.plugins.skin.layer_factory import SkinLayer


# ----------------------------------------------------------------------------------------------------------------------
class TransparentLayer(SkinLayer):
    """
    Uses the total weight of a vertex as its opacity. A vertex whose weights add
    up to 0.3 is 30% this layer and 70% the layers below.

    Normalising this kind of layer makes it opaque wherever it has weights.
    """
    identifier = 'transparent'
    icon = resources.icon("layer_transparent")
    sums_to_one = False

    # ------------------------------------------------------------------------------------------------------------------
    def opacity(self, totals: NDArray[np.float32]) -> NDArray:
        """
        Returns the total weight of each vertex as its opacity, capped at 1.0.

        Args:
            totals: The total weight of each vertex on this layer, as a single column.

        Returns:
            An array of the same shape holding the opacity of each vertex.

        """
        return np.minimum(totals, 1.0)
