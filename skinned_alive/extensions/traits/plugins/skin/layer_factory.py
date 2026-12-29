"""
Skin layers, and the factory which finds them.

A skin is made of layers of weights. Each kind of layer is a plugin, which decides
how the weights of the layer are combined with those of the layers below it.

To add a kind of layer, put a file in the layers folder with a class based on
SkinLayer. Always import SkinLayer by its full path, like this:

    from skinned_alive.extensions.itemtypes.plugins.skin.layer_factory import SkinLayer
"""
import os

import factories
import numpy as np
from numpy.typing import NDArray

from skinned_alive import constants
from skinned_alive.extensions.libraries.base import disable_unsupported
from skinned_alive.extensions.parameters.base import parameter_factory


# ----------------------------------------------------------------------------------------------------------------------
class SkinLayer:
    """
    One layer of weights. Most kinds of layer only need to implement opacity.
    """
    identifier = ""

    # -- The path of an image, such as skinned_alive.resources.icon("stack"), or
    # -- None. It is shown next to the layers of this kind.
    icon: str | None = None

    # -- Whether an edit keeps the weights of each vertex adding up to one. Set
    # -- this to False when the total means something, such as an opacity.
    sums_to_one = True

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries = []

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, name: str, weights: NDArray[np.float32]) -> None:
        """
        Creates the layer, fully used (an alpha of 1.0).

        Args:
            name: The name of the layer, unique within its skin.
            weights: The weights of the layer, with one row per vertex and one column per bone.

        """
        self.name = name

        # -- One row per vertex and one column per bone
        self.weights = weights

        # -- How much of the layer shows on each vertex, from 0.0 to 1.0, or None
        # -- until it is painted. It may be shorter than the weights, and the
        # -- vertices it does not reach are at 1.0. Replaced, never changed.
        self.mask: NDArray[np.float32] | None = None

        # -- How much of the layer is used, from 0.0 (none of it) to 1.0, as a
        # -- parameter so that other items can drive it
        self.parameters = {
            "alpha": parameter_factory().request("float")(value=1.0),
        }

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def alpha(self) -> float:
        """
        Returns how much of the layer is used. A driven alpha may be outside
        0.0 to 1.0, so it is kept within.

        Returns:
            The alpha, from 0.0 to 1.0.

        """
        return min(1.0, max(0.0, self.parameters["alpha"].get()))

    # ------------------------------------------------------------------------------------------------------------------
    def opacity(self, totals: NDArray[np.float32]) -> NDArray:
        """
        Returns how much each vertex hides the layers below it, from 0.0 to 1.0.
        This is before the alpha of the layer is used.

        Args:
            totals: The total weight each vertex has on this layer. It has one row
                per vertex and a single column.

        Returns:
            The opacity of each vertex, which must be the same shape as totals.

        """
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    def mask_values(self) -> NDArray[np.float32]:
        """
        Gives the mask with a value for every vertex the layer has weights for.

        Returns:
            A new array, which is 1.0 everywhere when no mask was painted.

        """
        values = np.ones(len(self.weights), dtype=np.float32)
        if self.mask is not None:
            count = min(len(values), len(self.mask))
            values[:count] = self.mask[:count]
        return values

    # ------------------------------------------------------------------------------------------------------------------
    def combine(self, below: NDArray[np.float32], vertices: NDArray | slice = slice(None)) -> NDArray[np.float32]:
        """
        Returns the weights of this layer combined with those of every layer
        below it. Both have one row per vertex and one column per bone.

        Args:
            below: The combined weights of every layer below this one.
            vertices: Which vertices the rows of below are, or every one.

        Returns:
            The combined weights, the same shape as below.

        """
        # -- Work out how much each vertex hides the layers below, scaled by
        # -- its mask and by how much of this layer is used
        weights = self.weights[vertices]
        totals = weights.sum(axis=1, keepdims=True)
        opacity = np.asarray(self.opacity(totals), dtype=np.float32) * np.float32(self.alpha)
        if self.mask is not None:
            opacity = opacity * self.mask_values()[vertices, np.newaxis]

        # -- Blend from the layers below towards the normalised weights of this one
        return below * (1.0 - opacity) + normalised_weights(weights=weights) * opacity


# ----------------------------------------------------------------------------------------------------------------------
def normalised_weights(weights: NDArray[np.float32]) -> NDArray[np.float32]:
    """
    Returns the weights with each vertex adding up to one. Vertices with no
    weights are left as they are.

    Args:
        weights: The weights, with one row per vertex and one column per bone.

    Returns:
        A new array of normalised weights, the same shape as the one given.

    """
    # -- Vertices with no weights are divided by one, so they stay at zero
    # -- rather than becoming NaN
    totals = weights.sum(axis=1, keepdims=True)
    totals[totals == 0.0] = 1.0
    return weights / totals


# ----------------------------------------------------------------------------------------------------------------------
class SkinLayerFactory(factories.Factory):
    """
    Finds the kinds of skin layer, from the layers folder and from the plugin
    paths in the environment.
    """

    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Creates the factory, looking for SkinLayer classes keyed by their
        identifier.

        """
        super().__init__(
            abstract=SkinLayer,
            plugin_identifier="identifier",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "layers",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls) -> "SkinLayerFactory":
        """
        Returns the one shared factory, creating it the first time it is asked for.

        Returns:
            The shared SkinLayerFactory.

        """
        if cls.instance is None:
            cls.instance = cls()
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
def skin_layer_factory() -> SkinLayerFactory:
    """
    Returns the shared factory of skin layer types.

    Returns:
        The shared SkinLayerFactory.

    """
    return SkinLayerFactory.as_singular()
