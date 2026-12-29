"""
One target of a blendshape: a shape the mesh can be moved towards.
"""
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from skinned_alive.extensions.parameters.base import parameter_factory

# -- A vertex which moves by less than this in every shape is not stored. It is far
# -- too small to see, and leaves out what is only rounding.
SMALLEST_OFFSET = 1e-7


# ----------------------------------------------------------------------------------------------------------------------
class BlendshapeTarget:
    """
    How far each vertex is moved, and the amount of it which is used.

    There is usually one shape, which is reached in full at an amount of 1. A
    target with in-betweens has more, each reached at its own full amount. The
    vertices then go from shape to shape, starting from the rest shape at 0.
    Past the last shape they carry on in the same direction.

    Only the vertices which move are stored. Everything but the name and the
    amount is never changed, so an undo can keep the target itself.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        name: str,
        offsets: ArrayLike,
        full_amounts: Sequence[float] = (1.0,),
        vertices: ArrayLike | None = None,
        amount: float = 0.0,
    ):
        """
        Creates the target, raising ValueError if the numbers do not fit together.

        Args:
            name: The name of the target.
            offsets: How far each vertex is from where it was, as (vertices, 3)
                for one shape or (shapes, vertices, 3) for many.
            full_amounts: The amount at which each shape is reached. No two can
                be the same, and none can be 0.
            vertices: The id of each vertex in offsets, or None when they are for
                every vertex in order.
            amount: The amount to start with.

        """
        offsets = np.array(offsets, dtype=np.float64)
        if offsets.ndim == 2:
            offsets = offsets[np.newaxis]
        if offsets.ndim != 3 or offsets.shape[2] != 3 or not np.isfinite(offsets).all():
            raise ValueError(f"The target {name!r} needs three numbers for each vertex")

        full_amounts = [
            float(full_amount)
            for full_amount in full_amounts
        ]
        if len(full_amounts) != len(offsets) or len(set(full_amounts)) != len(full_amounts):
            raise ValueError(f"Each shape of the target {name!r} needs a full amount of its own")
        if 0.0 in full_amounts or not np.isfinite(full_amounts).all():
            raise ValueError(f"The full amounts of the target {name!r} must be numbers other than 0")

        if vertices is None:
            vertices = np.arange(offsets.shape[1])
        vertices = np.array(vertices, dtype=np.int64).reshape(-1)
        if len(vertices) != offsets.shape[1] or len(np.unique(vertices)) != len(vertices) or (vertices < 0).any():
            raise ValueError(f"The target {name!r} needs a different vertex for each offset")

        moves = (np.abs(offsets) >= SMALLEST_OFFSET).any(axis=(0, 2))
        order = np.argsort(full_amounts)

        self.name = name
        self.vertices: NDArray[np.int64] = vertices[moves]
        self.offsets: NDArray[np.float64] = offsets[order][:, moves]
        self.full_amounts: tuple[float, ...] = tuple(sorted(full_amounts))
        self.amount = parameter_factory().request("float")(value=amount)

    # ------------------------------------------------------------------------------------------------------------------
    def offsets_at(self, amount: float) -> NDArray[np.float64]:
        """
        Works out how far the vertices move for an amount.

        Args:
            amount: The amount.

        Returns:
            A new (vertices, 3) array, in the order of vertices.

        """
        # -- The two shapes the amount is between, one of which may be the rest
        # -- shape at 0. Past either end it is the last two.
        stops = sorted([0.0, *self.full_amounts])
        index = int(np.clip(np.searchsorted(stops, amount) - 1, 0, len(stops) - 2))
        lower, upper = stops[index], stops[index + 1]
        share = (amount - lower) / (upper - lower)

        moved = np.zeros_like(self.offsets[0])
        for full_amount, used in ((lower, 1.0 - share), (upper, share)):
            if full_amount != 0.0:
                moved += self.offsets[self.full_amounts.index(full_amount)] * used
        return moved
