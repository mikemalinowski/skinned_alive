"""
Converting model values into what pygfx expects. The maths itself lives in
skinned_alive.lib; this is only the pygfx side, which works in float32.
"""
from collections.abc import Sequence

import numpy as np

from ..lib import Matrix4


# ----------------------------------------------------------------------------------------------------------------------
def to_gfx_matrix(matrix: Matrix4 | Sequence[Sequence[float]]) -> np.ndarray:
    """
    Converts a model matrix to a pygfx one. Both use column vectors with the
    translation in the last column, so this is only a change of type.

    Args:
        matrix: The model matrix, as a Matrix4 or nested rows of four floats.

    Returns:
        A 4x4 float32 numpy array.

    """
    return Matrix4(matrix).raw().astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
def to_gfx_translation_matrix(matrix: Matrix4 | Sequence[Sequence[float]]) -> np.ndarray:
    """
    Returns a pygfx matrix with only the translation of the given one, for
    things which should not be rotated or scaled, such as a joint marker or a
    label.

    Args:
        matrix: The model matrix, as a Matrix4 or nested rows of four floats.

    Returns:
        A 4x4 float32 numpy array holding only the translation.

    """
    # -- Start from identity so that rotation and scale are dropped
    result = np.eye(4, dtype=np.float32)
    result[:3, 3] = Matrix4(matrix).translation.raw()
    return result
