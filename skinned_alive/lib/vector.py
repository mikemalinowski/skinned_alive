"""
General vector maths. Functions here work on one vector or on many at once, one
per row, so they suit whole meshes.
"""
import numpy as np
from numpy.typing import NDArray


# ----------------------------------------------------------------------------------------------------------------------
def normalised(vectors: np.ndarray) -> NDArray[np.float64]:
    """
    Returns the vectors scaled to a length of one. Vectors with no length are
    returned as they are, rather than dividing by zero.

    Args:
        vectors: A single vector, or many vectors with one per row.

    Returns:
        The normalised vectors as a float64 array of the same shape.

    """
    vectors = np.asarray(vectors, dtype=np.float64)

    # -- Divide by one rather than zero wherever a vector has no length
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(lengths > 0.0, lengths, 1.0)
