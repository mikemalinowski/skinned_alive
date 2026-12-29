"""
Where the pivot of the transform tools is, and which way its axes point.
"""
import enum

import numpy as np

from skinned_alive.extensions.tools.plugins.transform import targets


# ----------------------------------------------------------------------------------------------------------------------
class PivotSpace(enum.Enum):
    """
    Which way the pivot's axes point.
    """

    # -- The world's axes
    WORLD = "world"

    # -- The reference element's own axes
    LOCAL = "local"

    # -- The axes of what the reference element is relative to: its parent
    # -- item, or the mesh of a vertex
    PARENT = "parent"

    # -- The axes of the transform layer below the active one, or of the parent when
    # -- the base layer is active. For a vertex it is the same as PARENT.
    LAYER = "layer"


# ----------------------------------------------------------------------------------------------------------------------
class PivotPosition(enum.Enum):
    """
    Where the pivot sits. The reference element, whose axes the Local, Parent
    and Layer spaces use, is the first element for FIRST, the one the gizmo sits
    on for INDIVIDUAL, and the last otherwise.
    """

    # -- The average position of everything selected
    CENTER = "center"

    # -- The element selected first
    FIRST = "first"

    # -- The element selected last
    LAST = "last"

    # -- Each item turns and scales around its own transform. The gizmo sits on the last
    # -- selected item which is not below another. Vertices have no transform of their
    # -- own, so for them it is the same as CENTER.
    INDIVIDUAL = "individual"


# ----------------------------------------------------------------------------------------------------------------------
def reference_of(capture: targets.Capture, position: PivotPosition) -> targets.Reference:
    """
    Gives the element whose axes Local, Parent and Layer use. For Center it is the
    element selected last, as in Maya.

    Args:
        capture: The captured selection.
        position: Where the pivot sits.

    Returns:
        The Reference.

    """
    if position is PivotPosition.INDIVIDUAL and capture.last_uncarried is not None:
        return capture.last_uncarried
    return capture.first if position is PivotPosition.FIRST else capture.last


# ----------------------------------------------------------------------------------------------------------------------
def pivot_frame(capture: targets.Capture | None, space: PivotSpace, position: PivotPosition) -> np.ndarray | None:
    """
    Works out the pivot of a capture: where it sits, from the pivot position,
    and which way its axes point, from the space.

    Args:
        capture: The captured selection, or None.
        space: Which way the axes point.
        position: Where the pivot sits.

    Returns:
        The pivot as a 4x4 matrix with no scale, or None when there is no
        capture.

    """
    if capture is None or not len(capture.positions):
        return None

    reference = reference_of(capture=capture, position=position)

    if position is PivotPosition.INDIVIDUAL and capture.last_uncarried is not None:
        return own_frame(reference=reference, space=space)

    if position in (PivotPosition.CENTER, PivotPosition.INDIVIDUAL):
        origin = capture.positions.mean(axis=0)
    elif position is PivotPosition.FIRST:
        origin = capture.positions[0]
    else:
        origin = capture.positions[-1]

    frame = own_frame(reference=reference, space=space)
    frame[:3, 3] = origin
    return frame


# ----------------------------------------------------------------------------------------------------------------------
def own_frame(reference: targets.Reference, space: PivotSpace, at_layer: bool = False) -> np.ndarray:
    """
    Works out the pivot of one element on its own, which sits on it.

    Args:
        reference: The Reference of the element.
        space: Which way the axes point.
        at_layer: Whether to take the active layer of an item in place of the item,
            which the layers above may have moved away from it.

    Returns:
        The pivot as a 4x4 matrix with no scale.

    """
    matrix = reference.world_matrix
    if at_layer:
        matrix = reference.layer_below_matrix @ reference.layer_matrix

    if space is PivotSpace.LOCAL:
        rotation = rotation_of(matrix=matrix)
    elif space is PivotSpace.PARENT:
        rotation = rotation_of(matrix=reference.parent_matrix)
    elif space is PivotSpace.LAYER:
        rotation = rotation_of(matrix=reference.layer_below_matrix)
    else:
        rotation = np.eye(3)

    frame = np.eye(4)
    frame[:3, :3] = rotation
    frame[:3, 3] = matrix[:3, 3]
    return frame


# ----------------------------------------------------------------------------------------------------------------------
def rotation_of(matrix: np.ndarray) -> np.ndarray:
    """
    Gives the rotation of a matrix, without its scale, shear or mirroring.

    Args:
        matrix: A 4x4 matrix.

    Returns:
        The 3x3 rotation.

    """
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64)[:3, :3])
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] = -u[:, -1]
        rotation = u @ vt
    return rotation
