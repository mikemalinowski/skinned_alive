"""
Turns values of the SDK into ours and back: matrices, rotation orders, arrays and
names.

SDK matrices hold the translation in the last row, and ours in the last column.
They are transposed here and nowhere else.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

import skinned_alive
from skinned_alive.lib import Matrix4

from .sdk import fbx

# -- Our name for each rotation order. Both name the axes in the order they are
# -- applied, so eEulerXYZ is "xyz".
ROTATION_ORDERS = {
    "xyz": fbx.EFbxRotationOrder.eEulerXYZ,
    "xzy": fbx.EFbxRotationOrder.eEulerXZY,
    "yzx": fbx.EFbxRotationOrder.eEulerYZX,
    "yxz": fbx.EFbxRotationOrder.eEulerYXZ,
    "zxy": fbx.EFbxRotationOrder.eEulerZXY,
    "zyx": fbx.EFbxRotationOrder.eEulerZYX,
}

# -- How many names a message lists before it only counts the rest
NAMES_IN_A_MESSAGE = 8


# ----------------------------------------------------------------------------------------------------------------------
def matrix_from_sdk(matrix: fbx.FbxAMatrix, centimetres: float = 1.0) -> Matrix4:
    """
    Gives an SDK matrix as one of ours, in centimetres.

    Args:
        matrix: The SDK matrix.
        centimetres: How many centimetres one unit of the file is. Only the
            translation is multiplied by it, so no scale is added.

    Returns:
        The matrix.

    """
    values = np.array(
        [
            [
                matrix.Get(row, column)
                for column in range(4)
            ]
            for row in range(4)
        ],
        dtype=np.float64,
    ).T
    values[:3, 3] *= centimetres
    return Matrix4(values)


# ----------------------------------------------------------------------------------------------------------------------
def matrix_to_sdk(matrix: Matrix4) -> tuple[fbx.FbxAMatrix, bool]:
    """
    Gives one of our matrices as an SDK one, which can only hold a translation,
    a rotation and a scale.

    Args:
        matrix: The matrix.

    Returns:
        A pair of the SDK matrix, and whether it is the same. It is not if the
        matrix had shear, which is lost.

    """
    position, rotation, scale = matrix.decompose()
    sdk_matrix = fbx.FbxAMatrix()
    sdk_matrix.SetTQS(
        fbx.FbxVector4(*position),
        fbx.FbxQuaternion(*rotation.to_quaternion()),
        fbx.FbxVector4(*scale),
    )
    return sdk_matrix, matrices_match(matrix_from_sdk(matrix=sdk_matrix), matrix)


# ----------------------------------------------------------------------------------------------------------------------
def matrices_match(first: Matrix4, second: Matrix4) -> bool:
    """
    Says whether two matrices are the same, as far as anyone could see. Files
    often hold numbers which have been through 32 bit floats.

    Args:
        first: One matrix.
        second: The other.

    Returns:
        True if they are the same.

    """
    first, second = first.raw(), second.raw()

    # -- What a float loses grows with how far from the origin something is
    size = max(1.0, float(np.abs(second).max()))
    return bool(np.abs(first - second).max() <= 1e-4 * size)


# ----------------------------------------------------------------------------------------------------------------------
def rotation_order_from_sdk(node: fbx.FbxNode) -> str:
    """
    Gives the rotation order of a node.

    Args:
        node: The node.

    Returns:
        One of our rotation orders. It is "xyz" for the spherical order, which we
        do not have. The rotation itself is still right, as that is read as a
        matrix.

    """
    node_order = node.GetRotationOrder(fbx.FbxNode.EPivotSet.eSourcePivot)
    for order, sdk_order in ROTATION_ORDERS.items():
        if sdk_order == node_order:
            return order
    return "xyz"


# ----------------------------------------------------------------------------------------------------------------------
def rows_from_sdk(vectors: Sequence[Any], size: int) -> NDArray[np.float64]:
    """
    Gives a list of SDK vectors as an array.

    Args:
        vectors: The SDK vectors.
        size: How many values of each to keep, as a 3D vector has a fourth.

    Returns:
        A (len(vectors), size) array.

    """
    rows = [
        tuple(vector)[:size]
        for vector in vectors
    ]
    return np.array(rows, dtype=np.float64).reshape(-1, size)


# ----------------------------------------------------------------------------------------------------------------------
def values_of(array: Any) -> list:
    """
    Reads the whole of an SDK layer array.

    Args:
        array: The array, from GetDirectArray or GetIndexArray.

    Returns:
        A list of its values.

    """
    return [
        array.GetAt(index)
        for index in range(array.GetCount())
    ]


# ----------------------------------------------------------------------------------------------------------------------
def unique_name(name: str, taken: set[str]) -> str:
    """
    Finds a name which is not taken, by adding a number, and takes it.

    Args:
        name: The name wanted.
        taken: The names which are taken. The result is added to it.

    Returns:
        The name, with a number on the end if it was taken.

    """
    result = name
    number = 1
    while result in taken:
        result = f"{name}{number}"
        number += 1
    taken.add(result)
    return result


# ----------------------------------------------------------------------------------------------------------------------
def listed(names: Sequence[str]) -> str:
    """
    Lists names for a message, without letting it get too long.

    Args:
        names: The names.

    Returns:
        The names with commas between, such as "a, b and 12 more".

    """
    shown = ", ".join(names[:NAMES_IN_A_MESSAGE])
    remaining = len(names) - NAMES_IN_A_MESSAGE
    return f"{shown} and {remaining} more" if remaining > 0 else shown


# ----------------------------------------------------------------------------------------------------------------------
def name_of(item: skinned_alive.Item) -> str:
    """
    Gives a name to call an item by, as items need not have one.

    Args:
        item: The item.

    Returns:
        Its name, or what it is, such as "mesh".

    """
    if item.name():
        return item.name()
    for trait_type in ("mesh", "bone", "material"):
        if item.has_trait(trait_type):
            return trait_type
    return "transform"
