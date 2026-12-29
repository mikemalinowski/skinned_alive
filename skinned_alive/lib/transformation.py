"""
Matrix and rotation maths. Everything in skinned_alive which works with
transforms follows these conventions:

    * Matrices are 4x4 and row-major, indexed m[row][column].
    * Column vectors are used, so the translation lives in the last column and
      ChildWorld = ParentWorld * ChildLocal.
    * Euler rotations are in degrees, always given as [x, y, z]. They use the
      XYZ rotation order unless another is given, meaning X is applied first,
      then Y, then Z (R = Rz * Ry * Rx). See ROTATION_ORDERS for the others.
    * Quaternions are [x, y, z, w].
    * Decomposing a matrix into position, rotation and scale assumes the matrix
      has no shear. A mirrored matrix gives a negative X scale.

These functions are the engine underneath the value types in skinned_alive.lib.types.transform.
They work on plain numpy arrays (lists are accepted too) and return numpy
float64, so batch code such as skinning can use them without making objects.
"""
import math

import numpy as np


# -- Below this a length, scale or angle is treated as zero
EPSILON = 1e-9

# -- The euler rotation orders, each naming the axes in the order they are
# -- applied. "xyz" applies X first, giving R = Rz * Ry * Rx.
ROTATION_ORDERS = (
    "xyz",
    "yzx",
    "zxy",
    "xzy",
    "yxz",
    "zyx",
)


# -- Matrices
# ----------------------------------------------------------------------------------------------------------------------
def identity() -> np.ndarray:
    """
    Returns a new 4x4 identity matrix.

    Returns:
        A float64 4x4 identity matrix.

    """
    return np.eye(4, dtype=np.float64)


# ----------------------------------------------------------------------------------------------------------------------
def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Returns a * b. With column vectors this applies b first, then a.

    Args:
        a: The left hand 4x4 matrix, applied second.
        b: The right hand 4x4 matrix, applied first.

    Returns:
        The combined 4x4 matrix.

    """
    return _matrix4(value=a) @ _matrix4(value=b)


# ----------------------------------------------------------------------------------------------------------------------
def determinant3(matrix: np.ndarray) -> float:
    """
    Returns the determinant of the upper 3x3, which is negative when the
    matrix is mirrored and zero when it has a zero scale.

    Args:
        matrix: A matrix of at least 3x3, only the upper 3x3 is used.

    Returns:
        The determinant of the upper 3x3.

    """
    upper = np.asarray(matrix, dtype=np.float64)[:3, :3]
    return float(np.linalg.det(upper))


# ----------------------------------------------------------------------------------------------------------------------
def inverse(matrix: np.ndarray) -> np.ndarray:
    """
    Returns the inverse of an affine matrix. Shear is fine, a zero scale is not.

    Args:
        matrix: The 4x4 affine matrix to invert.

    Returns:
        The inverted 4x4 matrix.

    """
    matrix = _matrix4(value=matrix)
    upper = matrix[:3, :3]

    # -- A zero scale cannot be undone, so refuse it rather than give nonsense
    if determinant3(matrix=upper) == 0.0:
        raise ValueError("Cannot invert a matrix with a zero scale")

    try:
        upper_inverse = np.linalg.inv(upper)
    except np.linalg.LinAlgError:
        raise ValueError("Cannot invert a matrix with a zero scale") from None

    # -- For an affine matrix the inverse translation is the original
    # -- translation taken back through the inverse of the upper 3x3
    result = identity()
    result[:3, :3] = upper_inverse
    result[:3, 3] = -upper_inverse @ matrix[:3, 3]
    return result


# ----------------------------------------------------------------------------------------------------------------------
def translation(matrix: np.ndarray) -> np.ndarray:
    """
    Returns the translation of a matrix as [x, y, z], such as the world
    position of an item from its world matrix.

    Args:
        matrix: The 4x4 matrix to read from.

    Returns:
        A copy of the translation as [x, y, z].

    """
    return _matrix4(value=matrix)[:3, 3].copy()


# ----------------------------------------------------------------------------------------------------------------------
def decompose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits a matrix into a position, a 3x3 rotation and a scale. The matrix
    must not have shear.

    Args:
        matrix: The 4x4 matrix to split.

    Returns:
        A tuple of the position [x, y, z], the 3x3 rotation and the
        scale [x, y, z].

    """
    matrix = _matrix4(value=matrix)
    position = matrix[:3, 3].copy()

    # -- Scale is the length of each axis (column)
    scale = np.linalg.norm(matrix[:3, :3], axis=0)

    # -- A negative determinant means the matrix is mirrored, which we
    # -- represent as a negative X scale
    if determinant3(matrix=matrix) < 0:
        scale[0] = -scale[0]

    # -- The rotation is each axis with its scale divided back out
    rotation = np.zeros((3, 3), dtype=np.float64)
    for column in range(3):
        if abs(scale[column]) < EPSILON:
            # -- A zero scale loses the axis direction, fall back to identity
            rotation[column, column] = 1.0
            continue
        rotation[:, column] = matrix[:3, column] / scale[column]

    return position, rotation, scale


# ----------------------------------------------------------------------------------------------------------------------
def compose(position: np.ndarray, rotation: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Builds a matrix from a position, a 3x3 rotation and a scale.

    Args:
        position: The translation as [x, y, z].
        rotation: The 3x3 rotation.
        scale: The scale of each axis as [x, y, z].

    Returns:
        The composed 4x4 matrix.

    """
    # -- Scaling the rotation's columns scales each axis
    matrix = identity()
    matrix[:3, :3] = _matrix3(value=rotation) * _vector3(value=scale)
    matrix[:3, 3] = _vector3(value=position)
    return matrix


# ----------------------------------------------------------------------------------------------------------------------
def faded(matrix: np.ndarray, alpha: float) -> np.ndarray:
    """
    Returns the matrix part of the way from identity, where an alpha of 0.0 is
    identity and 1.0 is the whole matrix. The rotation takes the shortest way
    round.

    Args:
        matrix: The 4x4 matrix to fade.
        alpha: How much of the matrix to keep, from 0.0 to 1.0.

    Returns:
        The faded 4x4 matrix.

    """
    matrix = _matrix4(value=matrix)
    if alpha == 1.0:
        return matrix.copy()

    # -- Fade the position, rotation and scale separately, each towards its
    # -- identity value, and build the matrix again from them
    position, rotation, scale = decompose(matrix=matrix)
    return compose(
        position=position * alpha,
        rotation=quaternion_to_rotation(
            quaternion=faded_quaternion(
                quaternion=rotation_to_quaternion(rotation=rotation),
                alpha=alpha,
            ),
        ),
        scale=1.0 + (scale - 1.0) * alpha,
    )


# -- Rotations
# ----------------------------------------------------------------------------------------------------------------------
def euler_to_rotation(euler: np.ndarray, order: str = "xyz") -> np.ndarray:
    """
    Converts [x, y, z] degrees to a 3x3 rotation. The values are always given
    by axis; the order says which axis is applied first.

    Args:
        euler: The rotation as [x, y, z] degrees.
        order: One of ROTATION_ORDERS, such as "xyz" for X first, then Y,
            then Z.

    Returns:
        The 3x3 rotation.

    """
    _validate_rotation_order(order=order)
    if order != "xyz":
        return _ordered_euler_to_rotation(euler=euler, order=order)

    x, y, z = np.radians(_vector3(value=euler))
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)

    # -- R = Rz * Ry * Rx
    return np.array(
        [
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
            [-sy, cy * sx, cx * cy],
        ],
        dtype=np.float64,
    )


# ----------------------------------------------------------------------------------------------------------------------
def rotation_to_euler(rotation: np.ndarray, order: str = "xyz") -> np.ndarray:
    """
    Converts a 3x3 rotation to [x, y, z] degrees in the given order.

    Args:
        rotation: The 3x3 rotation.
        order: One of ROTATION_ORDERS, such as "xyz" for X first, then Y,
            then Z.

    Returns:
        The rotation as [x, y, z] degrees.

    """
    _validate_rotation_order(order=order)
    if order != "xyz":
        return _ordered_rotation_to_euler(rotation=rotation, order=order)

    r = _matrix3(value=rotation)

    # -- Clamp before asin, as rounding can push the value just outside -1 to 1
    y = math.asin(max(-1.0, min(1.0, -r[2, 0])))

    if abs(math.cos(y)) > 1e-6:
        x = math.atan2(r[2, 1], r[2, 2])
        z = math.atan2(r[1, 0], r[0, 0])

    else:
        # -- Gimbal lock, X and Z rotate around the same axis so we put all of
        # -- the rotation into X
        x = math.atan2(-r[1, 2], r[1, 1])
        z = 0.0

    return np.degrees(np.array([x, y, z], dtype=np.float64))


# ----------------------------------------------------------------------------------------------------------------------
def _validate_rotation_order(order: str) -> None:
    """
    Raises ValueError if the order is not one of ROTATION_ORDERS.

    Args:
        order: The rotation order to check.

    """
    if order not in ROTATION_ORDERS:
        raise ValueError(f"{order!r} is not a rotation order, use one of {ROTATION_ORDERS}")


# ----------------------------------------------------------------------------------------------------------------------
def _axis_rotation(axis: int, angle: float) -> np.ndarray:
    """
    Returns the 3x3 rotation around one axis.

    Args:
        axis: 0 for X, 1 for Y or 2 for Z.
        angle: The angle in radians.

    Returns:
        The 3x3 rotation.

    """
    cos, sin = math.cos(angle), math.sin(angle)

    # -- The two axes which turn, in the order which keeps it right handed
    first, second = (axis + 1) % 3, (axis + 2) % 3

    rotation = np.eye(3, dtype=np.float64)
    rotation[first, first] = cos
    rotation[first, second] = -sin
    rotation[second, first] = sin
    rotation[second, second] = cos
    return rotation


# ----------------------------------------------------------------------------------------------------------------------
def _ordered_euler_to_rotation(euler: np.ndarray, order: str) -> np.ndarray:
    """
    Converts [x, y, z] degrees to a 3x3 rotation in any rotation order.

    Args:
        euler: The rotation as [x, y, z] degrees.
        order: One of ROTATION_ORDERS.

    Returns:
        The 3x3 rotation.

    """
    angles = np.radians(_vector3(value=euler))

    # -- Each axis is applied after those before it, so it multiplies on the left
    rotation = np.eye(3, dtype=np.float64)
    for letter in order:
        axis = "xyz".index(letter)
        rotation = _axis_rotation(axis=axis, angle=angles[axis]) @ rotation
    return rotation


# ----------------------------------------------------------------------------------------------------------------------
def _ordered_rotation_to_euler(rotation: np.ndarray, order: str) -> np.ndarray:
    """
    Converts a 3x3 rotation to [x, y, z] degrees in any rotation order. This
    is the XYZ extraction with the axes renamed, and the signs flipped for the
    orders which run against x, y, z.

    Args:
        rotation: The 3x3 rotation.
        order: One of ROTATION_ORDERS.

    Returns:
        The rotation as [x, y, z] degrees.

    """
    r = _matrix3(value=rotation)

    # -- The axes applied first, second and third
    first, second, third = [
        "xyz".index(letter)
        for letter in order
    ]
    sign = 1.0 if order in ("xyz", "yzx", "zxy") else -1.0

    # -- Clamp before asin, as rounding can push the value just outside -1 to 1
    middle = math.asin(max(-1.0, min(1.0, -sign * r[third, first])))

    if abs(math.cos(middle)) > 1e-6:
        start = math.atan2(sign * r[third, second], r[third, third])
        end = math.atan2(sign * r[second, first], r[first, first])

    else:
        # -- Gimbal lock, the first and last axes turn around the same axis so
        # -- we put all of the rotation into the first
        start = math.atan2(-sign * r[second, third], r[second, second])
        end = 0.0

    angles = np.zeros(3, dtype=np.float64)
    angles[first] = start
    angles[second] = middle
    angles[third] = end
    return np.degrees(angles)


# ----------------------------------------------------------------------------------------------------------------------
def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    """
    Converts a quaternion [x, y, z, w] to a 3x3 rotation. It does not need to
    be unit length.

    Args:
        quaternion: The rotation as [x, y, z, w].

    Returns:
        The 3x3 rotation.

    """
    # -- Normalise first, so that any length of quaternion is accepted
    q = _quaternion(value=quaternion)
    length = float(np.linalg.norm(q))
    if length < EPSILON:
        raise ValueError("Cannot use a zero length quaternion as a rotation")
    x, y, z, w = q / length

    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# ----------------------------------------------------------------------------------------------------------------------
def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """
    Converts a 3x3 rotation to a quaternion [x, y, z, w].

    Args:
        rotation: The 3x3 rotation.

    Returns:
        The rotation as [x, y, z, w].

    """
    r = _matrix3(value=rotation)
    trace = r[0, 0] + r[1, 1] + r[2, 2]

    # -- Work from whichever of w, x, y or z is largest, so that the value
    # -- divided by is never close to zero
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s

    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s

    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s

    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    return np.array([x, y, z, w], dtype=np.float64)


# ----------------------------------------------------------------------------------------------------------------------
def faded_quaternion(quaternion: np.ndarray, alpha: float) -> np.ndarray:
    """
    Returns the rotation part of the way from none, where an alpha of 1.0 is
    the whole rotation. It takes the shortest way round.

    Args:
        quaternion: The rotation as [x, y, z, w].
        alpha: How much of the rotation to keep, from 0.0 to 1.0.

    Returns:
        The faded rotation as [x, y, z, w].

    """
    x, y, z, w = _quaternion(value=quaternion)

    # -- A quaternion and its negative are the same rotation, the one with a
    # -- positive w is the shorter way round
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w

    # -- A quaternion holds half of the angle: w is its cosine, and the length
    # -- of x, y, z is its sine
    sine = math.sqrt(x * x + y * y + z * z)
    if sine < EPSILON:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # -- Scale the angle, keeping the axis the same
    half_angle = math.atan2(sine, w) * alpha
    ratio = math.sin(half_angle) / sine
    return np.array([x * ratio, y * ratio, z * ratio, math.cos(half_angle)], dtype=np.float64)


# -- Converting arguments, checking their shape
# ----------------------------------------------------------------------------------------------------------------------
def _matrix4(value: np.ndarray) -> np.ndarray:
    """
    Accepts a 4x4 matrix, or a flat sequence of 16 values in row-major order.

    Args:
        value: The matrix, as anything numpy can turn into an array.

    Returns:
        The matrix as a float64 4x4 array.

    """
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape == (16,):
        matrix = matrix.reshape(4, 4)
    if matrix.shape != (4, 4):
        raise ValueError(f"A matrix must be 4x4 or a flat list of 16 values, got shape {matrix.shape}")
    return matrix


# ----------------------------------------------------------------------------------------------------------------------
def _matrix3(value: np.ndarray) -> np.ndarray:
    """
    Accepts a 3x3 matrix, raising a ValueError for any other shape.

    Args:
        value: The matrix, as anything numpy can turn into an array.

    Returns:
        The matrix as a float64 3x3 array.

    """
    return _shaped(value=value, shape=(3, 3), description="3x3 matrix")


# ----------------------------------------------------------------------------------------------------------------------
def _vector3(value: np.ndarray) -> np.ndarray:
    """
    Accepts a vector of 3 values, raising a ValueError for any other shape.

    Args:
        value: The vector, as anything numpy can turn into an array.

    Returns:
        The vector as a float64 array of 3 values.

    """
    return _shaped(value=value, shape=(3,), description="vector of 3 values")


# ----------------------------------------------------------------------------------------------------------------------
def _quaternion(value: np.ndarray) -> np.ndarray:
    """
    Accepts a quaternion of 4 values, raising a ValueError for any other shape.

    Args:
        value: The quaternion as [x, y, z, w], as anything numpy can turn into an array.

    Returns:
        The quaternion as a float64 array of 4 values.

    """
    return _shaped(value=value, shape=(4,), description="quaternion of 4 values [x, y, z, w]")


# ----------------------------------------------------------------------------------------------------------------------
def _shaped(value: np.ndarray, shape: tuple[int, ...], description: str) -> np.ndarray:
    """
    Turns a value into a float64 array, checking that it has the given shape.

    Args:
        value: The value, as anything numpy can turn into an array.
        shape: The shape the array must have.
        description: What the value should be, used in the error message.

    Returns:
        The value as a float64 array.

    """
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"Expected a {description}, got shape {array.shape}")
    return array
