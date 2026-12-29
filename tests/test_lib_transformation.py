"""
Checks skinned_alive.lib.transformation against the list based maths it
replaced, which is kept here as the reference. The two must agree for every
input, including mirrored matrices, zero scales, gimbal lock and each branch of
the quaternion conversion.
"""
import math

import numpy as np
import pytest

from skinned_alive.lib import transformation, vector

TOLERANCE = 1e-9


# ----------------------------------------------------------------------------------------------------------------------
# -- The original list based maths from TransformTrait, as the reference
# ----------------------------------------------------------------------------------------------------------------------
class Reference:
    _EPSILON = 1e-9

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def identity():
        """
        Builds a 4x4 identity matrix as nested lists.

        Returns:
            The identity matrix, one list per row.

        """
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def multiply(a, b):
        """
        Multiplies two 4x4 matrices given as nested lists.

        Args:
            a: The left hand matrix.
            b: The right hand matrix.

        Returns:
            The product a * b as nested lists.

        """
        return [
            [
                sum(
                    a[row][k] * b[k][column]
                    for k in range(4)
                )
                for column in range(4)
            ]
            for row in range(4)
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def determinant_3x3(m):
        """
        Works out the determinant of the upper left 3x3 part of a matrix.

        Args:
            m: The matrix, as nested lists of at least 3x3.

        Returns:
            The determinant, which is negative for a mirrored matrix and zero
            when any axis has a zero scale.

        """
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def inverse(cls, m):
        """
        Inverts an affine 4x4 matrix using the cross products of its axes.

        Args:
            m: The matrix to invert, as nested lists.

        Returns:
            The inverse matrix as nested lists.

        """
        determinant = cls.determinant_3x3(m)
        if determinant == 0.0:
            raise ValueError("Cannot invert a matrix with a zero scale")
        x, y, z = (
            [
                m[row][column]
                for row in range(3)
            ]
            for column in range(3)
        )
        result = cls.identity()
        for row, (a, b) in enumerate(((y, z), (z, x), (x, y))):
            axis = [
                (a[1] * b[2] - a[2] * b[1]) / determinant,
                (a[2] * b[0] - a[0] * b[2]) / determinant,
                (a[0] * b[1] - a[1] * b[0]) / determinant,
            ]
            result[row] = axis + [
                -sum(
                    axis[k] * m[k][3]
                    for k in range(3)
                ),
            ]
        return result

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def decompose(cls, matrix):
        """
        Splits a matrix into its position, rotation and scale. A mirrored
        matrix gets a negative x scale, and an axis with a zero scale gets an
        identity column in the rotation.

        Args:
            matrix: The matrix to split, as nested lists.

        Returns:
            A tuple of the position list, the 3x3 rotation as nested lists and
            the scale list.

        """
        position = [matrix[0][3], matrix[1][3], matrix[2][3]]
        scale = [
            math.sqrt(
                sum(
                    matrix[row][column] ** 2
                    for row in range(3)
                )
            )
            for column in range(3)
        ]
        if cls.determinant_3x3(matrix) < 0:
            scale[0] = -scale[0]
        rotation = [
            [0.0] * 3
            for _ in range(3)
        ]
        for column in range(3):
            if abs(scale[column]) < cls._EPSILON:
                rotation[column][column] = 1.0
                continue
            for row in range(3):
                rotation[row][column] = matrix[row][column] / scale[column]
        return position, rotation, scale

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def compose(cls, position, rotation, scale):
        """
        Builds a matrix from a position, rotation and scale.

        Args:
            position: The x, y and z position.
            rotation: The 3x3 rotation as nested lists.
            scale: The x, y and z scale, applied to the rotation's columns.

        Returns:
            The 4x4 matrix as nested lists.

        """
        matrix = cls.identity()
        for row in range(3):
            for column in range(3):
                matrix[row][column] = rotation[row][column] * scale[column]
            matrix[row][3] = position[row]
        return matrix

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def euler_to_rotation(euler):
        """
        Turns euler angles in degrees into a 3x3 rotation, applying x, then
        y, then z.

        Args:
            euler: The x, y and z angles in degrees.

        Returns:
            The 3x3 rotation as nested lists.

        """
        x, y, z = (
            math.radians(angle)
            for angle in euler
        )
        cx, sx = math.cos(x), math.sin(x)
        cy, sy = math.cos(y), math.sin(y)
        cz, sz = math.cos(z), math.sin(z)
        return [
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
            [-sy, cy * sx, cx * cy],
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def rotation_to_euler(r):
        """
        Turns a 3x3 rotation into euler angles in degrees. At gimbal lock the
        z angle is set to zero and x takes the whole twist.

        Args:
            r: The 3x3 rotation as nested lists.

        Returns:
            The x, y and z angles in degrees.

        """
        y = math.asin(max(-1.0, min(1.0, -r[2][0])))
        if abs(math.cos(y)) > 1e-6:
            x = math.atan2(r[2][1], r[2][2])
            z = math.atan2(r[1][0], r[0][0])
        else:
            x = math.atan2(-r[1][2], r[1][1])
            z = 0.0
        return [math.degrees(x), math.degrees(y), math.degrees(z)]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def quaternion_to_rotation(cls, quaternion):
        """
        Turns a quaternion into a 3x3 rotation, normalising it first.

        Args:
            quaternion: The x, y, z and w values, of any non zero length.

        Returns:
            The 3x3 rotation as nested lists.

        """
        x, y, z, w = quaternion
        length = math.sqrt(x * x + y * y + z * z + w * w)
        if length < cls._EPSILON:
            raise ValueError("Cannot use a zero length quaternion as a rotation")
        x, y, z, w = x / length, y / length, z / length, w / length
        return [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def rotation_to_quaternion(r):
        """
        Turns a 3x3 rotation into a quaternion, picking the branch from the
        trace or the largest diagonal value so the result stays accurate.

        Args:
            r: The 3x3 rotation as nested lists.

        Returns:
            The x, y, z and w values of the quaternion.

        """
        trace = r[0][0] + r[1][1] + r[2][2]
        if trace > 0:
            s = math.sqrt(trace + 1.0) * 2
            w, x, y, z = 0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s
        elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
            s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
            w, x, y, z = (r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s
        elif r[1][1] > r[2][2]:
            s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
            w, x, y, z = (r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s
        else:
            s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
            w, x, y, z = (r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s
        return [x, y, z, w]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def faded_quaternion(cls, quaternion, alpha):
        """
        Scales the angle of a quaternion's rotation by alpha, flipping it
        first if needed so it takes the short way round.

        Args:
            quaternion: The x, y, z and w values of a unit quaternion.
            alpha: How much of the rotation to keep, 0 for none and 1 for all.

        Returns:
            The faded quaternion's x, y, z and w values.

        """
        x, y, z, w = quaternion
        if w < 0.0:
            x, y, z, w = -x, -y, -z, -w
        sine = math.sqrt(x * x + y * y + z * z)
        if sine < cls._EPSILON:
            return [0.0, 0.0, 0.0, 1.0]
        half_angle = math.atan2(sine, w) * alpha
        ratio = math.sin(half_angle) / sine
        return [x * ratio, y * ratio, z * ratio, math.cos(half_angle)]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def faded(cls, matrix, alpha):
        """
        Fades a matrix towards the identity by fading its position, rotation
        and scale separately.

        Args:
            matrix: The matrix to fade, as nested lists.
            alpha: How much of the matrix to keep, 0 for none and 1 for all.

        Returns:
            The faded matrix, or the matrix itself when alpha is 1.

        """
        if alpha == 1.0:
            return matrix
        position, rotation, scale = cls.decompose(matrix)
        return cls.compose(
            [
                value * alpha
                for value in position
            ],
            cls.quaternion_to_rotation(cls.faded_quaternion(cls.rotation_to_quaternion(rotation), alpha)),
            [
                1.0 + (value - 1.0) * alpha
                for value in scale
            ],
        )


# ----------------------------------------------------------------------------------------------------------------------
# -- Inputs
_rng = np.random.default_rng(1234)

EULERS = (
    [[0, 0, 0], [90, 0, 0], [0, 90, 0], [0, -90, 0], [30, 90, 45], [10, -90, 70], [180, 0, 0], [0, 180, 0], [0, 0, 180]]
    + _rng.uniform(-180, 180, (40, 3)).tolist()
)

SCALES = [[1, 1, 1], [2, 0.5, 3], [-1, 1, 1], [1, -2, 1], [0, 1, 1], [-0.5, -0.5, -0.5]]


# ----------------------------------------------------------------------------------------------------------------------
def matrices(include_zero_scale=True):
    """
    Yields reference matrices built from each of the EULERS, cycling through
    the SCALES and using a random position.

    Args:
        include_zero_scale: Whether to also yield matrices with a zero scale
            on one axis.

    Returns:
        A generator of 4x4 matrices as nested lists.

    """
    for index, euler in enumerate(EULERS):
        scale = SCALES[index % len(SCALES)]
        if not include_zero_scale and 0 in scale:
            continue
        position = _rng.uniform(-5, 5, 3).tolist()
        yield Reference.compose(position, Reference.euler_to_rotation(euler), scale)


# ----------------------------------------------------------------------------------------------------------------------
def close(a, b):
    """
    Checks whether two values agree within TOLERANCE, whatever sequence or
    array types they are given as.

    Args:
        a: The first value.
        b: The second value.

    Returns:
        True if every element matches, False otherwise.

    """
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=TOLERANCE, rtol=0)


# ----------------------------------------------------------------------------------------------------------------------
# -- Tests
# ----------------------------------------------------------------------------------------------------------------------
def test_euler_to_rotation():
    """
    Checks that euler_to_rotation matches the reference for every euler.

    """
    for euler in EULERS:
        assert close(transformation.euler_to_rotation(euler), Reference.euler_to_rotation(euler))


# ----------------------------------------------------------------------------------------------------------------------
def test_rotation_to_euler():
    """
    Checks that rotation_to_euler matches the reference for every euler's
    rotation, including those at gimbal lock.

    """
    for euler in EULERS:
        rotation = Reference.euler_to_rotation(euler)
        assert close(transformation.rotation_to_euler(rotation), Reference.rotation_to_euler(rotation))


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("euler", [[0, 0, 0], [170, 5, 5], [5, 170, 5], [5, 5, 170], [100, 20, -170]] + EULERS)
def test_quaternion_round_trip(euler):
    """
    Checks that converting a rotation to a quaternion and back matches the
    reference in both directions.

    Args:
        euler: The euler angles the rotation is built from.

    """
    # -- The fixed eulers reach every branch of rotation_to_quaternion
    rotation = Reference.euler_to_rotation(euler)
    quaternion = Reference.rotation_to_quaternion(rotation)
    assert close(transformation.rotation_to_quaternion(rotation), quaternion)
    assert close(transformation.quaternion_to_rotation(quaternion), Reference.quaternion_to_rotation(quaternion))


# ----------------------------------------------------------------------------------------------------------------------
def test_quaternion_does_not_need_to_be_unit_length():
    """
    Checks that a quaternion which is not unit length is normalised before
    being turned into a rotation.

    """
    assert close(transformation.quaternion_to_rotation([0, 0, 2, 2]), Reference.quaternion_to_rotation([0, 0, 2, 2]))


# ----------------------------------------------------------------------------------------------------------------------
def test_zero_quaternion_raises():
    """
    Checks that a zero length quaternion raises a ValueError.

    """
    with pytest.raises(ValueError):
        transformation.quaternion_to_rotation([0, 0, 0, 0])


# ----------------------------------------------------------------------------------------------------------------------
def test_multiply():
    """
    Checks that multiply matches the reference for each neighbouring pair of
    test matrices.

    """
    pairs = list(matrices())
    for a, b in zip(pairs, pairs[1:]):
        assert close(transformation.multiply(a, b), Reference.multiply(a, b))


# ----------------------------------------------------------------------------------------------------------------------
def test_inverse():
    """
    Checks that inverse matches the reference and that a matrix multiplied by
    its inverse gives the identity.

    """
    for matrix in matrices(include_zero_scale=False):
        assert close(transformation.inverse(matrix), Reference.inverse(matrix))
        assert close(transformation.multiply(matrix, transformation.inverse(matrix)), np.eye(4))


# ----------------------------------------------------------------------------------------------------------------------
def test_inverse_of_zero_scale_raises():
    """
    Checks that inverting a matrix with a zero scale raises a ValueError.

    """
    with pytest.raises(ValueError):
        transformation.inverse(Reference.compose([0, 0, 0], Reference.identity()[:3], [0, 1, 1]))


# ----------------------------------------------------------------------------------------------------------------------
def test_decompose():
    """
    Checks that the position, rotation and scale from decompose match the
    reference, including for mirrored and zero scaled matrices.

    """
    for matrix in matrices():
        for ours, theirs in zip(transformation.decompose(matrix), Reference.decompose(matrix)):
            assert close(ours, theirs)


# ----------------------------------------------------------------------------------------------------------------------
def test_compose():
    """
    Checks that compose matches the reference for each euler and scale.

    """
    for index, euler in enumerate(EULERS):
        rotation = Reference.euler_to_rotation(euler)
        scale = SCALES[index % len(SCALES)]
        assert close(transformation.compose([1, 2, 3], rotation, scale), Reference.compose([1, 2, 3], rotation, scale))


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_faded(alpha):
    """
    Checks that faded matches the reference for every test matrix.

    Args:
        alpha: How much of each matrix to keep.

    """
    for matrix in matrices():
        assert close(transformation.faded(matrix, alpha), Reference.faded(matrix, alpha))


# ----------------------------------------------------------------------------------------------------------------------
def test_faded_quaternion_takes_the_short_way():
    """
    Checks that faded_quaternion matches the reference, including for
    quaternions with a negative w which must be flipped to take the short way.

    """
    for quaternion in ([0, 0, 0, 1], [0, 0, 0, -1], [0.3, -0.2, 0.1, -0.9], [0.5, 0.5, 0.5, 0.5]):
        for alpha in (0.0, 0.3, 1.0):
            assert close(
                transformation.faded_quaternion(quaternion, alpha),
                Reference.faded_quaternion(quaternion, alpha),
            )


# ----------------------------------------------------------------------------------------------------------------------
def test_translation_and_identity():
    """
    Checks that translation reads a matrix's position and that identity
    matches the reference identity.

    """
    matrix = Reference.compose([1, 2, 3], Reference.euler_to_rotation([10, 20, 30]), [1, 1, 1])
    assert close(transformation.translation(matrix), [1, 2, 3])
    assert close(transformation.identity(), Reference.identity())


# ----------------------------------------------------------------------------------------------------------------------
def test_results_are_numpy_float64_whatever_goes_in():
    """
    Checks that nested lists, float32 arrays and nested tuples all give a 4x4
    float64 numpy array back.

    """
    for value in (Reference.identity(), np.eye(4, dtype=np.float32), tuple(map(tuple, np.eye(4)))):
        result = transformation.multiply(value, value)
        assert isinstance(result, np.ndarray) and result.dtype == np.float64 and result.shape == (4, 4)


# ----------------------------------------------------------------------------------------------------------------------
def test_flat_matrices_are_accepted():
    """
    Checks that a flat list of 16 values is read as a row major 4x4 matrix.

    """
    assert close(transformation.multiply(list(range(16)), np.eye(4)), np.arange(16).reshape(4, 4))


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", [[1, 2, 3], np.zeros((3, 4)), list(range(15))])
def test_wrongly_shaped_matrices_raise(value):
    """
    Checks that values which cannot be read as a 4x4 matrix raise a
    ValueError.

    Args:
        value: The wrongly shaped value.

    """
    with pytest.raises(ValueError):
        transformation.inverse(value)


# ----------------------------------------------------------------------------------------------------------------------
def test_normalised():
    """
    Checks that vector.normalised makes each vector unit length and leaves a
    zero vector as zero.

    """
    result = vector.normalised([[3, 4, 0], [0, 0, 0], [0, 0, 5]])
    assert close(result, [[0.6, 0.8, 0], [0, 0, 0], [0, 0, 1]])
