"""
The value types in skinned_alive.lib.types.transform: that they never change,
compare as values, and that their maths agrees with the numpy engine.
"""
import copy
import pickle

import numpy as np
import pytest

from skinned_alive.lib import Matrix3, Matrix4, Quaternion, Vector3, transformation

EULERS = [[0, 0, 0], [30, 45, 60], [90, 0, 0], [0, 90, 0], [-120, 10, 170], [10, -90, 70]]


# ----------------------------------------------------------------------------------------------------------------------
# -- Making them
# ----------------------------------------------------------------------------------------------------------------------
def test_ways_of_making_a_vector():
    """
    Checks that a Vector3 can be made from three numbers, a list, a tuple or
    a numpy array, and that it defaults to zero.

    """
    expected = Vector3(1, 2, 3)
    assert Vector3([1, 2, 3]) == expected
    assert Vector3((1, 2, 3)) == expected
    assert Vector3(np.array([1, 2, 3])) == expected
    assert Vector3() == Vector3(0, 0, 0)


# ----------------------------------------------------------------------------------------------------------------------
def test_defaults():
    """
    Checks that a Quaternion defaults to no rotation and the matrices default
    to the identity.

    """
    assert Quaternion() == [0, 0, 0, 1]
    assert Matrix3() == np.eye(3)
    assert Matrix4() == np.eye(4)
    assert Matrix4.identity() == Matrix4()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_value_of_the_same_type_is_used_as_is():
    """
    Checks that making a Vector3 from a Vector3 gives back the same object.

    """
    vector = Vector3(1, 2, 3)
    assert Vector3(vector) is vector


# ----------------------------------------------------------------------------------------------------------------------
def test_flat_matrix():
    """
    Checks that a flat list of 16 values makes a row major Matrix4.

    """
    assert Matrix4(list(range(16))) == np.arange(16).reshape(4, 4)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("make, value", [
    (Vector3, [1, 2]),
    (Quaternion, [1, 2, 3]),
    (Matrix3, np.eye(4)),
    (Matrix4, np.eye(3)),
    (Matrix4, list(range(15))),
])
def test_wrong_shapes_raise(make, value):
    """
    Checks that making a type from a value of the wrong shape raises a
    ValueError.

    Args:
        make: The type to make.
        value: The wrongly shaped value to make it from.

    """
    with pytest.raises(ValueError):
        make(value)


# ----------------------------------------------------------------------------------------------------------------------
def test_numbers_are_float64():
    """
    Checks that the values are stored as float64 whatever type the input had.

    """
    assert Vector3(1, 2, 3).raw().dtype == np.float64
    assert Matrix4(np.eye(4, dtype=np.float32)).raw().dtype == np.float64


# ----------------------------------------------------------------------------------------------------------------------
# -- Never changing
# ----------------------------------------------------------------------------------------------------------------------
def test_values_cannot_be_changed():
    """
    Checks that neither the raw array, the stored data nor a matrix row can
    be changed once made.

    """
    vector = Vector3(1, 2, 3)
    with pytest.raises(ValueError):
        vector.raw()[0] = 5.0
    with pytest.raises(AttributeError):
        vector._data = np.zeros(3)
    with pytest.raises(ValueError):
        Matrix4()[0][3] = 5.0


# ----------------------------------------------------------------------------------------------------------------------
def test_the_source_array_is_copied():
    """
    Checks that changing the array a Vector3 was made from does not change
    the Vector3.

    """
    source = np.array([1.0, 2.0, 3.0])
    vector = Vector3(source)
    source[0] = 99.0
    assert vector.x == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_copies_are_the_value_itself():
    """
    Checks that copying or deep copying a value gives back the same object,
    as it can never change.

    """
    matrix = Matrix4.compose([1, 2, 3])
    assert copy.copy(matrix) is matrix
    assert copy.deepcopy(matrix) is matrix


# ----------------------------------------------------------------------------------------------------------------------
def test_pickling():
    """
    Checks that every type survives being pickled and unpickled.

    """
    values = (
        Vector3(1, 2, 3),
        Quaternion.from_euler([10, 20, 30]),
        Matrix3.from_euler([5, 6, 7]),
        Matrix4.compose([1, 2, 3]),
    )
    for value in values:
        assert pickle.loads(pickle.dumps(value)) == value


# ----------------------------------------------------------------------------------------------------------------------
# -- Comparing
# ----------------------------------------------------------------------------------------------------------------------
def test_equality_is_a_bool():
    """
    Checks that == and != give a plain bool rather than an array.

    """
    assert (Vector3(1, 2, 3) == Vector3(1, 2, 3)) is True
    assert (Vector3(1, 2, 3) == Vector3(1, 2, 4)) is False
    assert (Vector3(1, 2, 3) != Vector3(1, 2, 4)) is True


# ----------------------------------------------------------------------------------------------------------------------
def test_equality_with_lists_and_tuples():
    """
    Checks that values compare equal to lists and tuples of the same numbers,
    and unequal to ones of another length.

    """
    assert Vector3(1, 2, 3) == [1, 2, 3]
    assert Vector3(1, 2, 3) == (1.0, 2.0, 3.0)
    assert Vector3(1, 2, 3) != [1, 2]
    assert Matrix4() == np.eye(4).tolist()


# ----------------------------------------------------------------------------------------------------------------------
def test_different_types_are_not_equal():
    """
    Checks that values of different types never compare equal.

    """
    assert Vector3(0, 0, 0) != Quaternion(0, 0, 0, 1)
    assert Matrix3() != Matrix4()
    assert Vector3(1, 2, 3) != "Vector3(1, 2, 3)"


# ----------------------------------------------------------------------------------------------------------------------
def test_hash_matches_tuple():
    """
    Checks that a value hashes like a tuple of its numbers, so equal values
    share set and dict entries.

    """
    assert hash(Vector3(1, 2, 3)) == hash((1, 2, 3))
    assert len({Vector3(1, 2, 3), Vector3([1, 2, 3]), Vector3(3, 2, 1)}) == 2
    assert {Matrix4(): "identity"}[Matrix4.identity()] == "identity"


# ----------------------------------------------------------------------------------------------------------------------
def test_is_close():
    """
    Checks that is_close allows tiny differences and that the tolerance can
    be widened.

    """
    assert Vector3(1, 2, 3).is_close([1, 2, 3 + 1e-12])
    assert not Vector3(1, 2, 3).is_close([1, 2, 3.1])
    assert Vector3(1, 2, 3).is_close([1, 2, 3.1], tolerance=0.2)


# ----------------------------------------------------------------------------------------------------------------------
# -- Reading them
# ----------------------------------------------------------------------------------------------------------------------
def test_reading_numbers():
    """
    Checks that values can be unpacked, indexed, read by axis name, turned
    into lists and sliced, giving plain floats.

    """
    vector = Vector3(1, 2, 3)
    x, y, z = vector
    assert (x, y, z) == (1.0, 2.0, 3.0)
    assert isinstance(vector[0], float) and vector[-1] == 3.0
    assert (vector.x, vector.y, vector.z) == (1.0, 2.0, 3.0)
    assert vector.tolist() == [1.0, 2.0, 3.0]

    matrix = Matrix4.compose([4, 5, 6])
    assert matrix[0][3] == 4.0
    assert [
        row[3]
        for row in matrix[:3]
    ] == [4.0, 5.0, 6.0]


# ----------------------------------------------------------------------------------------------------------------------
def test_numpy_accepts_them():
    """
    Checks that numpy functions take the values directly as arrays.

    """
    matrix = Matrix4.compose([1, 2, 3])
    assert np.array_equal(np.asarray(matrix), matrix.raw())
    assert np.allclose(np.linalg.inv(matrix), matrix.inverse().raw())


# ----------------------------------------------------------------------------------------------------------------------
def test_repr():
    """
    Checks that repr shows the type name and its numbers.

    """
    assert repr(Vector3(1, 2, 3)) == "Vector3(1.0, 2.0, 3.0)"
    assert repr(Matrix3()) == "Matrix3([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])"


# ----------------------------------------------------------------------------------------------------------------------
# -- Vector3 maths
# ----------------------------------------------------------------------------------------------------------------------
def test_vector_maths():
    """
    Checks Vector3 arithmetic with vectors, lists and numbers, along with
    dot, cross, scaled, length and normalised.

    """
    a, b = Vector3(1, 2, 3), Vector3(4, 5, 6)
    assert a + b == [5, 7, 9]
    assert a + [1, 1, 1] == [2, 3, 4]
    assert [1, 1, 1] + a == [2, 3, 4]
    assert b - a == [3, 3, 3]
    assert a * 2 == [2, 4, 6] and 2 * a == [2, 4, 6]
    assert a / 2 == [0.5, 1, 1.5]
    assert -a == [-1, -2, -3]
    assert a.dot(b) == 32.0
    assert a.cross(b) == np.cross([1, 2, 3], [4, 5, 6])
    assert a.scaled(b) == [4, 10, 18]
    assert Vector3(3, 4, 0).length() == 5.0
    assert Vector3(3, 4, 0).normalised().is_close([0.6, 0.8, 0])
    assert Vector3().normalised() == [0, 0, 0]


# ----------------------------------------------------------------------------------------------------------------------
def test_vectors_do_not_multiply_element_by_element():
    """
    Checks that multiplying two vectors raises a TypeError rather than
    multiplying element by element.

    """
    with pytest.raises(TypeError):
        Vector3(1, 2, 3) * Vector3(1, 2, 3)


# ----------------------------------------------------------------------------------------------------------------------
# -- Rotations
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("euler", EULERS)
def test_euler_round_trips(euler):
    """
    Checks that Matrix3 and Quaternion made from eulers match the engine, and
    that turning them back into eulers gives the same rotation.

    Args:
        euler: The euler angles in degrees.

    """
    expected = transformation.euler_to_rotation(euler)
    assert Matrix3.from_euler(euler).is_close(expected)
    assert Quaternion.from_euler(euler).to_matrix3().is_close(expected)
    assert Matrix3.from_euler(Matrix3.from_euler(euler).to_euler()).is_close(expected)
    assert Matrix3.from_euler(Quaternion.from_euler(euler).to_euler()).is_close(expected)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("first", EULERS)
@pytest.mark.parametrize("second", EULERS)
def test_quaternion_product_matches_matrices(first, second):
    """
    Checks that the product of two quaternions is the same rotation as the
    product of their matrices.

    Args:
        first: The euler angles of the left hand rotation.
        second: The euler angles of the right hand rotation.

    """
    a, b = Quaternion.from_euler(first), Quaternion.from_euler(second)
    assert (a * b).to_matrix3().is_close(a.to_matrix3() @ b.to_matrix3())


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("euler", EULERS)
def test_quaternion_inverse_and_rotate(euler):
    """
    Checks that a quaternion times its inverse is no rotation, that rotate
    matches the matrix, and that the inverse rotates a point back.

    Args:
        euler: The euler angles in degrees.

    """
    rotation = Quaternion.from_euler(euler)
    assert (rotation * rotation.inverse()).is_close(Quaternion())
    assert rotation.rotate([1, 2, 3]).is_close(rotation.to_matrix3() @ Vector3(1, 2, 3))
    assert rotation.inverse().rotate(rotation.rotate([1, 2, 3])).is_close([1, 2, 3])


# ----------------------------------------------------------------------------------------------------------------------
def test_matrix3_transposed_is_the_opposite_rotation():
    """
    Checks that a rotation times its transpose is the identity, and that its
    determinant is one.

    """
    rotation = Matrix3.from_euler([10, 20, 30])
    assert (rotation @ rotation.transposed()).is_close(np.eye(3))
    assert rotation.determinant() == pytest.approx(1.0)


# ----------------------------------------------------------------------------------------------------------------------
def test_quaternion_faded():
    """
    Checks that fading a quaternion scales its angle, and that fading to zero
    gives no rotation.

    """
    rotation = Quaternion.from_euler([0, 90, 0])
    assert rotation.faded(0.5).to_euler().is_close([0, 45, 0])
    assert rotation.faded(0.0).is_close(Quaternion())


# ----------------------------------------------------------------------------------------------------------------------
# -- Matrix4
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("euler", EULERS)
def test_compose_and_decompose(euler):
    """
    Checks that decompose gives back what compose was given, and that compose
    takes a Quaternion as well as a Matrix3.

    Args:
        euler: The euler angles of the rotation.

    """
    matrix = Matrix4.compose([1, 2, 3], Matrix3.from_euler(euler), [2, 0.5, 3])
    position, rotation, scale = matrix.decompose()
    assert position == [1, 2, 3]
    assert rotation.is_close(Matrix3.from_euler(euler))
    assert scale.is_close([2, 0.5, 3])
    assert Matrix4.compose(position, rotation, scale).is_close(matrix)
    assert Matrix4.compose([1, 2, 3], Quaternion.from_euler(euler), [2, 0.5, 3]).is_close(matrix)


# ----------------------------------------------------------------------------------------------------------------------
def test_mirrored_matrix_gives_negative_x_scale():
    """
    Checks that a mirrored matrix has a negative determinant and decomposes
    with the mirroring on the x scale.

    """
    matrix = Matrix4.compose(scale=[1, -1, 1])
    assert matrix.determinant3() < 0
    assert matrix.decompose()[2].is_close([-1, 1, 1])


# ----------------------------------------------------------------------------------------------------------------------
def test_matrix_maths():
    """
    Checks Matrix4 products against the engine, along with translation,
    inverse and transforming points and directions.

    """
    parent = Matrix4.compose([0, 1, 0], Matrix3.from_euler([0, 0, 90]))
    child = Matrix4.compose([1, 0, 0])
    world = parent @ child
    assert world.is_close(transformation.multiply(parent.raw(), child.raw()))
    assert world.translation.is_close([0, 2, 0])
    assert (world @ world.inverse()).is_close(np.eye(4))
    assert (parent @ Vector3(1, 0, 0)).is_close([0, 2, 0])
    assert parent.transform_point([1, 0, 0]).is_close([0, 2, 0])
    assert parent.transform_direction([1, 0, 0]).is_close([0, 1, 0])


# ----------------------------------------------------------------------------------------------------------------------
def test_matrix_does_not_multiply_lists():
    """
    Checks that multiplying a Matrix4 by a nested list raises a TypeError.

    """
    with pytest.raises(TypeError):
        Matrix4() @ np.eye(4).tolist()


# ----------------------------------------------------------------------------------------------------------------------
def test_with_translation_and_faded():
    """
    Checks that with_translation gives a new matrix and leaves the original
    alone, and that faded matches the engine.

    """
    matrix = Matrix4.compose([1, 2, 3], Matrix3.from_euler([0, 90, 0]))
    moved = matrix.with_translation([4, 5, 6])
    assert moved.translation == [4, 5, 6]
    assert matrix.translation == [1, 2, 3]
    assert matrix.faded(1.0) is matrix
    assert matrix.faded(0.0).is_close(np.eye(4))
    assert matrix.faded(0.5).is_close(transformation.faded(matrix.raw(), 0.5))


# ----------------------------------------------------------------------------------------------------------------------
def test_inverse_of_zero_scale_raises():
    """
    Checks that inverting a matrix with a zero scale raises a ValueError.

    """
    with pytest.raises(ValueError):
        Matrix4.compose(scale=[0, 1, 1]).inverse()
