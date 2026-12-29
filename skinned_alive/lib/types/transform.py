"""
Value types for transforms: Vector3, Quaternion, Matrix3 and Matrix4.

Each one holds a small numpy float64 array, but is not itself an array, so it
behaves like a value rather than like numpy:

    * It never changes once made. Methods return new values, so a value can be
      cached, handed out or kept for undo without copying.
    * == gives True or False, and also accepts a list or tuple of the right
      shape, so position == [0, 1, 0] works. Use is_close() after maths, where
      exact equality is rarely what you want.
    * It can be a dict key or in a set, with the same hash as the equivalent
      tuple.
    * Operators mean what they mean for that type: Quaternion * Quaternion
      combines rotations, Matrix4 @ Vector3 moves a point. Anything else raises
      a TypeError rather than doing something element by element.
    * raw() returns the numpy array, and numpy accepts these directly, so
      np.asarray(matrix) and any numpy function work on them.

Every constructor takes another value of the same type, a list or tuple, or a
numpy array. Vector3 and Quaternion also take their numbers directly:

    Vector3(1, 2, 3)            Vector3([1, 2, 3])          Vector3()
    Quaternion(0, 0, 0, 1)      Quaternion.from_euler([0, 90, 0])
    Matrix4()                   Matrix4.compose(position, rotation, scale)

These are for one value at a time. For many at once, such as every vertex of a
mesh, use numpy arrays with skinned_alive.lib.transformation, which these call.
See that module for the conventions: row-major, column vectors, XYZ euler
degrees and [x, y, z, w] quaternions.
"""
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from .. import transformation
from ..vector import normalised


# ----------------------------------------------------------------------------------------------------------------------
class _Value:
    """
    The shared behaviour of the value types. Subclasses give their shape.
    """
    __slots__ = ("_data",)

    shape: tuple[int, ...] = ()

    # ------------------------------------------------------------------------------------------------------------------
    def __new__(cls, *values: Any) -> "_Value":
        """
        Makes a value from another value of the same type, a sequence, a numpy
        array or the numbers themselves.

        Args:
            *values: Either a single value to read from, or the numbers.

        Returns:
            The new value, or the given one if it is already of this type.

        """
        # -- A value never changes, so one of the same type can be used as is
        if len(values) == 1 and type(values[0]) is cls:
            return values[0]

        return cls._from_array(array=cls._parse(values=values))

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _parse(cls, values: tuple) -> np.ndarray:
        """
        Turns the arguments given to the constructor into a float64 array.

        Args:
            values: The constructor arguments, either a single value to read
                from or the numbers themselves.

        Returns:
            The numbers as a float64 array, not yet checked for shape.

        """
        if len(values) == 1:
            return np.asarray(values[0], dtype=np.float64)
        return np.asarray(values, dtype=np.float64)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _from_array(cls, array: np.ndarray) -> Any:
        """
        Makes a value from an array, checking its shape. The array is copied,
        so nothing else can change it afterwards.

        Args:
            array: The numbers, which must have the shape of this type.

        Returns:
            The new value.

        """
        if array.shape != cls.shape:
            raise ValueError(f"A {cls.__name__} must have the shape {cls.shape}, got {array.shape}")

        # -- Keep a private, read-only copy so the value can never change
        data = np.array(array, dtype=np.float64, copy=True)
        data.flags.writeable = False

        # -- __setattr__ refuses all changes, so go around it to store the data
        value = object.__new__(cls)
        object.__setattr__(value, "_data", data)
        return value

    # -- Getting at the numbers
    # ------------------------------------------------------------------------------------------------------------------
    def raw(self) -> np.ndarray:
        """
        Returns the numpy array. It is read-only, use copy() on it to change it.

        Returns:
            The read-only float64 array holding the numbers.

        """
        return self._data

    # ------------------------------------------------------------------------------------------------------------------
    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        """
        Lets numpy use this value directly, such as with np.asarray.

        Args:
            dtype: The type numpy wants the numbers as, or None for float64.
            copy: True if numpy wants a copy rather than the array itself.

        Returns:
            The numbers as a numpy array.

        """
        if dtype is not None and np.dtype(dtype) != self._data.dtype:
            return self._data.astype(dtype)
        return self._data.copy() if copy else self._data

    # ------------------------------------------------------------------------------------------------------------------
    def tolist(self) -> list:
        """
        Returns the numbers as plain lists of floats, such as for saving to JSON.

        Returns:
            The numbers as a list, or a list of lists for a matrix.

        """
        return self._data.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    def __getitem__(self, key: Any) -> Any:
        """
        Gives the numbers at the given index or slice.

        Args:
            key: Anything a numpy array can be indexed with.

        Returns:
            A float for a single number, otherwise a read-only array.

        """
        # -- A single number is given as a plain float, anything bigger as a
        # -- read-only array
        result = self._data[key]
        return float(result) if result.ndim == 0 else result

    # ------------------------------------------------------------------------------------------------------------------
    def __iter__(self) -> Iterator:
        """
        Iterates over the first axis, giving numbers for a vector and rows for
        a matrix.

        Returns:
            An iterator over the first axis.

        """
        for index in range(len(self)):
            yield self[index]

    # ------------------------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        """
        Returns the size of the first axis.

        Returns:
            The number of values for a vector, or of rows for a matrix.

        """
        return self.shape[0]

    # -- Comparing
    # ------------------------------------------------------------------------------------------------------------------
    def __eq__(self, other: object) -> bool:
        """
        Compares exactly with another value of the same type, or with a list,
        tuple or array of the same shape.

        Args:
            other: The thing to compare with.

        Returns:
            True if every number is the same, False otherwise, or
            NotImplemented for anything which cannot be compared.

        """
        # -- Another value only matches if it is the same type
        if isinstance(other, _Value):
            return type(other) is type(self) and np.array_equal(self._data, other._data)

        # -- A sequence or array matches if it has the same shape and numbers
        if isinstance(other, (list, tuple, np.ndarray)):
            try:
                array = np.asarray(other, dtype=np.float64)
            except (TypeError, ValueError):
                return False
            return array.shape == self.shape and np.array_equal(self._data, array)

        return NotImplemented

    # ------------------------------------------------------------------------------------------------------------------
    def __hash__(self) -> int:
        """
        Hashes the value the same as the equivalent tuple.

        Returns:
            The hash.

        """
        # -- The same as the hash of the equivalent tuple, as they compare equal
        return hash(_to_tuple(array=self._data))

    # ------------------------------------------------------------------------------------------------------------------
    def is_close(self, other: Any, tolerance: float = 1e-9) -> bool:
        """
        Returns True if every number is within the tolerance of the other's.

        Args:
            other: A value, sequence or array of the same shape.
            tolerance: The largest difference allowed between two numbers.

        Returns:
            True if the shapes match and every number is close, False otherwise.

        """
        array = np.asarray(other, dtype=np.float64)
        return array.shape == self.shape and bool(np.allclose(self._data, array, rtol=0.0, atol=tolerance))

    # -- Copying and saving. A value never changes, so a copy is itself.
    # ------------------------------------------------------------------------------------------------------------------
    def __copy__(self) -> "_Value":
        """
        Returns this value, as it never changes.

        Returns:
            This value.

        """
        return self

    # ------------------------------------------------------------------------------------------------------------------
    def __deepcopy__(self, memo: dict) -> "_Value":
        """
        Returns this value, as it never changes.

        Args:
            memo: The deepcopy memo, which is not needed.

        Returns:
            This value.

        """
        return self

    # ------------------------------------------------------------------------------------------------------------------
    def __reduce__(self) -> tuple:
        """
        Lets the value be pickled, by remaking it from its numbers.

        Returns:
            The type and the arguments to make it again.

        """
        return type(self), (self.tolist(),)

    # ------------------------------------------------------------------------------------------------------------------
    def __setattr__(self, name: str, value: Any) -> None:
        """
        Refuses every change, as a value never changes.

        Args:
            name: The attribute being set.
            value: The value it was being set to.

        """
        raise AttributeError(f"A {type(self).__name__} cannot be changed, make a new one instead")

    # ------------------------------------------------------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Shows the type and its numbers.

        Returns:
            The representation, such as Matrix3([[1.0, 0.0, 0.0], ...]).

        """
        return f"{type(self).__name__}({_format(array=self._data)})"


# ----------------------------------------------------------------------------------------------------------------------
class Vector3(_Value):
    """
    A position, direction, scale or euler rotation: [x, y, z]
    """
    __slots__ = ()
    shape = (3,)

    # ------------------------------------------------------------------------------------------------------------------
    def __new__(cls, *values: Any) -> "Vector3":
        """
        Makes a vector, which is [0, 0, 0] when given nothing.

        Args:
            *values: A single vector, sequence or array, or the three numbers.

        Returns:
            The new vector.

        """
        if not values:
            values = (0.0, 0.0, 0.0)
        return super().__new__(cls, *values)

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def x(self) -> float:
        """
        The x value.

        Returns:
            The x value.

        """
        return float(self._data[0])

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def y(self) -> float:
        """
        The y value.

        Returns:
            The y value.

        """
        return float(self._data[1])

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def z(self) -> float:
        """
        The z value.

        Returns:
            The z value.

        """
        return float(self._data[2])

    # ------------------------------------------------------------------------------------------------------------------
    def length(self) -> float:
        """
        Returns the length of the vector.

        Returns:
            The length.

        """
        return float(np.linalg.norm(self._data))

    # ------------------------------------------------------------------------------------------------------------------
    def normalised(self) -> "Vector3":
        """
        Returns this with a length of one, or as it is if it has no length.

        Returns:
            The normalised vector.

        """
        return Vector3._from_array(array=normalised(vectors=self._data))

    # ------------------------------------------------------------------------------------------------------------------
    def dot(self, other: "Vector3 | Sequence[float]") -> float:
        """
        Returns the dot product with another vector.

        Args:
            other: The other vector.

        Returns:
            The dot product.

        """
        return float(np.dot(self._data, Vector3(other)._data))

    # ------------------------------------------------------------------------------------------------------------------
    def cross(self, other: "Vector3 | Sequence[float]") -> "Vector3":
        """
        Returns the cross product with another vector, this one on the left.

        Args:
            other: The other vector.

        Returns:
            The cross product.

        """
        return Vector3._from_array(array=np.cross(self._data, Vector3(other)._data))

    # ------------------------------------------------------------------------------------------------------------------
    def scaled(self, other: "Vector3 | Sequence[float]") -> "Vector3":
        """
        Returns each axis multiplied by the same axis of the other.

        Args:
            other: The vector to multiply by.

        Returns:
            The scaled vector.

        """
        return Vector3._from_array(array=self._data * Vector3(other)._data)

    # ------------------------------------------------------------------------------------------------------------------
    def __add__(self, other: "Vector3 | Sequence[float]") -> "Vector3":
        """
        Adds another vector.

        Args:
            other: The vector to add.

        Returns:
            The sum.

        """
        return Vector3._from_array(array=self._data + Vector3(other)._data)

    # ------------------------------------------------------------------------------------------------------------------
    def __radd__(self, other: "Vector3 | Sequence[float]") -> "Vector3":
        """
        Adds this to a sequence on the left, such as [1, 2, 3] + vector.

        Args:
            other: The vector or sequence on the left.

        Returns:
            The sum.

        """
        return self + other

    # ------------------------------------------------------------------------------------------------------------------
    def __sub__(self, other: "Vector3 | Sequence[float]") -> "Vector3":
        """
        Subtracts another vector.

        Args:
            other: The vector to subtract.

        Returns:
            The difference.

        """
        return Vector3._from_array(array=self._data - Vector3(other)._data)

    # ------------------------------------------------------------------------------------------------------------------
    def __rsub__(self, other: "Vector3 | Sequence[float]") -> "Vector3":
        """
        Subtracts this from a sequence on the left, such as [1, 2, 3] - vector.

        Args:
            other: The vector or sequence on the left.

        Returns:
            The difference.

        """
        return Vector3(other) - self

    # ------------------------------------------------------------------------------------------------------------------
    def __mul__(self, scalar: float) -> "Vector3":
        """
        Multiplies every axis by a number.

        Args:
            scalar: The number to multiply by.

        Returns:
            The scaled vector, or NotImplemented if not given a number.

        """
        if not isinstance(scalar, (int, float, np.number)):
            return NotImplemented
        return Vector3._from_array(array=self._data * float(scalar))

    # ------------------------------------------------------------------------------------------------------------------
    def __rmul__(self, scalar: float) -> "Vector3":
        """
        Multiplies every axis by a number on the left, such as 2 * vector.

        Args:
            scalar: The number to multiply by.

        Returns:
            The scaled vector, or NotImplemented if not given a number.

        """
        return self * scalar

    # ------------------------------------------------------------------------------------------------------------------
    def __truediv__(self, scalar: float) -> "Vector3":
        """
        Divides every axis by a number.

        Args:
            scalar: The number to divide by.

        Returns:
            The divided vector, or NotImplemented if not given a number.

        """
        if not isinstance(scalar, (int, float, np.number)):
            return NotImplemented
        return Vector3._from_array(array=self._data / float(scalar))

    # ------------------------------------------------------------------------------------------------------------------
    def __neg__(self) -> "Vector3":
        """
        Returns the vector pointing the opposite way.

        Returns:
            The negated vector.

        """
        return Vector3._from_array(array=-self._data)

    # ------------------------------------------------------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Shows the vector with its three numbers.

        Returns:
            The representation, such as Vector3(1.0, 2.0, 3.0).

        """
        numbers = ", ".join(
            repr(value)
            for value in self.tolist()
        )
        return f"Vector3({numbers})"


# ----------------------------------------------------------------------------------------------------------------------
class Quaternion(_Value):
    """
    A rotation as [x, y, z, w]. The default is no rotation.
    """
    __slots__ = ()
    shape = (4,)

    # ------------------------------------------------------------------------------------------------------------------
    def __new__(cls, *values: Any) -> "Quaternion":
        """
        Makes a quaternion, which is no rotation when given nothing.

        Args:
            *values: A single quaternion, sequence or array, or the four numbers.

        Returns:
            The new quaternion.

        """
        if not values:
            values = (0.0, 0.0, 0.0, 1.0)
        return super().__new__(cls, *values)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_euler(cls, euler: "Vector3 | Sequence[float]", order: str = "xyz") -> "Quaternion":
        """
        From [x, y, z] degrees, in the given rotation order.

        Args:
            euler: The rotation as [x, y, z] degrees.
            order: One of transformation.ROTATION_ORDERS.

        Returns:
            The quaternion.

        """
        return Matrix3.from_euler(euler=euler, order=order).to_quaternion()

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_matrix3(cls, rotation: "Matrix3 | Sequence[Sequence[float]]") -> "Quaternion":
        """
        From a 3x3 rotation.

        Args:
            rotation: The 3x3 rotation.

        Returns:
            The quaternion.

        """
        return Quaternion._from_array(
            array=transformation.rotation_to_quaternion(rotation=Matrix3(rotation)._data),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def x(self) -> float:
        """
        The x value.

        Returns:
            The x value.

        """
        return float(self._data[0])

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def y(self) -> float:
        """
        The y value.

        Returns:
            The y value.

        """
        return float(self._data[1])

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def z(self) -> float:
        """
        The z value.

        Returns:
            The z value.

        """
        return float(self._data[2])

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def w(self) -> float:
        """
        The w value.

        Returns:
            The w value.

        """
        return float(self._data[3])

    # ------------------------------------------------------------------------------------------------------------------
    def length(self) -> float:
        """
        Returns the length of the quaternion, which is one for a unit rotation.

        Returns:
            The length.

        """
        return float(np.linalg.norm(self._data))

    # ------------------------------------------------------------------------------------------------------------------
    def normalised(self) -> "Quaternion":
        """
        Returns this with a length of one, or as it is if it has no length.

        Returns:
            The normalised quaternion.

        """
        return Quaternion._from_array(array=normalised(vectors=self._data))

    # ------------------------------------------------------------------------------------------------------------------
    def conjugate(self) -> "Quaternion":
        """
        Returns the quaternion with x, y and z negated, which for a unit
        quaternion is the opposite rotation.

        Returns:
            The conjugate.

        """
        x, y, z, w = self._data
        return Quaternion(-x, -y, -z, w)

    # ------------------------------------------------------------------------------------------------------------------
    def inverse(self) -> "Quaternion":
        """
        Returns the opposite rotation.

        Returns:
            The inverse quaternion.

        """
        length_squared = float(np.dot(self._data, self._data))
        if length_squared < transformation.EPSILON:
            raise ValueError("Cannot invert a zero length quaternion")
        return Quaternion._from_array(array=self.conjugate()._data / length_squared)

    # ------------------------------------------------------------------------------------------------------------------
    def to_matrix3(self) -> "Matrix3":
        """
        Returns the rotation as a 3x3 matrix.

        Returns:
            The 3x3 rotation.

        """
        return Matrix3._from_array(array=transformation.quaternion_to_rotation(quaternion=self._data))

    # ------------------------------------------------------------------------------------------------------------------
    def to_euler(self, order: str = "xyz") -> Vector3:
        """
        Returns [x, y, z] degrees, in the given rotation order.

        Args:
            order: One of transformation.ROTATION_ORDERS.

        Returns:
            The rotation as euler degrees.

        """
        return self.to_matrix3().to_euler(order=order)

    # ------------------------------------------------------------------------------------------------------------------
    def rotate(self, vector: Vector3 | Sequence[float]) -> Vector3:
        """
        Returns the vector turned by this rotation.

        Args:
            vector: The vector to turn.

        Returns:
            The turned vector.

        """
        return self.to_matrix3() @ Vector3(vector)

    # ------------------------------------------------------------------------------------------------------------------
    def faded(self, alpha: float) -> "Quaternion":
        """
        Returns the rotation part of the way from none, where an alpha of 1.0
        is the whole rotation. It takes the shortest way round.

        Args:
            alpha: How much of the rotation to keep, from 0.0 to 1.0.

        Returns:
            The faded rotation.

        """
        return Quaternion._from_array(
            array=transformation.faded_quaternion(quaternion=self._data, alpha=alpha),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def __mul__(self, other: "Quaternion") -> "Quaternion":
        """
        Combines two rotations. Like matrices, a * b applies b first, then a.

        Args:
            other: The rotation on the right, which is applied first.

        Returns:
            The combined rotation, or NotImplemented if not given a Quaternion.

        """
        if not isinstance(other, Quaternion):
            return NotImplemented

        # -- The Hamilton product of the two quaternions
        x1, y1, z1, w1 = self._data
        x2, y2, z2, w2 = other._data
        return Quaternion(
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Shows the quaternion with its four numbers.

        Returns:
            The representation, such as Quaternion(0.0, 0.0, 0.0, 1.0).

        """
        numbers = ", ".join(
            repr(value)
            for value in self.tolist()
        )
        return f"Quaternion({numbers})"


# ----------------------------------------------------------------------------------------------------------------------
class Matrix3(_Value):
    """
    A 3x3 rotation, with the axes as its columns. The default is no rotation.
    """
    __slots__ = ()
    shape = (3, 3)

    # ------------------------------------------------------------------------------------------------------------------
    def __new__(cls, *values: Any) -> "Matrix3":
        """
        Makes a 3x3 matrix, which is no rotation when given nothing.

        Args:
            *values: A single matrix, nested sequence or array.

        Returns:
            The new matrix.

        """
        if not values:
            return cls._from_array(array=np.eye(3))
        return super().__new__(cls, *values)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_euler(cls, euler: Vector3 | Sequence[float], order: str = "xyz") -> "Matrix3":
        """
        From [x, y, z] degrees, in the given rotation order.

        Args:
            euler: The rotation as [x, y, z] degrees.
            order: One of transformation.ROTATION_ORDERS.

        Returns:
            The 3x3 rotation.

        """
        return Matrix3._from_array(
            array=transformation.euler_to_rotation(
                euler=Vector3(euler)._data,
                order=order,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_quaternion(cls, quaternion: Quaternion | Sequence[float]) -> "Matrix3":
        """
        From a quaternion [x, y, z, w].

        Args:
            quaternion: The rotation as a quaternion.

        Returns:
            The 3x3 rotation.

        """
        return Quaternion(quaternion).to_matrix3()

    # ------------------------------------------------------------------------------------------------------------------
    def to_euler(self, order: str = "xyz") -> Vector3:
        """
        Returns [x, y, z] degrees, in the given rotation order.

        Args:
            order: One of transformation.ROTATION_ORDERS.

        Returns:
            The rotation as euler degrees.

        """
        return Vector3._from_array(
            array=transformation.rotation_to_euler(
                rotation=self._data,
                order=order,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def to_quaternion(self) -> Quaternion:
        """
        Returns the rotation as a quaternion.

        Returns:
            The quaternion.

        """
        return Quaternion.from_matrix3(rotation=self)

    # ------------------------------------------------------------------------------------------------------------------
    def determinant(self) -> float:
        """
        Returns the determinant, which is negative when the matrix is mirrored.

        Returns:
            The determinant.

        """
        return transformation.determinant3(matrix=self._data)

    # ------------------------------------------------------------------------------------------------------------------
    def transposed(self) -> "Matrix3":
        """
        Returns the matrix flipped along its diagonal, which for a rotation is
        the opposite rotation.

        Returns:
            The transposed matrix.

        """
        return Matrix3._from_array(array=self._data.T)

    # ------------------------------------------------------------------------------------------------------------------
    def __matmul__(self, other: Any) -> Any:
        """
        Matrix3 @ Matrix3 combines rotations, applying the right one first.
        Matrix3 @ Vector3 turns the vector.

        Args:
            other: A Matrix3 or a Vector3.

        Returns:
            The combined Matrix3 or the turned Vector3, or NotImplemented for
            anything else.

        """
        if isinstance(other, Vector3):
            return Vector3._from_array(array=self._data @ other._data)
        if isinstance(other, Matrix3):
            return Matrix3._from_array(array=self._data @ other._data)
        return NotImplemented

    # ------------------------------------------------------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Shows the matrix with its rows.

        Returns:
            The representation, such as Matrix3([[1.0, 0.0, 0.0], ...]).

        """
        return f"Matrix3({_format(array=self._data)})"


# ----------------------------------------------------------------------------------------------------------------------
class Matrix4(_Value):
    """
    A 4x4 transform: row-major, column vectors, the translation in the last
    column. The default is identity. It can also be made from a flat sequence of
    16 values in row-major order.
    """
    __slots__ = ()
    shape = (4, 4)

    # ------------------------------------------------------------------------------------------------------------------
    def __new__(cls, *values: Any) -> "Matrix4":
        """
        Makes a 4x4 matrix, which is identity when given nothing.

        Args:
            *values: A single matrix, nested sequence, flat sequence of 16
                values or array.

        Returns:
            The new matrix.

        """
        if not values:
            return cls._from_array(array=np.eye(4))
        return super().__new__(cls, *values)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _parse(cls, values: tuple) -> np.ndarray:
        """
        Turns the constructor arguments into an array, also accepting a flat
        sequence of 16 values in row-major order.

        Args:
            values: The constructor arguments.

        Returns:
            The numbers as a float64 array, not yet checked for shape.

        """
        array = super()._parse(values=values)
        return array.reshape(4, 4) if array.shape == (16,) else array

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def identity(cls) -> "Matrix4":
        """
        Returns the identity matrix.

        Returns:
            The identity matrix.

        """
        return cls()

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def compose(
        cls,
        position: Vector3 | Sequence[float] = (0.0, 0.0, 0.0),
        rotation: "Matrix3 | Quaternion | Sequence[Sequence[float]]" = None,
        scale: Vector3 | Sequence[float] = (1.0, 1.0, 1.0),
    ) -> "Matrix4":
        """
        Builds a matrix from a position, a rotation (a Matrix3 or a Quaternion)
        and a scale.

        Args:
            position: The translation as [x, y, z].
            rotation: The rotation as a Matrix3, a Quaternion or a nested
                sequence, or None for no rotation.
            scale: The scale of each axis as [x, y, z].

        Returns:
            The composed matrix.

        """
        # -- Bring the rotation to a Matrix3, whatever form it was given in
        if rotation is None:
            rotation = Matrix3()
        elif isinstance(rotation, Quaternion):
            rotation = rotation.to_matrix3()

        return Matrix4._from_array(
            array=transformation.compose(
                position=Vector3(position)._data,
                rotation=Matrix3(rotation)._data,
                scale=Vector3(scale)._data,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def decompose(self) -> tuple[Vector3, Matrix3, Vector3]:
        """
        Splits the matrix into a position, a rotation and a scale. It must not
        have shear. A mirrored matrix gives a negative X scale.

        Returns:
            A tuple of the position, the rotation and the scale.

        """
        position, rotation, scale = transformation.decompose(matrix=self._data)
        return (
            Vector3._from_array(array=position),
            Matrix3._from_array(array=rotation),
            Vector3._from_array(array=scale),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def translation(self) -> Vector3:
        """
        The translation, from the last column.

        Returns:
            The translation as a Vector3.

        """
        return Vector3._from_array(array=self._data[:3, 3])

    # ------------------------------------------------------------------------------------------------------------------
    def with_translation(self, position: Vector3 | Sequence[float]) -> "Matrix4":
        """
        Returns this matrix moved to a different position.

        Args:
            position: The new translation as [x, y, z].

        Returns:
            The moved matrix.

        """
        data = self._data.copy()
        data[:3, 3] = Vector3(position)._data
        return Matrix4._from_array(array=data)

    # ------------------------------------------------------------------------------------------------------------------
    def inverse(self) -> "Matrix4":
        """
        Returns the inverse of the matrix. Shear is fine, a zero scale is not.

        Returns:
            The inverted matrix.

        """
        return Matrix4._from_array(array=transformation.inverse(matrix=self._data))

    # ------------------------------------------------------------------------------------------------------------------
    def determinant3(self) -> float:
        """
        The determinant of the upper 3x3, negative when the matrix is mirrored.

        Returns:
            The determinant of the upper 3x3.

        """
        return transformation.determinant3(matrix=self._data)

    # ------------------------------------------------------------------------------------------------------------------
    def faded(self, alpha: float) -> "Matrix4":
        """
        Returns the matrix part of the way from identity, where an alpha of 1.0
        is the whole matrix.

        Args:
            alpha: How much of the matrix to keep, from 0.0 to 1.0.

        Returns:
            The faded matrix.

        """
        if alpha == 1.0:
            return self
        return Matrix4._from_array(array=transformation.faded(matrix=self._data, alpha=alpha))

    # ------------------------------------------------------------------------------------------------------------------
    def transform_point(self, point: Vector3 | Sequence[float]) -> Vector3:
        """
        Returns the point moved by this matrix, translation included.

        Args:
            point: The point to move.

        Returns:
            The moved point.

        """
        point = Vector3(point)._data
        return Vector3._from_array(array=self._data[:3, :3] @ point + self._data[:3, 3])

    # ------------------------------------------------------------------------------------------------------------------
    def transform_direction(self, direction: Vector3 | Sequence[float]) -> Vector3:
        """
        Returns the direction turned and scaled by this matrix, without the
        translation.

        Args:
            direction: The direction to turn.

        Returns:
            The turned direction.

        """
        return Vector3._from_array(array=self._data[:3, :3] @ Vector3(direction)._data)

    # ------------------------------------------------------------------------------------------------------------------
    def __matmul__(self, other: Any) -> Any:
        """
        Matrix4 @ Matrix4 combines them, applying the right one first.
        Matrix4 @ Vector3 moves the point, the same as transform_point.

        Args:
            other: A Matrix4 or a Vector3.

        Returns:
            The combined Matrix4 or the moved Vector3, or NotImplemented for
            anything else.

        """
        if isinstance(other, Vector3):
            return self.transform_point(point=other)
        if isinstance(other, Matrix4):
            return Matrix4._from_array(array=self._data @ other._data)
        return NotImplemented

    # ------------------------------------------------------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Shows the matrix with its rows.

        Returns:
            The representation, such as Matrix4([[1.0, 0.0, 0.0, 0.0], ...]).

        """
        return f"Matrix4({_format(array=self._data)})"


# ----------------------------------------------------------------------------------------------------------------------
def _to_tuple(array: np.ndarray) -> Any:
    """
    Turns an array into plain nested tuples of floats.

    Args:
        array: A 1D or 2D array.

    Returns:
        A tuple of floats, or a tuple of tuples for a 2D array.

    """
    if array.ndim == 1:
        return tuple(
            float(value)
            for value in array
        )
    return tuple(
        _to_tuple(array=row)
        for row in array
    )


# ----------------------------------------------------------------------------------------------------------------------
def _format(array: np.ndarray) -> str:
    """
    Formats an array's numbers for a repr.

    Args:
        array: The array to format.

    Returns:
        The numbers as a nested list, as text.

    """
    return repr(array.tolist())
