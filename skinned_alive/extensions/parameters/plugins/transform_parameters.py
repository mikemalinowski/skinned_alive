import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
class Matrix3Parameter(skinned_alive.Parameter):
    """
    Holds a 3x3 matrix.
    """
    identifier = "matrix3"
    of_type = skinned_alive.lib.types.Matrix3


# ----------------------------------------------------------------------------------------------------------------------
class Matrix4Parameter(skinned_alive.Parameter):
    """
    Holds a 4x4 matrix.
    """
    identifier = "matrix4"
    of_type = skinned_alive.lib.types.Matrix4


# ----------------------------------------------------------------------------------------------------------------------
class QuaternionParameter(skinned_alive.Parameter):
    """
    Holds a quaternion.
    """
    identifier = "quaternion"
    of_type = skinned_alive.lib.types.Quaternion


# ----------------------------------------------------------------------------------------------------------------------
class Vector3Parameter(skinned_alive.Parameter):
    """
    Holds a three component vector.
    """
    identifier = "vector3"
    of_type = skinned_alive.lib.types.Vector3
