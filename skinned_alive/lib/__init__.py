"""
Maths and types shared by the model and the viewport.

    types/              the value types the rest of skinned_alive passes
                        around: Vector3, Quaternion, Matrix3, Matrix4 and
                        MeshData, with the functions which belong to them
    transformation.py   the numpy functions the transform types are built on,
                        which also work on plain arrays for batch work such as
                        skinning
    vector.py           general vector maths on numpy arrays

It imports nothing else from skinned_alive, so the model and the viewport can
both use it, and nothing from pygfx. Converting for pygfx belongs in
skinned_alive.viewport.
"""
from . import transformation
from . import vector
from . import types
from .types import Matrix3, Matrix4, MeshData, Quaternion, Vector3
