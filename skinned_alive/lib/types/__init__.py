"""
The value types the rest of skinned_alive passes around, as Python passes ints
and strings around. Traits store them and drawables, deformers and translators
read them.

    transform.py    Vector3, Quaternion, Matrix3 and Matrix4
    mesh.py         MeshData, and the triangles, edges and normals worked out
                    from its faces

They are also available straight from skinned_alive.lib.
"""
from . import mesh
from . import transform
from .mesh import MeshData
from .transform import Matrix3, Matrix4, Quaternion, Vector3
