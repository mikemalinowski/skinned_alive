"""
Setting a whole mesh at once from a MeshData, as an importer does.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.lib import MeshData


# ----------------------------------------------------------------------------------------------------------------------
def two_triangles():
    """
    Gives a square made of two triangles, with normals and uvs.

    """
    data = MeshData()
    data.positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    data.face_vertex_counts = np.array([3, 3])
    data.face_vertex_indices = np.array([0, 1, 2, 0, 2, 3])
    data.face_material_indices = np.array([0, 1])
    data.corner_normals = np.tile([0.0, 0.0, 1.0], (6, 1))
    data.uv_sets = {"map1": np.arange(12, dtype=np.float64).reshape(6, 2)}
    return data


# ----------------------------------------------------------------------------------------------------------------------
def test_a_mesh_is_set_in_one_undo_step(app):
    """
    Everything is there afterwards, one undo takes it away, and the arrays given
    can be changed without changing the mesh.

    """
    mesh = app.scene().add_item("mesh")
    skinned_alive.undo_stack().clear()
    data = two_triangles()
    mesh.set_mesh_data(data)
    data.positions[0] = 9
    data.uv_sets["map1"][0] = 9

    assert mesh.faces() == [[0, 1, 2], [0, 2, 3]]
    assert mesh.get_vertex_position(0) == [0, 0, 0]
    assert mesh.get_corner_uv(5) == [10, 11]
    assert mesh.get_corner_uv(0) == [0, 1]
    assert mesh.get_corner_normal(3) == [0, 0, 1]
    assert mesh.get_face_material(1) == 1

    skinned_alive.undo()
    assert mesh.vertex_count() == 0
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changes",
    [
        dict(face_vertex_indices=np.array([0, 1, 1, 0, 2, 3])),
        dict(face_vertex_indices=np.array([0, 1, 2, 0, 2, 4])),
        dict(face_vertex_indices=np.array([0, 1, 2])),
        dict(face_vertex_counts=np.array([2, 4])),
        dict(face_material_indices=np.array([0])),
        dict(face_material_indices=np.array([0, -1])),
        dict(corner_normals=np.zeros((5, 3))),
        dict(uv_sets={"map1": np.zeros((5, 2))}),
    ],
)
def test_a_mesh_which_is_not_right_is_refused(app, changes):
    """
    Nothing changes when the faces or the sizes of the arrays are wrong.

    """
    mesh = app.scene().add_item("mesh")
    data = two_triangles()
    data.__dict__.update(changes)
    with pytest.raises((ValueError, IndexError)):
        mesh.set_mesh_data(data)
    assert mesh.vertex_count() == 0
