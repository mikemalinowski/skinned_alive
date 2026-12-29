"""
Setting a whole mesh at once from a MeshData, as an importer does.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.lib import MeshData
from skinned_alive.lib.types.mesh import triangulate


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


# ----------------------------------------------------------------------------------------------------------------------
def one_face(points, first=0):
    """
    Gives a mesh of one face.

    Args:
        points: The positions round the face.
        first: Which of them the face starts from.

    """
    data = MeshData()
    data.positions = np.array(points, dtype=np.float64)
    data.face_vertex_counts = np.array([len(points)])
    data.face_offsets = np.array([0])
    data.face_material_indices = np.array([0])
    data.face_vertex_indices = np.roll(np.arange(len(points)), -first)
    data.corner_normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    return data


# ----------------------------------------------------------------------------------------------------------------------
def signed_areas(data):
    """
    Gives the area of each triangle of a mesh which is flat along some axis, all of
    one sign when none is folded over.

    """
    corners = data.positions[data.face_vertex_indices][triangulate(mesh_data=data)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return normals[:, np.argmax(np.abs(normals.sum(axis=0)))] / 2.0


# -- Faces with corners which point inwards, and the area of each
DART = [[0, 0, 0], [4, 0, 0], [1, 1, 0], [0, 4, 0]]
ARROW = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [2, 1, 0], [0, 4, 0]]
COMB = [[0, 0, 0], [6, 0, 0], [6, 4, 0], [5, 1, 0], [3, 4, 0], [2, 1, 0], [0, 4, 0]]
STEP = [[0, 0, 0], [2, 0, 0], [4, 0, 0], [4, 2, 0], [2, 2, 0], [2, 4, 0], [0, 4, 0]]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("axes", [(0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2)])
@pytest.mark.parametrize(
    ("points", "area"),
    [
        (DART, 4.0),
        (ARROW, 10.0),
        (COMB, 15.0),
        (STEP, 12.0),
    ],
)
def test_a_face_is_cut_within_its_outline(points, area, axes):
    """
    No triangle is folded over whichever corner the face starts from and whichever
    way it faces, so together they have the area of the face and no more.

    """
    turned = np.array(points)[:, axes]
    for first in range(len(points)):
        areas = signed_areas(one_face(points=turned, first=first))
        assert len(areas) == len(points) - 2
        assert (areas >= 0.0).all() or (areas <= 0.0).all()
        assert np.isclose(np.abs(areas).sum(), area)


# ----------------------------------------------------------------------------------------------------------------------
def test_other_faces_keep_their_fan():
    """
    A face which is not concave is still a fan from its first corner, and only the
    concave ones between them are cut another way. Their triangles stay in order.

    """
    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    data = MeshData()
    data.positions = np.array([*square, *DART, *ARROW, *square], dtype=np.float64)
    data.face_vertex_counts = np.array([4, 4, 5, 4])
    data.face_offsets = np.array([0, 4, 8, 13])

    # -- The dart and arrow start from a corner which a fan does not work from
    data.face_vertex_indices = np.array([0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    triangles = triangulate(mesh_data=data)

    assert triangles[:2].tolist() == [[0, 1, 2], [0, 2, 3]]
    assert triangles[-2:].tolist() == [[13, 14, 15], [13, 15, 16]]
    assert sorted(set(triangles[2:4].ravel())) == [4, 5, 6, 7]
    assert sorted(set(triangles[4:7].ravel())) == [8, 9, 10, 11, 12]
    assert (signed_areas(data) >= 0.0).all()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_face_without_a_good_cut_still_has_its_triangles():
    """
    A face which crosses itself, or has no area, gives as many triangles as any other.

    """
    crossed = [[0, 0, 0], [4, 4, 0], [4, 0, 0], [0, 3, 0], [2, 5, 0], [1, -2, 0]]
    for points in (crossed, crossed[:4], np.zeros((4, 3)), np.zeros((6, 3))):
        triangles = triangulate(mesh_data=one_face(points=points))
        assert triangles.shape == (len(points) - 2, 3)
        assert triangles.max() < len(points)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_drawn_face_is_cut_again_when_it_is_posed():
    """
    A square which only gets an inward corner once its points move is cut again,
    without the geometry being rebuilt, and a pick still gives the right vertex.

    """
    import pygfx as gfx
    from skinned_alive.viewport.objects import MeshObject

    data = one_face(points=[[4, 0, 0], [4, 4, 0], [0, 4, 0], [0, 0, 0]])
    posed = data.deformable_copy()
    posed.positions[1] = [1, 1, 0]

    drawn = MeshObject(material=gfx.MeshBasicMaterial())
    drawn.set_mesh_data(mesh_data=data.deformable_copy(), world_matrix=np.identity(4))
    geometry = drawn.world_object.geometry
    assert geometry.indices.data.tolist() == [[0, 1, 2], [0, 2, 3]]

    assert not drawn.set_mesh_data(mesh_data=posed, world_matrix=np.identity(4))
    assert drawn.world_object.geometry is geometry
    assert geometry.indices.data.tolist() == triangulate(mesh_data=posed).tolist() == [[1, 2, 3], [1, 3, 0]]
    assert drawn.vertex_from_pick({"face_index": 1, "face_coord": (0.1, 0.1, 0.8)}) == 0

    # -- And back again
    drawn.set_mesh_data(mesh_data=data.deformable_copy(), world_matrix=np.identity(4))
    assert geometry.indices.data.tolist() == [[0, 1, 2], [0, 2, 3]]
