"""
The blendshape trait: what its targets do to a mesh, changing them, and saving.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.extensions.parameters.base import parameter_factory
from skinned_alive.testing import add_to_stack, check_undo

SQUARE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def mesh(app):
    """
    Gives a square mesh with normals along z.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_name("body")
    mesh.set_faces(vertex_positions=SQUARE, faces=[[0, 1, 2, 3]])
    mesh.compute_normals()
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def blendshape(app, mesh):
    """
    Gives a blendshape on the mesh, with no targets.

    """
    item = app.scene().add_item("blendshape")
    item.set_name("face")
    add_to_stack(mesh=mesh, deformer=item)
    skinned_alive.undo_stack().clear()
    return item.trait("blendshape")


# ----------------------------------------------------------------------------------------------------------------------
def deformed(mesh):
    """
    Gives the deformed positions of a mesh as an array.

    """
    return mesh.get_deformed_data().positions


# ----------------------------------------------------------------------------------------------------------------------
def lift(height):
    """
    Gives offsets which move only the last vertex, along z.

    """
    return [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, height]]


# ----------------------------------------------------------------------------------------------------------------------
def test_targets_add_up(mesh, blendshape):
    """
    Each moves the vertices by its amount, which is 0 to begin with. An amount can
    be outside 0 to 1.

    """
    blendshape.add_target("lift", lift(2.0))
    blendshape.add_target("slide", np.tile([1.0, 0.0, 0.0], (4, 1)))
    assert np.allclose(deformed(mesh), SQUARE)

    blendshape.set_target_amount("lift", 0.5)
    blendshape.set_target_amount("slide", 0.25)
    assert np.allclose(deformed(mesh), np.array(SQUARE) + lift(1.0) + np.array([0.25, 0, 0]))

    blendshape.set_target_amount("slide", 0.0)
    blendshape.set_target_amount("lift", -1.5)
    assert np.allclose(deformed(mesh), np.array(SQUARE) + lift(-3.0))
    assert np.allclose(mesh.get_mesh_data().positions, SQUARE)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "amount, height",
    [(-0.5, -1.0), (0.0, 0.0), (0.25, 0.5), (0.5, 1.0), (0.75, 3.0), (1.0, 5.0), (1.5, 9.0)],
)
def test_in_betweens(mesh, blendshape, amount, height):
    """
    The vertices go from shape to shape, and carry on past the ends. The shapes can
    be given in any order.

    """
    blendshape.add_target("lift", [lift(5.0), lift(1.0)], full_amounts=(1.0, 0.5), amount=amount)
    assert blendshape.get_target_full_amounts("lift") == [0.5, 1.0]
    assert np.allclose(deformed(mesh), np.array(SQUARE) + lift(height))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_shape_on_the_other_side_of_zero(mesh, blendshape):
    """
    A target can have one shape for each direction.

    """
    blendshape.add_target("lift", [lift(4.0), lift(1.0)], full_amounts=(-1.0, 1.0), amount=-0.5)
    assert np.allclose(deformed(mesh), np.array(SQUARE) + lift(2.0))
    blendshape.set_target_amount("lift", 0.5)
    assert np.allclose(deformed(mesh), np.array(SQUARE) + lift(0.5))


# ----------------------------------------------------------------------------------------------------------------------
def test_normals_turn_with_the_surface(mesh, blendshape):
    """
    Normals which were made by hand keep their angle to the surface, those which
    are not set stay so, and turning the surface right over turns them round.

    """
    # -- Setting the faces again takes away the normals
    mesh.set_faces(vertex_positions=SQUARE, faces=[[0, 1, 2, 3]])
    for corner, normal in ((0, [0.6, 0.0, 0.8]), (2, [0, 0, 1]), (3, [0, 0, 1])):
        mesh.set_corner_normal(corner, normal)

    # -- A quarter turn round x, which takes y to z and z to -y
    square = np.array(SQUARE, dtype=float)
    turned = np.stack([square[:, 0], -square[:, 2], square[:, 1]], axis=1)
    blendshape.add_target("turn", turned - square, amount=1.0)
    normals = mesh.get_deformed_data().corner_normals
    assert np.allclose(normals[0], [0.6, -0.8, 0.0])
    assert np.isnan(normals[1]).all()
    assert np.allclose(normals[2:], [0, -1, 0])

    blendshape.remove_target("turn")
    blendshape.add_target("over", square * [1, -1, 1] - square, amount=1.0)
    assert np.allclose(mesh.get_deformed_data().corner_normals[2:], [0, 0, -1])


# ----------------------------------------------------------------------------------------------------------------------
def test_only_moved_vertices_are_kept(mesh, blendshape):
    """
    A target can be given for some vertices, and gives its offsets for all of
    them. Vertices which the mesh does not have are left out.

    """
    blendshape.add_target("lift", lift(2.0), amount=1.0)
    assert blendshape._targets[0].vertices.tolist() == [3]
    assert np.allclose(blendshape.target_offsets_array("lift", vertex_count=4), [lift(2.0)])

    blendshape.add_target("some", [[0, 0, 1], [0, 0, 1]], vertices=[1, 9], amount=1.0)
    assert np.allclose(deformed(mesh)[:, 2], [0, 1, 0, 2])

    # -- One which moves nothing is still a target
    blendshape.add_target("still", lift(0.0), amount=1.0)
    assert np.allclose(deformed(mesh)[:, 2], [0, 1, 0, 2])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "arguments",
    [
        {"offsets": [[0, 0]]},
        {"offsets": lift(float("nan"))},
        {"offsets": lift(1.0), "full_amounts": (0.0,)},
        {"offsets": lift(1.0), "full_amounts": (0.5, 1.0)},
        {"offsets": [lift(1.0), lift(2.0)], "full_amounts": (1.0, 1.0)},
        {"offsets": lift(1.0), "vertices": [0, 1]},
        {"offsets": lift(1.0), "vertices": [0, 1, 2, 2]},
        {"offsets": lift(1.0), "vertices": [0, 1, 2, -1]},
    ],
)
def test_a_target_which_makes_no_sense(blendshape, arguments):
    """
    It is refused, and nothing is recorded.

    """
    with pytest.raises(ValueError):
        blendshape.add_target("bad", **arguments)
    assert blendshape.targets() == []
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_names(blendshape):
    """
    No two targets have the same one, and there must be one. An amount is found by
    the name its target has now.

    """
    blendshape.add_target("a", lift(1.0))
    blendshape.add_target("b", lift(1.0))
    parameter = blendshape.parameter("target.a.amount")
    for refused in ("b", ""):
        with pytest.raises(ValueError):
            blendshape.rename_target("a", refused)
    with pytest.raises(ValueError):
        blendshape.add_target("a", lift(1.0))
    with pytest.raises(KeyError):
        blendshape.set_target_amount("missing", 1.0)

    blendshape.rename_target("a", "c")
    assert blendshape.targets() == ["c", "b"]
    assert blendshape.parameter("target.c.amount") is parameter is blendshape.amount_parameter("c")
    assert not blendshape.has_parameter("target.a.amount")


# ----------------------------------------------------------------------------------------------------------------------
def test_undo(mesh, blendshape):
    """
    Every change is one step, and undo puts everything back.

    """
    item = blendshape.item()
    changes = [
        lambda: blendshape.add_target("a", lift(1.0)),
        lambda: blendshape.add_target("b", lift(2.0)),
        lambda: blendshape.set_target_amount("a", 0.5),
        lambda: blendshape.rename_target("a", "c"),
        lambda: blendshape.set_target_order(["b", "c"]),
        lambda: blendshape.remove_target("c"),
    ]
    for change in changes:
        assert check_undo(change, item) == 1

    # -- What changes nothing is not a step
    assert check_undo(lambda: blendshape.set_target_order(["b"]), item) == 0
    assert check_undo(lambda: blendshape.rename_target("b", "b"), item) == 0

    # -- The mesh follows undo as well
    blendshape.set_target_amount("b", 1.0)
    assert deformed(mesh)[3, 2] == 2.0
    skinned_alive.undo()
    assert deformed(mesh)[3, 2] == 0.0

    # -- An amount which is no number is refused, as is an order without them all
    with pytest.raises(ValueError):
        blendshape.set_target_amount("b", float("inf"))
    with pytest.raises(ValueError):
        blendshape.set_target_order([])


# ----------------------------------------------------------------------------------------------------------------------
def test_a_driven_amount(app, mesh, blendshape):
    """
    The mesh follows the driver, and an amount which is driven is saved as it is
    seen. Letting go goes back to its own value.

    """
    blendshape.add_target("lift", lift(1.0), amount=0.25)
    driver = parameter_factory().request("float")(value=0.75)
    driver.connect(blendshape.amount_parameter("lift"))
    assert deformed(mesh)[3, 2] == 0.75
    driver.set(0.5)
    assert deformed(mesh)[3, 2] == 0.5
    assert blendshape.serialise()["targets"][0]["amount"] == 0.5
    with pytest.raises(RuntimeError):
        blendshape.set_target_amount("lift", 1.0)

    driver.disconnect()
    assert deformed(mesh)[3, 2] == 0.25


# ----------------------------------------------------------------------------------------------------------------------
def test_a_target_from_another_mesh(app, mesh, blendshape):
    """
    It has the shape of the mesh wherever that is, and keeps it once the mesh is
    gone. A mesh with another number of vertices is refused.

    """
    smile = app.scene().add_item("mesh")
    smile.set_name("smile")
    smile.set_faces(vertex_positions=np.array(SQUARE) + lift(3.0), faces=[[0, 1, 2, 3]])
    smile.set_position([10, 0, 0])
    assert check_undo(lambda: blendshape.add_target_from_mesh(smile), blendshape.item()) == 1
    smile.delete()
    blendshape.set_target_amount("smile", 1.0)
    assert np.allclose(deformed(mesh), np.array(SQUARE) + lift(3.0))

    other = app.scene().add_item("mesh")
    other.set_faces(vertex_positions=SQUARE[:3], faces=[[0, 1, 2]])
    with pytest.raises(ValueError):
        blendshape.add_target_from_mesh(other)


# ----------------------------------------------------------------------------------------------------------------------
def test_before_a_skin(app, mesh, blendshape):
    """
    The shape is posed with the mesh when the blendshape comes first, and it knows
    when it does not.

    """
    scene = app.scene()
    bone, skin = scene.add_item("bone"), scene.add_item("skin")
    stack = add_to_stack(mesh=mesh, deformer=skin).trait("deformer_stack")
    skin.add_bone(bone)
    skin.set_weights([[1.0]] * 4)
    blendshape.add_target("lift", lift(1.0), amount=1.0)
    bone.set_euler_rotation([90, 0, 0])

    # -- The lift was along z, which the bone turns to -y
    assert blendshape.skins_evaluated_before() == []
    assert np.allclose(deformed(mesh)[3], [0, -1, 1], atol=1e-6)

    stack.set_deformer_index(skin, 0)
    assert blendshape.skins_evaluated_before() == [skin]
    assert np.allclose(deformed(mesh)[3], [0, 0, 2], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_saving_and_opening(app, mesh, blendshape, tmp_path):
    """
    The targets, their in-betweens and their amounts come back.

    """
    blendshape.add_target("lift", [lift(1.0), lift(5.0)], full_amounts=(0.5, 1.0), amount=0.75)
    blendshape.add_target("still", lift(0.0), amount=0.5)
    before, saved = deformed(mesh).copy(), blendshape.serialise()
    guid, mesh_guid = blendshape.item().guid(), mesh.guid()
    path = str(tmp_path / "scene.sa")
    assert app.save(path)
    assert app.open(path)

    opened = app.scene().find_item(guid).trait("blendshape")
    assert opened.serialise() == saved
    assert np.allclose(deformed(app.scene().find_item(mesh_guid)), before)

    # -- The amounts still tell the mesh when they change
    opened.set_target_amount("lift", 0.0)
    assert np.allclose(deformed(app.scene().find_item(mesh_guid)), SQUARE)
