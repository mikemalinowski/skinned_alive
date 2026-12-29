"""
The values traits expose as parameters: transform layers, layer alphas on the
transform stack and skin, and the mesh shapes.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.extensions.parameters.base import parameter_factory
from skinned_alive.lib import Matrix3, Matrix4, Quaternion
from skinned_alive.lib import transformation
from skinned_alive.testing import add_to_stack


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene():
    """
    Gives a test an empty scene and a clear history.

    """
    skinned_alive.undo_stack().clear()
    yield skinned_alive.Scene()
    skinned_alive.undo_stack().clear()


# ----------------------------------------------------------------------------------------------------------------------
def add(scene, trait):
    """
    Adds an item to the scene without recording it.

    Args:
        scene: The scene to add to.
        trait: The trait the item is made from, such as "bone".

    Returns:
        The new item.

    """
    with skinned_alive.undo_suspended():
        return scene.add_item(trait)


# ----------------------------------------------------------------------------------------------------------------------
def count_emits(signal, keep):
    """
    Connects a counter to a signal.

    Args:
        signal: The signal to count.
        keep: A list which holds the callback, so a weak signal keeps it.

    Returns:
        A list which gains an entry each time the signal is emitted.

    """
    calls = []

    def on_emit(*args):
        """
        Records the arguments of one emit.

        Args:
            *args: The arguments the signal emitted.

        """
        calls.append(args)

    keep.append(on_emit)
    signal.connect(on_emit)
    return calls


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", transformation.ROTATION_ORDERS)
def test_every_rotation_order_round_trips(order):
    """
    An euler rotation turned into a matrix and back gives the same rotation in
    every order, and orders other than xyz give a different rotation.

    """
    euler = [30.0, 40.0, 50.0]
    rotation = Matrix3.from_euler(euler, order=order)

    assert Matrix3.from_euler(rotation.to_euler(order=order), order=order).is_close(rotation)
    assert Quaternion.from_euler(euler, order=order).to_matrix3().is_close(rotation)

    if order != "xyz":
        assert not rotation.is_close(Matrix3.from_euler(euler))


# ----------------------------------------------------------------------------------------------------------------------
def test_an_unknown_rotation_order_is_refused():
    """
    A rotation order which is not one of ROTATION_ORDERS raises.

    """
    with pytest.raises(ValueError):
        Matrix3.from_euler([0, 0, 0], order="xxy")


# ----------------------------------------------------------------------------------------------------------------------
def test_transform_parameter_labels(scene):
    """
    The base layer's values are under plain labels with no alpha, and every
    other layer's are under layer.<name>.<value>.

    """
    bone = add(scene, "bone")
    with skinned_alive.undo_suspended():
        bone.add_layer("pose")

    labels = bone.trait("transform").parameter_labels()
    for label in ("position", "rotation", "scale", "rotation_order", "matrix", "rotation_quaternion"):
        assert label in labels
        assert f"layer.pose.{label}" in labels

    assert "layer.pose.alpha" in labels
    assert "alpha" not in labels
    assert "local_matrix" in labels
    assert "world_matrix" in labels


# ----------------------------------------------------------------------------------------------------------------------
def test_driving_a_position_moves_the_driven_item(scene):
    """
    A position driven by another item's position moves the driven item, and
    it can no longer be set directly.

    """
    driver, driven = add(scene, "bone"), add(scene, "bone")
    driven_transform = driven.trait("transform")

    driver.trait("transform").parameter("position").connect(
        connect_to=driven_transform.parameter("position"),
    )

    # -- The world matrix is only worked out when asked for, and only tells
    # -- its readers it has changed once it has been, so read it first
    keep = []
    world_changes = count_emits(signal=driven_transform.parameter("world_matrix").changed, keep=keep)
    driven.world_matrix()

    driver.set_position([1, 2, 3])

    assert list(driven.world_matrix().translation) == [1, 2, 3]
    assert list(driven_transform.parameter("world_matrix").get().translation) == [1, 2, 3]
    assert len(world_changes) >= 1

    with pytest.raises(RuntimeError):
        driven.set_position([0, 0, 0])


# ----------------------------------------------------------------------------------------------------------------------
def test_read_only_transform_parameters_refuse_to_be_set(scene):
    """
    The matrices and the quaternion are made from the other values, so they
    cannot be set or driven.

    """
    bone = add(scene, "bone")
    transform = bone.trait("transform")

    for label in ("matrix", "rotation_quaternion", "local_matrix", "world_matrix"):
        assert transform.parameter(label).readonly

    with pytest.raises(RuntimeError):
        transform.parameter("world_matrix").set(Matrix4())


# ----------------------------------------------------------------------------------------------------------------------
def test_euler_rotation_keeps_turns_past_180(scene):
    """
    The rotation is stored as it was set, so a turn past 180 degrees is kept
    while the matrix is the same as the shorter turn.

    """
    bone = add(scene, "bone")
    bone.set_euler_rotation([0, 0, 370])

    assert list(bone.get_euler_rotation()) == [0, 0, 370]
    assert bone.matrix().is_close(Matrix4.compose(rotation=Matrix3.from_euler([0, 0, 10])))


# ----------------------------------------------------------------------------------------------------------------------
def test_rotation_order_changes_the_matrix(scene):
    """
    Changing the rotation order keeps the euler values and turns the layer to
    match, and the quaternion follows.

    """
    bone = add(scene, "bone")
    bone.set_euler_rotation([30, 40, 50])
    bone.set_rotation_order("zyx")

    expected = Matrix3.from_euler([30, 40, 50], order="zyx")
    assert list(bone.get_euler_rotation()) == [30, 40, 50]
    assert bone.matrix().decompose()[1].is_close(expected)
    assert bone.get_quaternion_rotation().to_matrix3().is_close(expected)

    with pytest.raises(ValueError):
        bone.set_rotation_order("abc")


# ----------------------------------------------------------------------------------------------------------------------
def test_set_matrix_uses_the_rotation_order(scene):
    """
    A matrix is split into euler values in the layer's rotation order.

    """
    bone = add(scene, "bone")
    bone.set_rotation_order("yzx")

    bone.set_matrix(Matrix4.compose(rotation=Matrix3.from_euler([10, 20, 30], order="yzx")))

    assert np.allclose(list(bone.get_euler_rotation()), [10, 20, 30])


# ----------------------------------------------------------------------------------------------------------------------
def test_setting_values_is_undoable(scene):
    """
    Setting a value through the transform, or straight on its parameter, is
    one undo step.

    """
    bone = add(scene, "bone")

    bone.set_position([1, 2, 3])
    bone.trait("transform").parameter("scale").set(bone.get_scale() * 2)

    skinned_alive.undo()
    assert list(bone.get_scale()) == [1, 1, 1]
    assert list(bone.get_position()) == [1, 2, 3]

    skinned_alive.undo()
    assert list(bone.get_position()) == [0, 0, 0]


# ----------------------------------------------------------------------------------------------------------------------
def test_layer_parameters_keep_their_connections_through_undo(scene):
    """
    Removing a layer takes its parameters away, and undoing brings back the
    same parameters, still driven.

    """
    bone = add(scene, "bone")
    transform = bone.trait("transform")
    with skinned_alive.undo_suspended():
        bone.add_layer("pose")

    driver = parameter_factory().request("float")(value=0.5)
    alpha = transform.parameter("layer.pose.alpha")
    driver.connect(connect_to=alpha)

    bone.remove_layer("pose")
    assert not transform.has_parameter("layer.pose.alpha")

    skinned_alive.undo()
    assert transform.parameter("layer.pose.alpha") is alpha
    assert alpha.driving_parameter() is driver
    assert bone.get_layer_alpha("pose") == 0.5


# ----------------------------------------------------------------------------------------------------------------------
def test_transform_values_save_and_load(scene):
    """
    Every value of every layer, the rotation order included, survives saving
    and loading.

    """
    bone = add(scene, "bone")
    with skinned_alive.undo_suspended():
        bone.add_layer("pose")
        bone.set_position([1, 2, 3])
        bone.set_euler_rotation([0, 0, 370])
        bone.set_rotation_order("zxy")
        bone.set_scale([2, 2, 2], "pose")
        bone.set_layer_alpha("pose", 0.5)

    data = bone.trait("transform").serialise()

    loaded = add(scene, "bone")
    with skinned_alive.undo_suspended():
        loaded.trait("transform").deserialise(data)

    assert list(loaded.get_position()) == [1, 2, 3]
    assert list(loaded.get_euler_rotation()) == [0, 0, 370]
    assert loaded.get_rotation_order() == "zxy"
    assert list(loaded.get_scale("pose")) == [2, 2, 2]
    assert loaded.get_layer_alpha("pose") == 0.5


# ----------------------------------------------------------------------------------------------------------------------
def test_skin_layer_alpha_can_be_driven(scene):
    """
    A skin layer's alpha is a parameter which can be driven, and the skin
    hears when its driver changes.

    """
    mesh = add(scene, "mesh")
    bone = add(scene, "bone")
    skin = add(scene, "skin")
    with skinned_alive.undo_suspended():
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
        add_to_stack(mesh=mesh, deformer=skin)
        skin.add_bone(bone)
        skin.add_layer("fix", "override")

    skin_trait = skin.trait("skin")
    assert skin_trait.has_parameter("layer.fix.alpha")
    assert not skin_trait.has_parameter("layer.base.alpha")

    driver = parameter_factory().request("float")(value=1.0)
    driver.connect(connect_to=skin_trait.parameter("layer.fix.alpha"))

    keep = []
    skin_changes = count_emits(signal=skin_trait.changed, keep=keep)
    driver.set(0.25)

    assert skin.get_layer_alpha("fix") == 0.25
    assert len(skin_changes) >= 1


# ----------------------------------------------------------------------------------------------------------------------
def test_mesh_parameters_follow_edits(scene):
    """
    The rest and deformed shapes are read-only parameters which tell their
    readers when the mesh is edited.

    """
    mesh = add(scene, "mesh")
    with skinned_alive.undo_suspended():
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])

    mesh_trait = mesh.trait("mesh")
    rest, deformed = mesh_trait.parameter("mesh"), mesh_trait.parameter("deformed_mesh")
    assert rest.readonly and deformed.readonly

    keep = []
    rest_changes = count_emits(signal=rest.changed, keep=keep)
    deformed_changes = count_emits(signal=deformed.changed, keep=keep)

    mesh.set_vertex_position(0, [0, 0, 5])

    assert rest.get().positions[0].tolist() == [0, 0, 5]
    assert deformed.get().positions[0].tolist() == [0, 0, 5]
    assert len(rest_changes) >= 1
    assert len(deformed_changes) >= 1
