"""
Adding every bone in the scene to every skin in it.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.testing import add_to_stack

KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
def add_skin(scene, bones, weights):
    """
    Adds a triangle with a skin.

    Args:
        scene: The scene.
        bones: The bones the skin uses.
        weights: The weights of each vertex.

    Returns:
        The skin.

    """
    mesh = scene.add_item("mesh")
    mesh.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    skin = scene.add_item("skin")
    add_to_stack(mesh=mesh, deformer=skin)
    for bone in bones:
        skin.add_bone(bone)
    skin.set_weights(weights)
    return skin


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(app):
    """
    Gives the scene of the app, holding three bones of which the last is posed, a skin
    with two layers on the first two, and a skin on the last.

    Args:
        app: The app.

    """
    scene = app.scene()
    bones = [
        scene.add_item("bone")
        for _ in range(3)
    ]
    first = add_skin(scene=scene, bones=bones[:2], weights=[[1.0, 0.0], [0.5, 0.5], [0.2, 0.8]])
    first.add_layer("fix", "transparent")
    first.set_weights([[0.0, 0.3], [0.0, 0.0], [0.1, 0.0]], "fix")
    first.set_bone_locked(bones[0], True)
    add_skin(scene=scene, bones=bones[2:], weights=[[1.0]] * 3)

    bones[2].trait("transform").add_layer("pose")
    bones[2].set_position([0.0, 3.0, 0.0], "pose")
    skinned_alive.undo_stack().clear()
    app.messages = []
    app.message_sent.connect(app.messages.append)
    return scene


# ----------------------------------------------------------------------------------------------------------------------
def test_every_skin_has_every_bone_and_no_weight_changes(app, scene):
    """
    The weights of each layer, the locks and the shape of each mesh stay as they were,
    and it is one undo step.

    """
    skins = scene.all_with_trait("skin")
    bones = scene.all_with_trait("bone")
    had = [skin.bones() for skin in skins]
    binds = [skin.bind_matrices() for skin in skins]
    shapes = [np.array(skin.trait("deformer").mesh().get_deformed_positions()) for skin in skins]
    weights = [
        [skin.weights_array(layer).copy() for layer in skin.layers()]
        for skin in skins
    ]

    app.tool("add_all_bones_to_all_skins").add()
    assert app.messages[-1].kind is KINDS.SUCCESS
    assert app.messages[-1].text == "Added the missing bones to 2 skins"
    for index, skin in enumerate(skins):
        count = len(had[index])
        assert set(skin.bones()) == set(bones) and len(skin.bones()) == len(bones)
        assert skin.bones()[:count] == had[index]
        assert skin.bind_matrices()[:count] == binds[index]
        for layer, before in zip(skin.layers(), weights[index]):
            np.testing.assert_array_equal(skin.weights_array(layer)[:, :count], before)
            assert not skin.weights_array(layer)[:, count:].any()
        np.testing.assert_array_equal(skin.trait("deformer").mesh().get_deformed_positions(), shapes[index])
    assert skins[0].locked_bones() == [bones[0]]

    skinned_alive.undo()
    assert [skin.bones() for skin in skins] == had
    np.testing.assert_array_equal(skins[0].weights_array("fix"), weights[0][1])
    assert not skinned_alive.undo_stack().can_undo
    skinned_alive.redo()

    # -- Doing it again changes nothing
    steps = len(skinned_alive.undo_stack().undo_labels)
    app.tool("add_all_bones_to_all_skins").add()
    assert app.messages[-1].text == "Every skin already has every bone"
    assert len(skinned_alive.undo_stack().undo_labels) == steps


# ----------------------------------------------------------------------------------------------------------------------
def test_a_bone_which_was_added_is_bound_at_rest(app, scene):
    """
    Weight given to it afterwards moves the mesh by its pose, and by nothing else.

    """
    skin = scene.all_with_trait("skin")[0]
    bone = scene.all_with_trait("bone")[2]
    app.tool("add_all_bones_to_all_skins").add()
    skin.set_active_layer("base")
    skin.remove_layer("fix")
    skin.set_bone_locked(skin.bones()[0], False)
    skin.edit_weights([0], [bone], [[1.0]])
    np.testing.assert_allclose(
        np.asarray(skin.trait("deformer").mesh().get_deformed_positions())[0],
        [0.0, 3.0, 0.0],
        atol=1e-5,
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_left_out(app, scene):
    """
    A skin with no mesh is left out and counted. With nothing to work on it refuses.

    """
    loose = scene.add_item("skin")
    app.tool("add_all_bones_to_all_skins").add()
    assert loose.bones() == []
    assert app.messages[-1].kind is KINDS.PARTIAL
    assert "1 left out as it has no mesh" in app.messages[-1].text

    app.new()
    app.tool("add_all_bones_to_all_skins").add()
    assert app.messages[-1].kind is KINDS.REFUSAL
    app.scene().add_item("bone")
    app.tool("add_all_bones_to_all_skins").add()
    assert app.messages[-1].text == "There are no skins on a mesh"
