"""
Giving the weights of some bones to another.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.testing import add_to_stack

KINDS = skinned_alive.MessageKind
WEIGHTS = [
    [0.1, 0.3, 0.2, 0.4],
    [0.0, 0.5, 0.5, 0.0],
    [0.6, 0.0, 0.0, 0.4],
]
MOVED = [
    [0.6, 0.0, 0.0, 0.4],
    [1.0, 0.0, 0.0, 0.0],
    [0.6, 0.0, 0.0, 0.4],
]


# ----------------------------------------------------------------------------------------------------------------------
def add_skin(app, bones, weights):
    """
    Adds a skinned triangle.

    Args:
        app: The app.
        bones: The bones the skin uses.
        weights: Their weights on each vertex.

    Returns:
        The skin.

    """
    scene = app.scene()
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
def bones(app):
    """
    Gives four bones, and keeps what is said in messages.

    Args:
        app: The app.

    """
    app.messages = []
    app.message_sent.connect(app.messages.append)
    return [app.scene().add_item("bone") for _ in range(4)]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def skin(app, bones):
    """
    Gives a skin, with the first bone as the destination and the next two selected.

    Args:
        app: The app.
        bones: The bones.

    """
    skin = add_skin(app=app, bones=bones, weights=WEIGHTS)
    app.selection().select_items(items=[bones[0]])
    app.tool("move_weights_to_bone").set_destination()
    app.selection().select_items(items=bones[1:3])
    skinned_alive.undo_stack().clear()
    return skin


# ----------------------------------------------------------------------------------------------------------------------
def test_the_destination_gains_what_the_sources_had(app, skin):
    """
    The other bones keep their weights, and it is one undo step.

    """
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(skin.weights_array(), MOVED, atol=1e-6)
    assert app.messages[-1].kind is KINDS.SUCCESS
    assert "on 2 vertices" in app.messages[-1].text

    skinned_alive.undo()
    np.testing.assert_allclose(skin.weights_array(), WEIGHTS, atol=1e-6)
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_only_the_selected_vertices(app, bones, skin):
    """
    With vertices selected the others are left alone.

    """
    app.selection().select("vertices", {skin.trait("deformer").mesh(): [1]})
    app.selection().select("bones", bones[1:3])
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(skin.weights_array(), [WEIGHTS[0], MOVED[1], WEIGHTS[2]], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_hidden_skins_are_left_alone(app, bones, skin):
    """
    With no vertices selected, only the skins which can be seen change.

    """
    other = add_skin(app=app, bones=bones, weights=WEIGHTS)
    skin.trait("deformer").mesh().set_visibility(False)
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(skin.weights_array(), WEIGHTS, atol=1e-6)
    np.testing.assert_allclose(other.weights_array(), MOVED, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_every_layer(app, skin):
    """
    A transparent layer keeps what each of its vertices adds up to.

    """
    skin.add_layer(layer_name="fix", layer_type="transparent")
    skin.set_active_layer("fix")
    skin.set_weights([[0.1, 0.2, 0.1, 0.0], [0.0] * 4, [0.0, 0.0, 0.3, 0.2]])
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(skin.weights_array(layer_name=skin.base_layer), MOVED, atol=1e-6)
    np.testing.assert_allclose(
        skin.weights_array(layer_name="fix"),
        [[0.4, 0.0, 0.0, 0.0], [0.0] * 4, [0.3, 0.0, 0.0, 0.2]],
        atol=1e-6,
    )
    assert "on 3 vertices" in app.messages[-1].text


# ----------------------------------------------------------------------------------------------------------------------
def test_a_destination_the_skin_does_not_use(app, bones):
    """
    It is added to the skins it gains weight on, and to no others.

    """
    skin = add_skin(app=app, bones=bones[1:], weights=[[0.5, 0.5, 0.0]] * 3)
    other = add_skin(app=app, bones=bones[3:], weights=[[1.0]] * 3)
    app.selection().select_items(items=[bones[0]])
    app.tool("move_weights_to_bone").set_destination()
    app.selection().select_items(items=bones[1:3])
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(
        skin.weights_for(vertices=[0, 1, 2], bones=bones),
        [[1.0, 0.0, 0.0, 0.0]] * 3,
        atol=1e-6,
    )
    assert bones[0] not in other.bones()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_destination_can_be_selected_too(app, bones, skin):
    """
    It is not a source, and by itself it is nothing to move.

    """
    app.selection().select_items(items=bones[:3])
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(skin.weights_array(), MOVED, atol=1e-6)

    app.selection().select_items(items=bones[:1])
    app.tool("move_weights_to_bone").move()
    assert app.messages[-1].kind is KINDS.REFUSAL


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("locked", ["source", "destination", "vertex"])
def test_a_lock_moves_nothing(app, bones, skin, locked):
    """
    Moving only some of the weights would be hard to notice, so none are.

    """
    if locked == "vertex":
        skin.set_vertices_locked([0], True)
    else:
        skin.set_bone_locked(bones[1 if locked == "source" else 0], True)
    skinned_alive.undo_stack().clear()
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(skin.weights_array(), WEIGHTS, atol=1e-6)
    assert app.messages[-1].kind is KINDS.REFUSAL and "locked" in app.messages[-1].text
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_on_other_weights_do_not_matter(app, bones, skin):
    """
    A lock on a bone or vertex with nothing to move, or on a bone which is not chosen,
    stops nothing.

    """
    skin.set_bone_locked(bones[3], True)
    skin.set_vertices_locked([2], True)
    app.tool("move_weights_to_bone").move()
    np.testing.assert_allclose(skin.weights_array(), MOVED, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_missing_is_said(app, bones):
    """
    Without a destination, sources, a skin or any weight, nothing is left to undo.

    """
    tool = app.tool("move_weights_to_bone")

    def refusal():
        """
        Presses the button.

        Returns:
            Why nothing was done.

        """
        skinned_alive.undo_stack().clear()
        tool.move()
        assert app.messages[-1].kind is KINDS.REFUSAL
        assert not skinned_alive.undo_stack().can_undo
        return app.messages[-1].text

    app.selection().clear()
    tool.set_destination()
    assert app.messages[-1].kind is KINDS.REFUSAL
    assert "set a destination" in refusal()

    app.selection().select_items(items=[bones[0]])
    tool.set_destination()
    app.selection().clear()
    assert "Select the bones" in refusal()

    app.selection().select_items(items=[bones[1]])
    assert "no skinned vertices" in refusal()

    add_skin(app=app, bones=bones, weights=[[0.0, 0.0, 0.0, 1.0]] * 3)
    assert "no weight to move" in refusal()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_deleted_destination(app, bones, skin):
    """
    It is refused while the bone is gone, and is the destination again after an undo.

    """
    tool = app.tool("move_weights_to_bone")
    app.scene().remove_item(bones[0])
    assert tool.destination() is None
    app.selection().select_items(items=bones[1:3])
    tool.move()
    assert "has been deleted" in app.messages[-1].text
    while tool.destination() is None:
        skinned_alive.undo()
    assert tool.destination() is bones[0]

    app.new()
    assert tool.destination() is None
