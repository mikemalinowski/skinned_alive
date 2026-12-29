"""
Smoothing weights: the operation in the skinning library, and the tool which
smooths the selected vertices.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def app():
    """
    Gives an app with an empty undo stack, cleared again afterwards.

    """
    skinned_alive.undo_stack().clear()
    yield skinned_alive.App()
    skinned_alive.undo_stack().clear()


# ----------------------------------------------------------------------------------------------------------------------
def strip(app, weights=((1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 0))):
    """
    Adds a mesh which is a square, and a skin with three bones. The neighbours
    of each vertex are the one before and the one after it. Nothing is recorded.

    Args:
        app: The app.
        weights: The weights of each vertex, or None to give the skin none.

    Returns:
        The mesh item, the skin trait and its bones.

    """
    scene = app.scene()
    with skinned_alive.undo_suspended():
        mesh = scene.add_item("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
        item = scene.add_item("skin")
        add_to_stack(mesh=mesh, deformer=item)
        bones = [
            scene.add_item("bone")
            for _ in range(3)
        ]
        for bone in bones:
            item.add_bone(bone)
        if weights is not None:
            item.set_weights(weights)
    return mesh, item.trait("skin"), bones


# ----------------------------------------------------------------------------------------------------------------------
def select(app, vertices):
    """
    Selects vertices without recording it.

    Args:
        app: The app.
        vertices: The vertices of each mesh item.

    """
    with skinned_alive.undo_suspended():
        app.selection().select("vertices", vertices)


# ----------------------------------------------------------------------------------------------------------------------
def test_smoothed_weights():
    """
    Vertices move toward the average of their neighbours by their own amount,
    from the weights as they were. One with no neighbours stays as it is.

    """
    weights = np.array([[1, 0], [0, 1], [1, 0], [0.5, 0.5]], dtype=np.float32)
    result = skinned_alive.library("skinning").smoothed_weights(
        weights=weights,
        edges=np.array([[0, 1], [1, 2]]),
        vertices=np.array([1, 0, 3]),
        amounts=np.array([0.5, 1.0, 1.0]),
    )
    assert np.allclose(result, [[0.5, 0.5], [0.0, 1.0], [0.5, 0.5]])


# ----------------------------------------------------------------------------------------------------------------------
def test_smooth_only_changes_the_given_vertices(app):
    """
    The neighbours are read but not changed.

    """
    mesh, skin, bones = strip(app)
    skinned_alive.library("skinning").smooth(skin=skin, vertices=[1], amounts=1.0)
    assert np.allclose(skin.weights_array(), [[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 1, 0]])


# ----------------------------------------------------------------------------------------------------------------------
def test_smooth_selected(app):
    """
    Every skin of every selected mesh is smoothed, around its locks, as one
    undo step.

    """
    mesh, skin, bones = strip(app)
    other_mesh, other_skin, other_bones = strip(app)
    with skinned_alive.undo_suspended():
        skin.set_vertices_locked(vertices=[2], locked=True)
        other_skin.set_bone_locked(bone=other_bones[0], locked=True)
    before = skin.weights_array()
    select(app, {mesh: [1, 2], other_mesh: [0, 1, 2, 3]})

    preferences.set_preference(preference_id="internal.smooth_selected.strength", value=1.0)
    app.tool("smooth_selected").smooth()

    # -- With its first bone locked the other skin has nothing it can move
    assert np.allclose(skin.weights_array(), [[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 1, 0]])
    assert np.allclose(other_skin.weights_array(), before)

    skinned_alive.undo()
    assert np.array_equal(skin.weights_array(), before)
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_smooth_around_a_locked_bone(app):
    """
    The other bones are smoothed in what the locked one leaves.

    """
    mesh, skin, bones = strip(app, weights=[[0.5, 0.5, 0], [0.5, 0, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5]])
    skin.set_bone_locked(bone=bones[0], locked=True)
    skinned_alive.library("skinning").smooth(skin=skin, vertices=[0, 1], amounts=0.5)
    assert np.allclose(skin.weights_array()[:2], [[0.5, 0.25, 0.25]] * 2)


# ----------------------------------------------------------------------------------------------------------------------
def test_smoothing_a_skin_with_no_weights(app):
    """
    There is nothing to smooth, so nothing happens.

    """
    mesh, skin, bones = strip(app, weights=None)
    select(app, {mesh: [0, 1]})
    app.tool("smooth_selected").smooth()
    assert not skin.weights_array().any()
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_smoothing_a_transparent_layer(app):
    """
    The totals are smoothed too, rather than filled up to one, as they are how
    opaque the layer is. Layers below are left alone.

    """
    mesh, skin, bones = strip(app)
    before = skin.weights_array()
    skin.add_layer("fix", "transparent")
    skin.set_weights([[0.4, 0, 0]] + [[0, 0, 0]] * 3, layer_name="fix")
    skin.set_active_layer("fix")

    skinned_alive.library("skinning").smooth(skin=skin, vertices=[0, 1], amounts=0.5)

    assert np.allclose(skin.weights_array(), [[0.2, 0, 0], [0.1, 0, 0], [0, 0, 0], [0, 0, 0]])
    assert np.array_equal(skin.weights_array("base"), before)


# ----------------------------------------------------------------------------------------------------------------------
def test_nothing_selected_is_refused(app):
    """
    The user is told why nothing happened, and there is nothing to undo.

    """
    strip(app)
    messages = []
    app.message_sent.connect(messages.append)
    app.tool("smooth_selected").smooth()
    assert messages[-1].kind is skinned_alive.MessageKind.REFUSAL
    assert not skinned_alive.undo_stack().can_undo
