"""
Applying the limit on how many bones a vertex can have.
"""
import numpy as np
import pytest
from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind
LIMIT = "skin.influences.max"
WEIGHTS = [
    [0.4, 0.3, 0.2, 0.1],
    [0.5, 0.5, 0.0, 0.0],
    [0.1, 0.2, 0.3, 0.4],
]


# ----------------------------------------------------------------------------------------------------------------------
def add_skin(app):
    """
    Adds a triangle with four bones on some of its vertices.

    Args:
        app: The app.

    Returns:
        The skin.

    """
    scene = app.scene()
    mesh = scene.add_item("mesh")
    mesh.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    skin = scene.add_item("skin")
    add_to_stack(mesh=mesh, deformer=skin)
    for _ in range(4):
        skin.add_bone(scene.add_item("bone"))
    skin.set_weights(WEIGHTS)
    return skin


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def skin(app):
    """
    Gives a skin, with the limit then lowered to two and what was said in messages.

    Args:
        app: The app.

    """
    skin = add_skin(app=app)
    preferences.set_preference(preference_id=LIMIT, value=2)
    skinned_alive.undo_stack().clear()
    app.messages = []
    app.message_sent.connect(app.messages.append)
    return skin


# ----------------------------------------------------------------------------------------------------------------------
def test_the_smallest_go_and_the_total_stays(app, skin):
    """
    With nothing selected every vertex is limited, in one undo step.

    """
    app.tool("bone_limit").apply()
    expected = [[4 / 7, 3 / 7, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 3 / 7, 4 / 7]]
    np.testing.assert_allclose(skin.weights_array(), expected, atol=1e-6)
    assert app.messages[-1].kind is KINDS.SUCCESS
    assert app.messages[-1].text == "Limited 2 vertices to 2 bones"

    skinned_alive.undo()
    np.testing.assert_allclose(skin.weights_array(), WEIGHTS, atol=1e-6)
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_only_the_selected_vertices(app, skin):
    """
    The others are left over the limit. Vertices with no skin change nothing.

    """
    mesh = skin.trait("deformer").mesh()
    app.selection().select("vertices", {mesh: [0]})
    app.tool("bone_limit").apply()
    assert skin.vertices_over_influence_limit().tolist() == [2]

    plain = app.scene().add_item("mesh")
    plain.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    app.selection().select("vertices", {plain: [0]})
    app.tool("bone_limit").apply()
    assert app.messages[-1].kind is KINDS.REFUSAL
    assert skin.vertices_over_influence_limit().tolist() == [2]


# ----------------------------------------------------------------------------------------------------------------------
def test_hidden_skins_are_left_alone(app, skin):
    """
    With nothing selected only what can be seen is changed.

    """
    other = add_skin(app=app)
    preferences.set_preference(preference_id=LIMIT, value=1)
    before = skin.weights_array().copy()
    skin.trait("deformer").mesh().set_visibility(False)
    app.tool("bone_limit").apply()
    np.testing.assert_array_equal(skin.weights_array(), before)
    assert not len(other.vertices_over_influence_limit())


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_are_kept_and_counted(app, skin):
    """
    The locked weights stay as they are, over the limit if they must.

    """
    for bone in skin.bones()[:3]:
        skin.set_bone_locked(bone, True)
    before = skin.weights_array().copy()
    app.tool("bone_limit").apply()
    np.testing.assert_array_equal(skin.weights_array()[:, :3], before[:, :3])
    assert app.messages[-1].kind is KINDS.PARTIAL
    assert "2 still over it because of locks" in app.messages[-1].text


# ----------------------------------------------------------------------------------------------------------------------
def test_layers(app, skin):
    """
    Only the active layer changes. A transparent one keeps its totals, and what is
    over the limit once they are combined is counted.

    """
    skin.add_layer(layer_name="fix", layer_type="transparent")
    skin.set_active_layer("fix")
    preferences.set_preference(preference_id=LIMIT, value=8)
    skin.set_weights([[0.2, 0.1, 0.1, 0.0], [0.0] * 4, [0.0] * 4])
    preferences.set_preference(preference_id=LIMIT, value=2)

    base = skin.weights_array(layer_name=skin.base_layer).copy()
    app.tool("bone_limit").apply()
    np.testing.assert_array_equal(skin.weights_array(layer_name=skin.base_layer), base)
    assert np.count_nonzero(skin.weights_array()[0]) == 2
    assert skin.weights_array()[0].sum() == pytest.approx(0.4)
    assert "2 over it once the layers are combined" in app.messages[-1].text


# ----------------------------------------------------------------------------------------------------------------------
def test_nothing_to_do(app, skin):
    """
    It says so, and leaves nothing to undo.

    """
    preferences.set_preference(preference_id=LIMIT, value=4)
    app.tool("bone_limit").apply()
    assert app.messages[-1].text == "No vertex needed limiting to 4 bones"
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_the_number_is_whole(app, skin):
    """
    Dragging goes from one whole number to the next, and stores one.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = app.tool("bone_limit").ui()
    button = next(
        button
        for button in widget.widgets()
        if isinstance(button, library.NumberButton)
    )
    assert (button.value(), button.text()) == (2, "2")
    button.set_value(4.4)
    assert button.value() == 4
    button.drag_finished.emit(button.value())
    stored = preferences.get_preference(preference_id=LIMIT)
    assert stored == 4 and isinstance(stored, int)

    preferences.set_preference(preference_id=LIMIT, value=12)
    assert button.text() == "12"
    widget.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
