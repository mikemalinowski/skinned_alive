"""
Taking off the weights of bones which hardly move a vertex.
"""
import numpy as np
import pytest
from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind
THRESHOLD = "internal.optimise_skin.threshold"
WEIGHTS = [
    [0.6, 0.392, 0.008, 0.0],
    [0.5, 0.49, 0.01, 0.0],
    [0.985, 0.0, 0.009, 0.006],
]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def skin(app):
    """
    Gives a triangle with a chain of four bones, turned and scaled so that nothing lines
    up, and what was said in messages.

    Args:
        app: The app.

    """
    scene = app.scene()
    mesh = scene.add_item("mesh")
    mesh.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    mesh.set_position([3.0, -2.0, 1.0])
    mesh.set_euler_rotation([20.0, 40.0, 10.0])
    skin = scene.add_item("skin")
    add_to_stack(mesh=mesh, deformer=skin)
    parent = None
    for index in range(4):
        bone = scene.add_item("bone")
        if parent is not None:
            parent.add_child(bone)
        bone.set_position([0.5, 0.2 * index, 0.0])
        skin.add_bone(bone)
        bone.set_euler_rotation([0.0, 25.0, 15.0 * index])
        parent = bone
    skin.set_weights(WEIGHTS)
    skinned_alive.undo_stack().clear()
    app.messages = []
    app.message_sent.connect(app.messages.append)
    return skin


# ----------------------------------------------------------------------------------------------------------------------
def test_the_movement_is_that_of_the_mesh(app, skin):
    """
    What is measured is how far the vertices really go when only that bone is moved. The
    scene is left as it was.

    """
    mesh = skin.trait("deformer").mesh()
    bone = skin.bones()[3]
    measured = skin.measure_bone_movement(vertices=[2, 0, 7])
    np.testing.assert_allclose(measured, [WEIGHTS[2], WEIGHTS[0], [0.0] * 4], atol=1e-6)
    assert not skinned_alive.undo_stack().can_undo

    # -- The last bone has no children, which would go with it
    before = np.array(mesh.get_deformed_data().positions)
    bone.set_position(np.array([0.5, 0.6, 0.0]) + [1.0, 0.0, 0.0])
    after = np.array(mesh.get_deformed_data().positions)
    assert np.linalg.norm(after - before, axis=1)[2] == pytest.approx(measured[0, 3], abs=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_low_ones_go_and_the_total_stays(app, skin):
    """
    With nothing selected every vertex is done, in one undo step. A bone which moves a
    vertex by just the threshold is kept.

    """
    preferences.set_preference(preference_id=THRESHOLD, value=0.01)
    app.tool("optimise_skin").optimise()
    expected = [[0.6 / 0.992, 0.392 / 0.992, 0, 0], WEIGHTS[1], [1.0, 0, 0, 0]]
    np.testing.assert_allclose(skin.weights_array(), expected, atol=1e-6)
    assert np.count_nonzero(skin.weights_array()) == 6
    assert app.messages[-1].kind is KINDS.SUCCESS
    assert app.messages[-1].text == "Removed 3 weights from 2 vertices"

    skinned_alive.undo()
    np.testing.assert_allclose(skin.weights_array(), WEIGHTS, atol=1e-6)
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_only_the_selected_vertices(app, skin):
    """
    The others keep their weights. Vertices with no skin change nothing.

    """
    mesh = skin.trait("deformer").mesh()
    app.selection().select("vertices", {mesh: [0]})
    app.tool("optimise_skin").optimise()
    assert np.count_nonzero(skin.weights_array(), axis=1).tolist() == [2, 3, 3]

    plain = app.scene().add_item("mesh")
    plain.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    app.selection().select("vertices", {plain: [0]})
    app.tool("optimise_skin").optimise()
    assert app.messages[-1].kind is KINDS.REFUSAL
    assert np.count_nonzero(skin.weights_array(), axis=1).tolist() == [2, 3, 3]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_threshold(app, skin):
    """
    A higher one takes more, but never the bone which moves the vertex the most. With
    nothing under it there is nothing to undo.

    """
    preferences.set_preference(preference_id=THRESHOLD, value=0.001)
    app.tool("optimise_skin").optimise()
    assert app.messages[-1].text == "No bone moves a vertex by less than 0.001"
    assert not skinned_alive.undo_stack().can_undo

    skin.set_weights([[0.4, 0.3, 0.2, 0.1]] * 3)
    preferences.set_preference(preference_id=THRESHOLD, value=0.5)
    app.tool("optimise_skin").optimise()
    np.testing.assert_allclose(skin.weights_array(), [[1.0, 0, 0, 0]] * 3, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_locks(app, skin):
    """
    Locked weights stay as they are and are counted, as are those which have nowhere to
    go because every other bone is locked.

    """
    preferences.set_preference(preference_id=THRESHOLD, value=0.01)
    bones = skin.bones()
    skin.set_bone_locked(bones[2], True)
    app.tool("optimise_skin").optimise()
    np.testing.assert_allclose(skin.weights_array()[:, 2], [0.008, 0.01, 0.009], atol=1e-6)
    np.testing.assert_allclose(skin.weights_array()[2], [0.991, 0, 0.009, 0], atol=1e-6)
    assert app.messages[-1].kind is KINDS.PARTIAL
    assert app.messages[-1].text == "Removed 1 weight from 1 vertex, 2 kept by locks"

    skin.set_bone_locked(bones[2], False)
    for index in (0, 1):
        skin.set_bone_locked(bones[index], True)
    before = skin.weights_array().copy()
    app.tool("optimise_skin").optimise()
    np.testing.assert_array_equal(skin.weights_array(), before)
    assert app.messages[-1].text == "Removed no weights, 2 kept by locks"


# ----------------------------------------------------------------------------------------------------------------------
def test_layers(app, skin):
    """
    A bone is measured with every layer combined, so a small weight on a layer is kept if
    the bone moves the vertex enough. Only the active layer changes, and weights which are
    hidden by another layer are not touched.

    """
    skin.add_layer(layer_name="fix", layer_type="transparent")
    skin.set_active_layer("fix")
    skin.set_weights([[0.005, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.004], [0.0, 1.0, 0.0, 0.0]])
    base = skin.weights_array(layer_name=skin.base_layer).copy()

    app.tool("optimise_skin").optimise()
    fix = skin.weights_array()
    assert fix[0, 0] == pytest.approx(0.005)
    assert not fix[1].any()
    np.testing.assert_array_equal(skin.weights_array(layer_name=skin.base_layer), base)
    assert app.messages[-1].kind is KINDS.PARTIAL
    assert "on other layers" in app.messages[-1].text

    # -- The last vertex shows nothing of the base layer
    skin.set_active_layer(None)
    app.tool("optimise_skin").optimise()
    np.testing.assert_array_equal(skin.weights_array()[2], base[2])


# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget(app, skin):
    """
    It has a button and the threshold, which is stored and goes back to its default.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = app.tool("optimise_skin").ui()
    button, threshold = widget.widgets()
    assert isinstance(threshold, library.NumberButton)
    assert threshold.value() == pytest.approx(0.01125)
    for value, text in ((0.01, "0.01"), (0.001, "0.001"), (0.0001, "0.0001"), (0.01237, "0.0124"), (0.5, "0.5")):
        threshold.set_value(value)
        assert threshold.text() == text
        assert threshold.property("skinned_alive_value") == text
    threshold.set_value(0.05)
    threshold.drag_finished.emit(threshold.value())
    assert preferences.get_preference(preference_id=THRESHOLD) == pytest.approx(0.05)

    button.click()
    assert app.messages[-1].text.startswith("Removed 4 weights")
    widget.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
