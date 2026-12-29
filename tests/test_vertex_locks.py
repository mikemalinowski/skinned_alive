"""
The vertex locks tool over two skins, and the drawable which shows the locks.
"""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

from Qt import QtTest, QtCore, QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import check_undo


# ----------------------------------------------------------------------------------------------------------------------
def add_skinned_square(scene, bone, offset=0.0):
    """
    Adds a square of four vertices, moved by one bone through a deformer stack.

    Args:
        scene: The scene.
        bone: The bone.
        offset: How far along x to put it.

    Returns:
        The mesh item, the deformer stack item and the skin trait.

    """
    mesh = scene.add_item("mesh")
    mesh.set_faces(
        [
            [offset, 0.0, 0.0],
            [offset + 1.0, 0.0, 0.0],
            [offset + 1.0, 1.0, 0.0],
            [offset, 1.0, 0.0],
        ],
        [[0, 1, 2, 3]],
    )
    stack = scene.add_item("deformer_stack")
    mesh.add_child(stack)
    return mesh, stack, add_skin(scene=scene, mesh=mesh, stack=stack, bone=bone)


# ----------------------------------------------------------------------------------------------------------------------
def add_skin(scene, mesh, stack, bone):
    """
    Adds a skin to a deformer stack, moved by one bone.

    Args:
        scene: The scene.
        mesh: The mesh item.
        stack: The deformer stack item.
        bone: The bone.

    Returns:
        The skin trait.

    """
    item = scene.add_item("skin")
    stack.add_deformer(item)
    item.add_bone(bone)
    item.set_weights([[1.0]] * 4)
    return item.trait("skin")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def body(app):
    """
    Gives two skinned squares in the scene of the app, as
    (first mesh, first skin, second mesh, second skin, bones).

    """
    scene = app.scene()
    with skinned_alive.undo_suspended():
        bones = [scene.add_item("bone"), scene.add_item("bone")]
        first_mesh, _, first_skin = add_skinned_square(scene=scene, bone=bones[0])
        second_mesh, _, second_skin = add_skinned_square(scene=scene, bone=bones[0], offset=2.0)
    skinned_alive.undo_stack().clear()
    return first_mesh, first_skin, second_mesh, second_skin, bones


# ----------------------------------------------------------------------------------------------------------------------
def test_locking_reaches_every_selected_skin(app, body):
    """
    Lock Selected locks the selected vertices of both skins as one step, and
    Unlock Selected only lets go of those selected.

    """
    first_mesh, first_skin, second_mesh, second_skin, _ = body
    tool = app.tool("vertex_locks")
    app.selection().select("vertices", {first_mesh: [0, 1], second_mesh: [3]})

    assert check_undo(tool.lock_selected, first_skin.item(), second_skin.item()) == 1
    assert first_skin.locked_vertices().tolist() == [0, 1]
    assert second_skin.locked_vertices().tolist() == [3]

    app.selection().select("vertices", {first_mesh: [1, 2]})
    assert check_undo(tool.unlock_selected, first_skin.item(), second_skin.item()) == 1
    assert first_skin.locked_vertices().tolist() == [0]
    assert second_skin.locked_vertices().tolist() == [3]


# ----------------------------------------------------------------------------------------------------------------------
def test_unlock_all_ignores_the_selection(app, body):
    """
    Unlock All unlocks every skin in one step, whatever is selected.

    """
    first_mesh, first_skin, _, second_skin, _ = body
    first_skin.set_vertices_locked([0, 1], True)
    second_skin.set_vertices_locked([2], True)
    app.selection().select("vertices", {first_mesh: [3]})

    assert check_undo(app.tool("vertex_locks").unlock_all, first_skin.item(), second_skin.item()) == 1
    assert not len(first_skin.locked_vertices())
    assert not len(second_skin.locked_vertices())


# ----------------------------------------------------------------------------------------------------------------------
def test_select_locked(app, body):
    """
    Select Locked selects the locked vertices of every mesh, with those of two
    skins on one mesh together, and nothing when none are locked.

    """
    first_mesh, first_skin, second_mesh, second_skin, bones = body
    scene = app.scene()
    another_skin = add_skin(
        scene=scene,
        mesh=first_mesh,
        stack=scene.items_with_traits("deformer_stack")[0],
        bone=bones[0],
    )
    first_skin.set_vertices_locked([2], True)
    another_skin.set_vertices_locked([0, 2], True)
    second_skin.set_vertices_locked([1], True)
    app.selection().select("bones", [bones[0]])

    app.tool("vertex_locks").select_locked()
    selected = app.selection().get("vertices")
    assert selected[first_mesh].tolist() == [0, 2]
    assert selected[second_mesh].tolist() == [1]
    assert app.selection().items("bones") == [bones[0]]

    app.tool("vertex_locks").unlock_all()
    app.tool("vertex_locks").select_locked()
    assert app.selection().get("vertices") == {}


# ----------------------------------------------------------------------------------------------------------------------
def test_an_edit_leaves_locked_vertices_alone(app, body):
    """
    What is locked with the tool keeps its weights when the selection is edited.

    """
    first_mesh, first_skin, _, _, bones = body
    app.selection().select("vertices", {first_mesh: [0]})
    app.tool("vertex_locks").lock_selected()

    first_skin.edit_weights(
        vertices=[0, 1],
        bones=[bones[1]],
        weights=[[1.0], [1.0]],
    )
    assert first_skin.weights_for(vertices=[0, 1], bones=bones).tolist() == [[1.0, 0.0], [0.0, 1.0]]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons_do_what_they_say(app, body):
    """
    The widget of the tool has a working button for each operation.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    first_mesh, first_skin, _, _, _ = body
    widget = app.tool("vertex_locks").ui()
    buttons = {
        button.accessibleName(): button
        for button in widget.widgets()
    }
    app.selection().select("vertices", {first_mesh: [0, 1]})

    def click(label):
        """
        Clicks a button.

        Args:
            label: What it is called.

        Returns:
            The locked vertices after it.

        """
        QtTest.QTest.mouseClick(buttons[label], QtCore.Qt.LeftButton)
        return first_skin.locked_vertices().tolist()

    assert click("Lock Selected") == [0, 1]
    app.selection().select("vertices", {first_mesh: [1]})
    assert click("Unlock Selected") == [0]
    click("Select Locked")
    assert app.selection().get("vertices")[first_mesh].tolist() == [0]
    assert click("Unlock All") == []


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport onto the scene of the app, which draws offscreen.

    """
    viewport = skinned_alive.viewport.Viewport(
        app.scene(),
        canvas=offscreen.RenderCanvas(size=(200, 200)),
    )
    yield viewport
    viewport.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_are_drawn(app, body, viewport):
    """
    A point is on each locked vertex, moves with the mesh, and goes again when
    the lock is undone.

    """
    first_mesh, first_skin, second_mesh, _, bones = body
    viewport.sync()
    drawable = viewport.drawable(item=first_mesh, identifier="mesh.locked_vertices")
    assert not drawable.points.visible

    first_skin.set_vertices_locked([1, 2], True)
    viewport.sync()
    assert drawable.points.visible
    assert drawable.points.geometry.positions.data.tolist() == [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    assert not viewport.drawable(item=second_mesh, identifier="mesh.locked_vertices").points.visible

    bones[0].set_position([0.0, 0.0, 5.0])
    viewport.sync()
    assert np.allclose(drawable.points.geometry.positions.data[:, 2], 5.0)

    skinned_alive.undo()
    skinned_alive.undo()
    viewport.sync()
    assert not drawable.points.visible


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_of_a_skin_added_later_are_drawn(app, body, viewport):
    """
    A skin which joins the stack once it is being drawn has its locks followed.

    """
    first_mesh, first_skin, _, _, bones = body
    viewport.sync()
    scene = app.scene()
    later_skin = add_skin(
        scene=scene,
        mesh=first_mesh,
        stack=scene.items_with_traits("deformer_stack")[0],
        bone=bones[0],
    )
    viewport.sync()
    later_skin.set_vertices_locked([3], True)
    first_skin.set_vertices_locked([0], True)
    viewport.sync()

    points = viewport.drawable(item=first_mesh, identifier="mesh.locked_vertices").points
    assert points.visible
    assert len(points.geometry.positions.data) == 2


# ----------------------------------------------------------------------------------------------------------------------
def test_the_colour_can_be_changed(app, body, viewport):
    """
    The preferences of the drawable apply at once, and the points show in the
    picture in that colour.

    """
    first_mesh, first_skin, _, _, _ = body
    first_skin.set_vertices_locked([0, 1, 2, 3], True)
    preferences.set_preference("viewport.locked_vertices.colour", "#ff00ff")
    preferences.set_preference("viewport.locked_vertices.size", 30.0)
    viewport.frame_all()
    viewport.sync()

    drawable = viewport.drawable(item=first_mesh, identifier="mesh.locked_vertices")
    assert drawable.material.size == 30.0

    picture = np.asarray(viewport.canvas.draw()).astype(int)
    is_magenta = (picture[..., 0] > 200) & (picture[..., 1] < 60) & (picture[..., 2] > 200)
    assert is_magenta.any()
