"""
The "items" selection type, and Selection.last_item, which follows what the
user selected last across every selection type.
"""
import pytest

import skinned_alive
from skinned_alive import SelectionModifier


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene():
    """
    Gives a scene with two bones, a triangle mesh and a skin, with an empty
    undo stack.

    """
    scene = skinned_alive.Scene()
    with skinned_alive.undo_suspended():
        scene.upper = scene.add_item("bone")
        scene.lower = scene.add_item("bone")
        scene.mesh = scene.add_item("mesh")
        scene.mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 1, 2]])
        scene.skin = scene.add_item("skin")
    skinned_alive.undo_stack().clear()
    return scene


# ----------------------------------------------------------------------------------------------------------------------
def test_any_item_can_be_selected(scene):
    """
    The "items" type takes items of every kind, whole.

    """
    selection = scene.selection()
    selection.select("items", scene.all_items())
    assert selection.items("items") == scene.all_items()
    assert set(selection.get("items").values()) == {None}


# ----------------------------------------------------------------------------------------------------------------------
def test_last_item_follows_every_type(scene):
    """
    It is the last item of whichever type changed last, and undo and redo take
    it back and forward.

    """
    selection = scene.selection()
    assert selection.last_item() is None

    selection.select("bones", [scene.upper, scene.lower])
    assert selection.last_item() is scene.lower

    selection.select("vertices", {scene.mesh: [0, 1]})
    assert selection.last_item() is scene.mesh

    selection.select("items", scene.skin)
    assert selection.last_item() is scene.skin

    # -- Changing which vertices are selected counts too
    selection.select("vertices", {scene.mesh: [0]}, modifier=SelectionModifier.REMOVE)
    assert selection.last_item() is scene.mesh

    for expected in (scene.skin, scene.mesh, scene.lower, None):
        skinned_alive.undo()
        assert selection.last_item() is expected

    for expected in (scene.lower, scene.mesh, scene.skin, scene.mesh):
        skinned_alive.redo()
        assert selection.last_item() is expected


# ----------------------------------------------------------------------------------------------------------------------
def test_selecting_the_same_item_again(scene):
    """
    Going back to an item which is still selected as another type makes it the
    last item, and says so. Doing it twice records nothing more.

    """
    selection = scene.selection()
    selection.select("bones", scene.upper)
    selection.select("vertices", {scene.mesh: [0]})

    changes = []
    selection.changed.connect(changes.append)
    selection.select("bones", scene.upper)
    assert selection.last_item() is scene.upper
    assert changes == ["bones"]

    selection.select("bones", scene.upper)
    assert changes == ["bones"]

    skinned_alive.undo()
    assert selection.last_item() is scene.mesh


# ----------------------------------------------------------------------------------------------------------------------
def test_what_does_nothing_does_not_count(scene):
    """
    Adding nothing, removing what is not selected, and clearing what is
    already empty all leave the last item alone and record nothing.

    """
    selection = scene.selection()
    selection.select("bones", scene.upper)
    selection.select("vertices", {scene.mesh: [0]})
    skinned_alive.undo_stack().clear()

    selection.select("bones", [], modifier=SelectionModifier.ADD)
    selection.select("bones", scene.lower, modifier=SelectionModifier.REMOVE)
    selection.clear("items")
    assert selection.last_item() is scene.mesh
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_last_item_falls_back(scene):
    """
    When the last type has nothing left, whether cleared or deleted, the one
    changed before it is used.

    """
    selection = scene.selection()
    selection.select("bones", [scene.upper, scene.lower])
    selection.select("vertices", {scene.mesh: [0]})
    selection.select("items", scene.skin)

    scene.skin.delete()
    assert selection.last_item() is scene.mesh

    selection.clear("vertices")
    assert selection.last_item() is scene.lower

    scene.lower.delete()
    assert selection.last_item() is scene.upper

    selection.clear()
    assert selection.last_item() is None
