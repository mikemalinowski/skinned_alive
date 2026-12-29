"""
The scene selection: one independent selection per selection type, the ways
of combining selections, undo, and leaving out what no longer exists.
"""


import numpy as np
import pytest

import skinned_alive
from skinned_alive import SelectionModifier


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stack():
    """
    Gives the undo stack, empty.

    """
    stack = skinned_alive.undo_stack()
    stack.clear()
    return stack


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene():
    """
    Gives a scene with two bones and a quad mesh, made without recording.

    """
    scene = skinned_alive.Scene()
    with skinned_alive.undo_suspended():
        scene.upper = scene.add_item("bone")
        scene.lower = scene.add_item("bone")
        scene.mesh = scene.add_item("mesh")
        scene.mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
    skinned_alive.undo_stack().clear()
    return scene


# ----------------------------------------------------------------------------------------------------------------------
def vertices_of(scene):
    """
    Gives the vertex selection as plain lists, for comparing.

    Args:
        scene: The scene whose selection to read.

    Returns:
        A dict of mesh item to its selected vertex ids, as a list.

    """
    return {
        item: components.tolist()
        for item, components in scene.selection().get("vertices").items()
    }


# -- Independent types
# ----------------------------------------------------------------------------------------------------------------------
def test_selecting_bones_leaves_vertices_selected(scene, stack):
    """
    Checks each selection type is independent: selecting transforms leaves the
    vertex selection alone.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("vertices", {scene.mesh: [0, 2]})
    selection.select("transforms", [scene.upper])

    assert selection.items("transforms") == [scene.upper]
    assert vertices_of(scene) == {scene.mesh: [0, 2]}


# ----------------------------------------------------------------------------------------------------------------------
def test_items_a_type_cannot_select_are_left_out(scene, stack):
    """
    Checks items a selection type cannot hold, such as a bone given to the
    vertex selection, are left out.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("vertices", {scene.upper: [0], scene.mesh: [1]})
    assert vertices_of(scene) == {scene.mesh: [1]}


# ----------------------------------------------------------------------------------------------------------------------
def test_an_unknown_type_raises(scene, stack):
    """
    Checks selecting with an unknown selection type raises a KeyError.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    with pytest.raises(KeyError):
        scene.selection().select("faces", [scene.mesh])


# -- Modifiers
# ----------------------------------------------------------------------------------------------------------------------
def test_transform_modifiers_keep_the_selection_order(scene, stack):
    """
    Checks the add, toggle and remove modifiers on the transform selection,
    keeping items in the order they were selected.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("transforms", [scene.lower])
    selection.select("transforms", [scene.upper, scene.lower], modifier=SelectionModifier.ADD)
    assert selection.items("transforms") == [scene.lower, scene.upper]

    selection.select("transforms", scene.lower, modifier=SelectionModifier.TOGGLE)
    assert selection.items("transforms") == [scene.upper]

    selection.select("transforms", [scene.upper], modifier=SelectionModifier.REMOVE)
    assert selection.items("transforms") == []


# ----------------------------------------------------------------------------------------------------------------------
def test_vertex_modifiers_combine_ids(scene, stack):
    """
    Checks the vertex selection sorts and dedupes ids, and that the add, toggle
    and remove modifiers combine them.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("vertices", {scene.mesh: [2, 0, 2]})
    assert vertices_of(scene) == {scene.mesh: [0, 2]}

    selection.select("vertices", {scene.mesh: [1]}, modifier=SelectionModifier.ADD)
    assert vertices_of(scene) == {scene.mesh: [0, 1, 2]}

    selection.select("vertices", {scene.mesh: [0, 3]}, modifier=SelectionModifier.TOGGLE)
    assert vertices_of(scene) == {scene.mesh: [1, 2, 3]}

    selection.select("vertices", {scene.mesh: [1, 2, 3]}, modifier=SelectionModifier.REMOVE)
    assert vertices_of(scene) == {}


# ----------------------------------------------------------------------------------------------------------------------
def test_vertices_need_ids_except_when_removing(scene, stack):
    """
    Checks the vertex selection refuses meshes given without ids, except when
    removing, where a mesh alone removes all its vertices.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    with pytest.raises(ValueError):
        selection.select("vertices", [scene.mesh])

    selection.select("vertices", {scene.mesh: [0, 1]})
    selection.select("vertices", [scene.mesh], modifier=SelectionModifier.REMOVE)
    assert vertices_of(scene) == {}


# ----------------------------------------------------------------------------------------------------------------------
def test_a_modifier_which_is_not_a_selection_modifier_raises(scene, stack):
    """
    Checks a modifier given as a string rather than a SelectionModifier raises
    a TypeError.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    with pytest.raises(TypeError):
        scene.selection().select("transforms", [scene.upper], modifier="add")


# -- Undo
# ----------------------------------------------------------------------------------------------------------------------
def test_each_selection_is_one_undo_step(scene, stack):
    """
    Checks every selection change is one undo step, undone and redone per
    selection type.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("transforms", [scene.upper])
    selection.select("vertices", {scene.mesh: [3]})
    assert len(stack.undo_labels) == 2

    stack.undo()
    assert vertices_of(scene) == {}
    assert selection.items("transforms") == [scene.upper]

    stack.undo()
    assert selection.items("transforms") == []

    stack.redo(2)
    assert selection.items("transforms") == [scene.upper]
    assert vertices_of(scene) == {scene.mesh: [3]}


# ----------------------------------------------------------------------------------------------------------------------
def test_selecting_what_is_selected_adds_no_step(scene, stack):
    """
    Checks that a selection which changes nothing records no undo step.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("transforms", [scene.upper])
    selection.select("transforms", [scene.upper])
    selection.select("transforms", [scene.upper], modifier=SelectionModifier.ADD)
    assert len(stack.undo_labels) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_clearing_every_type_is_one_step(scene, stack):
    """
    Checks clearing the selection empties every type as one undo step, which
    undo brings back.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("transforms", [scene.upper])
    selection.select("vertices", {scene.mesh: [0]})
    stack.clear()

    selection.clear()
    assert selection.items("transforms") == []
    assert vertices_of(scene) == {}
    assert len(stack.undo_labels) == 1

    stack.undo()
    assert selection.items("transforms") == [scene.upper]
    assert vertices_of(scene) == {scene.mesh: [0]}


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_given_back_cannot_change_the_selection(scene, stack):
    """
    Checks changing the arrays get gives back does not change the selection.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("vertices", {scene.mesh: [0, 1]})
    selection.get("vertices")[scene.mesh][0] = 3
    assert vertices_of(scene) == {scene.mesh: [0, 1]}


# -- What no longer exists
# ----------------------------------------------------------------------------------------------------------------------
def test_a_deleted_item_is_left_out_and_comes_back_with_undo(scene, stack):
    """
    Checks a deleted item drops out of the selection, and is selected again
    when the delete is undone.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("transforms", [scene.upper, scene.lower])

    scene.lower.delete()
    assert selection.items("transforms") == [scene.upper]

    stack.undo()
    assert selection.items("transforms") == [scene.upper, scene.lower]


# ----------------------------------------------------------------------------------------------------------------------
def test_vertices_the_mesh_no_longer_has_are_left_out(scene, stack):
    """
    Checks vertex ids beyond the mesh's vertex count, after its faces change,
    are left out of the selection.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    selection.select("vertices", {scene.mesh: [0, 3]})

    scene.mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 1, 2]])
    assert vertices_of(scene) == {scene.mesh: [0]}


# ----------------------------------------------------------------------------------------------------------------------
def test_changed_says_which_type_changed(scene, stack):
    """
    Checks the changed signal gives the selection type which changed, for
    selections and undo alike.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    changes = []
    scene.selection().changed.connect(changes.append)

    scene.selection().select("transforms", [scene.upper])
    scene.selection().select("vertices", {scene.mesh: [0]})
    stack.undo()
    assert changes == ["transforms", "vertices", "vertices"]


# -- Picking
# ----------------------------------------------------------------------------------------------------------------------
class FakeMeshDrawable:
    """
    Stands in for the mesh drawable, giving a fixed vertex for any pick.

    """
    identifier = "mesh"

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_from_pick(self, pick_info):
        """
        Gives the vertex stored in the pick info.

        Args:
            pick_info: The pick info, holding the vertex under a "vertex" key.

        Returns:
            The vertex id, or None if the pick has none.

        """
        return pick_info.get("vertex")


# ----------------------------------------------------------------------------------------------------------------------
def test_picking_a_mesh_selects_the_nearest_vertex(scene, stack):
    """
    Checks picking a mesh for the vertex selection selects the vertex the
    drawable maps the pick to, and a pick with no vertex changes nothing.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    assert selection.select_from_pick("vertices", scene.mesh, {"vertex": 2}, FakeMeshDrawable())
    assert vertices_of(scene) == {scene.mesh: [2]}

    # -- A pick which lands nowhere on the surface changes nothing
    assert not selection.select_from_pick("vertices", scene.mesh, {}, FakeMeshDrawable())
    assert vertices_of(scene) == {scene.mesh: [2]}


# ----------------------------------------------------------------------------------------------------------------------
def test_picking_a_bone_selects_it_as_a_transform(scene, stack):
    """
    Checks a picked bone is selected as a transform, but not for the vertex
    selection.

    Args:
        scene: A scene with two bones and a quad mesh.
        stack: The undo stack, emptied.

    """
    selection = scene.selection()
    assert selection.select_from_pick("transforms", scene.upper, {}, None)
    assert not selection.select_from_pick("vertices", scene.upper, {}, None)
    assert selection.items("transforms") == [scene.upper]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_mesh_object_maps_a_pick_back_to_a_vertex(scene):
    """
    Checks MeshObject maps a face index and face coordinates to the nearest
    corner's vertex, and gives None for a face or pick it does not have.

    Args:
        scene: A scene with two bones and a quad mesh.

    """
    import pygfx as gfx
    from skinned_alive.viewport.objects import MeshObject

    with skinned_alive.undo_suspended():
        scene.mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[2, 0, 1]])

    mesh_object = MeshObject(material=gfx.MeshBasicMaterial())
    mesh_object.set_mesh_data(
        mesh_data=scene.mesh.trait("mesh").get_deformed_data(),
        world_matrix=scene.mesh.trait("transform").world_matrix(),
    )

    # -- The face goes 2, 0, 1, so the middle corner of the triangle is vertex 0
    assert mesh_object.vertex_from_pick({"face_index": 0, "face_coord": (0.1, 0.8, 0.1)}) == 0
    assert mesh_object.vertex_from_pick({"face_index": 5, "face_coord": (1, 0, 0)}) is None
    assert mesh_object.vertex_from_pick({}) is None
