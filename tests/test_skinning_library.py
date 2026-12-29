"""
The skinning library: which skins a mesh has, and which a selection touches.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.testing import add_to_stack


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene():
    """
    Gives a scene, which must be kept alive while its items are used.

    """
    return skinned_alive.Scene()


# ----------------------------------------------------------------------------------------------------------------------
def add_mesh(scene):
    """
    Adds a mesh of one square, which has four vertices.

    Args:
        scene: The scene.

    Returns:
        The mesh item.

    """
    mesh = scene.add_item("mesh")
    for position in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]):
        mesh.add_vertex(position=position)
    mesh.add_face(vertex_ids=[0, 1, 2, 3])
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
def add_skin(scene, mesh, vertex_count=4):
    """
    Adds a skin to the deformer stack of a mesh, with one bone moving every
    vertex.

    Args:
        scene: The scene.
        mesh: The mesh item.
        vertex_count: How many vertices to give weights.

    Returns:
        The skin trait.

    """
    bone = scene.add_item("bone")
    item = scene.add_item("skin")
    add_to_stack(mesh=mesh, deformer=item)

    skin = item.trait("skin")
    skin.add_bone(bone=bone)
    skin.set_weights_array(weights=np.ones((vertex_count, 1), dtype=np.float32))
    return skin


# ----------------------------------------------------------------------------------------------------------------------
def described(found):
    """
    Turns the result of skins_in_selection into something to compare.

    Args:
        found: The (skin, vertices) pairs.

    Returns:
        The same with each array of vertices as a list.

    """
    return [
        (skin, vertices.tolist())
        for skin, vertices in found
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_skins_on_mesh(scene):
    """
    Every skin of the mesh is given, in scene order, and no others.

    """
    skinning = skinned_alive.library("skinning")
    body, head, bare = add_mesh(scene), add_mesh(scene), add_mesh(scene)
    first, other, second = add_skin(scene, body), add_skin(scene, head), add_skin(scene, body)

    assert skinning.skins_on_mesh(mesh=body) == [first, second]
    assert skinning.skins_on_mesh(mesh=head) == [other]
    assert skinning.skins_on_mesh(mesh=bare) == []


# ----------------------------------------------------------------------------------------------------------------------
def test_evaluated_skins_are_in_stack_order(scene):
    """
    They are given in the order the stack runs them, and a skin in no stack is
    of no mesh.

    """
    skinning = skinned_alive.library("skinning")
    mesh = add_mesh(scene)
    assert skinning.evaluated_skins(mesh=mesh) == []

    first, second = add_skin(scene, mesh), add_skin(scene, mesh)
    unused = scene.add_item("skin")
    second.item().parent().set_deformer_index(second.item(), 0)

    assert skinning.evaluated_skins(mesh=mesh) == [second, first]
    assert skinning.skins_on_mesh(mesh=mesh) == [first, second]
    assert unused.mesh() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_evaluated_skins_of_something_else(scene):
    """
    An item which cannot have a stack has no skins, rather than an error.

    """
    texture = scene.add_item("texture")

    assert skinned_alive.library("skinning").evaluated_skins(mesh=texture) == []


# ----------------------------------------------------------------------------------------------------------------------
def test_skins_in_selection_over_two_meshes(scene):
    """
    Each skin is given with the selected vertices of its own mesh, sorted. A
    selected mesh with no skin is left out.

    """
    skinning = skinned_alive.library("skinning")
    body, head, bare = add_mesh(scene), add_mesh(scene), add_mesh(scene)
    body_skin, head_skin = add_skin(scene, body), add_skin(scene, head)

    scene.selection().select("vertices", {head: [3, 1], body: [2], bare: [0]})
    found = skinning.skins_in_selection(selection=scene.selection())

    assert described(found) == [
        (head_skin, [1, 3]),
        (body_skin, [2]),
    ]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("vertex_count", [0, 2])
def test_skins_in_selection_gives_unweighted_vertices(scene, vertex_count):
    """
    Vertices which the skin has no weights for yet are given, as otherwise
    nothing could start giving them some. Those not on the mesh are not.

    Args:
        scene: The scene.
        vertex_count: How many vertices have weights.

    """
    mesh = add_mesh(scene)
    skin = add_skin(scene, mesh, vertex_count=vertex_count)
    skinning = skinned_alive.library("skinning")

    scene.selection().select("vertices", {mesh: [0, 3, 99]})
    assert described(skinning.skins_in_selection(selection=scene.selection())) == [(skin, [0, 3])]


# ----------------------------------------------------------------------------------------------------------------------
def test_nothing_selected(scene):
    """
    An empty selection gives nothing, or everything when that is asked for.
    Selected vertices always come first.

    """
    skinning = skinned_alive.library("skinning")
    body, head = add_mesh(scene), add_mesh(scene)
    body_skin, head_skin = add_skin(scene, body), add_skin(scene, head)
    selection = scene.selection()

    assert skinning.skins_in_selection(selection=selection) == []
    assert described(skinning.skins_in_selection(selection=selection, everything_when_empty=True)) == [
        (body_skin, [0, 1, 2, 3]),
        (head_skin, [0, 1, 2, 3]),
    ]

    selection.select("vertices", {head: [1]})
    assert described(skinning.skins_in_selection(selection=selection, everything_when_empty=True)) == [
        (head_skin, [1]),
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_influence_counts_over_two_skins(scene):
    """
    Each bone counts the given vertices it has weight on, over every skin. A
    bone a skin uses is there with 0, and one no skin uses is not.

    """
    skinning = skinned_alive.library("skinning")
    body_skin, head_skin = add_skin(scene, add_mesh(scene)), add_skin(scene, add_mesh(scene))
    shared, other = body_skin.bones()[0], head_skin.bones()[0]
    head_skin.edit_weights(vertices=[0], bones=[shared], weights=[[1.0]])
    scene.add_item("bone")

    counts = skinning.influence_counts(found=[(body_skin, [0, 1]), (head_skin, [0, 3])])
    assert counts == {shared: 3, other: 1}
    assert skinning.influence_counts(found=[(head_skin, [0])]) == {shared: 1, other: 0}
    assert skinning.influence_counts(found=[]) == {}
    influences = skinning.influences(found=[(head_skin, [0])])
    assert (influences[shared][0], influences[other]) == (1, (0, 0.0))
    assert influences[shared][1] == pytest.approx(1.0)
