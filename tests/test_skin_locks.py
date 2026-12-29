"""
Editing the weights of a skin the way a tool does: bone and vertex locks, bones
the skin does not use yet, and the active layer.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive.testing import add_to_stack


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stack():
    """
    Gives the undo stack, empty before and after the test.

    """
    stack = skinned_alive.undo_stack()
    stack.clear()
    yield stack
    stack.clear()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(stack):
    """
    Gives a scene, which must be kept alive while its items are used.

    Args:
        stack: The undo stack.

    """
    return skinned_alive.Scene()


# ----------------------------------------------------------------------------------------------------------------------
def build(scene, weights=((0.5, 0.5),) * 4):
    """
    Adds a square mesh, two bones and a skin using them. Nothing is recorded.

    Args:
        scene: The scene.
        weights: The weights of each vertex, or None to give the skin none.

    Returns:
        The skin trait and a list of its bones.

    """
    with skinned_alive.undo_suspended():
        mesh = scene.add_item("mesh")
        for position in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]):
            mesh.add_vertex(position=position)
        mesh.add_face(vertex_ids=[0, 1, 2, 3])

        bones = [
            scene.add_item("bone")
            for _ in range(2)
        ]
        item = scene.add_item("skin")
        add_to_stack(mesh=mesh, deformer=item)

        skin = item.trait("skin")
        for bone in bones:
            skin.add_bone(bone=bone)
        if weights is not None:
            skin.set_weights(weights=weights)
    return skin, bones


# ----------------------------------------------------------------------------------------------------------------------
def add_bone_to_scene(scene):
    """
    Adds a bone which no skin uses, without recording it.

    Args:
        scene: The scene.

    Returns:
        The bone item.

    """
    with skinned_alive.undo_suspended():
        return scene.add_item("bone")


# ----------------------------------------------------------------------------------------------------------------------
def test_painting_a_bone_the_skin_does_not_have(scene, stack):
    """
    The bone is added, the locked bone and vertices are left exactly as they
    were, every vertex adds up to one, and one undo puts it all back.

    """
    skin, (locked, other) = build(scene, weights=[[0.3, 0.7]] * 4)
    jaw = add_bone_to_scene(scene)
    with skinned_alive.undo_suspended():
        skin.set_bone_locked(bone=locked, locked=True)
        skin.set_vertices_locked(vertices=[1, 3], locked=True)
    before = skin.serialise()

    skin.edit_weights(vertices=[0, 1, 2, 3], bones=[jaw], weights=[[0.4], [0.4], [1.0], [0.4]])

    weights = skin.weights_array()
    assert skin.bones() == [locked, other, jaw]
    assert np.array_equal(weights[:, 0], np.full(4, 0.3, dtype=np.float32))
    assert np.array_equal(weights[[1, 3]], np.array([[0.3, 0.7, 0.0]] * 2, dtype=np.float32))
    assert np.allclose(weights[[0, 2]], [[0.3, 0.3, 0.4], [0.3, 0.0, 0.7]])
    assert np.allclose(weights.sum(axis=1), 1.0)

    stack.undo()
    assert skin.serialise() == before
    assert not stack.can_undo

    stack.redo()
    assert np.array_equal(skin.weights_array(), weights)


# ----------------------------------------------------------------------------------------------------------------------
def test_starting_a_skin_with_no_weights(scene, stack):
    """
    A skin which was never given weights can be painted, along with any
    vertices past those it has.

    """
    skin, (first, second) = build(scene, weights=None)
    assert skin.weights_for(vertices=[0, 3], bones=[first, second]).tolist() == [[0, 0], [0, 0]]

    skin.edit_weights(vertices=[2], bones=[second], weights=[[0.5]])

    assert skin.weights() == [[0, 0], [0, 0], [0, 1], [0, 0]]
    stack.undo()
    assert len(skin.weights_array()) == 0


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda skin, jaw: skin.edit_weights(vertices=[0], bones=[jaw], weights=[[0.0]]),
    lambda skin, jaw: skin.edit_weights(vertices=[1], bones=[jaw], weights=[[1.0]]),
    lambda skin, jaw: skin.edit_weights(vertices=[], bones=[jaw], weights=np.zeros((0, 1))),
])
def test_edits_which_do_nothing(scene, stack, change):
    """
    A bone given no weight, or only on locked vertices, is not added and
    nothing is recorded.

    Args:
        scene: The scene.
        stack: The undo stack.
        change: Makes the edit, given the skin and a bone it does not use.

    """
    skin, bones = build(scene)
    jaw = add_bone_to_scene(scene)
    with skinned_alive.undo_suspended():
        skin.set_vertices_locked(vertices=[1], locked=True)

    change(skin, jaw)

    assert skin.bones() == bones
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_a_locked_bone_the_skin_does_not_use(scene):
    """
    A bone can be locked before the skin uses it, and is then never added.

    """
    skin, (first, second) = build(scene)
    jaw = add_bone_to_scene(scene)
    skin.set_bone_locked(bone=jaw, locked=True)

    skin.edit_weights(vertices=[0], bones=[first, jaw], weights=[[0.2, 0.8]])

    assert skin.bones() == [first, second]
    assert np.allclose(skin.get_vertex_weights(vertex_id=0), [0.2, 0.8])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arguments, error", [
    ({"vertices": [0], "weights": [[1.0, 1.0]]}, ValueError),
    ({"vertices": [-1], "weights": [[1.0]]}, IndexError),
    ({"vertices": [0], "weights": [[-1.0]]}, ValueError),
    ({"vertices": [0], "weights": [[1.0]], "layer_name": "missing"}, KeyError),
])
def test_bad_edits_change_nothing(scene, stack, arguments, error):
    """
    A mistake raises before the bone is added.

    Args:
        scene: The scene.
        stack: The undo stack.
        arguments: What to give edit_weights, along with the bone.
        error: The error it should raise.

    """
    skin, bones = build(scene)
    jaw = add_bone_to_scene(scene)

    with pytest.raises(error):
        skin.edit_weights(bones=[jaw], **arguments)

    assert skin.bones() == bones
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_edits_go_to_the_active_layer(scene):
    """
    The active layer is edited and the others are left alone. A transparent
    layer is not filled up to one, as its total is how opaque it is.

    """
    skin, (first, second) = build(scene)
    assert skin.active_layer() == skin.base_layer

    skin.add_layer("fix", "transparent")
    skin.set_active_layer("fix")
    skin.edit_weights(vertices=[0], bones=[first], weights=[[0.4]])

    assert np.allclose(skin.weights_array("fix")[0], [0.4, 0.0])
    assert np.allclose(skin.weights_array(skin.base_layer), 0.5)
    assert np.allclose(skin.weights_for(vertices=[0], bones=[second, first]), [[0.0, 0.4]])
    assert np.allclose(skin.weights_for(vertices=[0], bones=[second, first], resolved=True), [[0.3, 0.7]])

    skin.set_active_layer(None)
    assert skin.active_layer() == skin.base_layer


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_emit_their_own_signal(scene):
    """
    Locking does not look like a change to the weights, and locking what is
    already locked does nothing.

    """
    skin, (first, second) = build(scene)
    heard = []

    def on_changed(*args):
        """
        Records that the skin changed.

        Args:
            *args: Whatever the signal passes.

        """
        heard.append("changed")

    def on_locks_changed(*args):
        """
        Records that a lock changed.

        Args:
            *args: Whatever the signal passes.

        """
        heard.append("locks")

    skin.changed.connect(on_changed)
    skin.locks_changed.connect(on_locks_changed)

    for _ in range(2):
        skin.set_bone_locked(bone=first, locked=True)
        skin.set_vertices_locked(vertices=[2, 0], locked=True)

    assert heard == ["locks", "locks"]
    assert skin.locked_bones() == [first]
    assert skin.locked_vertices().tolist() == [0, 2]

    skin.set_vertices_locked(vertices=[2, 3], locked=False)
    assert skin.locked_vertices().tolist() == [0]


# ----------------------------------------------------------------------------------------------------------------------
def test_normalise_respects_locks(scene):
    """
    Normalising scales the unlocked bones around the locked one, and leaves
    locked vertices alone. Only a file from before the Four Rules can have such
    weights.

    """
    skin, (first, second) = build(scene)
    skin.set_bone_locked(bone=first, locked=True)
    skin.set_vertices_locked(vertices=[0, 50], locked=True)
    data = skin.serialise()
    data["layers"][0]["weights"] = [[0.25, 0.25]] * 4
    skin.deserialise(data)

    skin.normalise()

    assert np.allclose(skin.weights_array(), [[0.25, 0.25]] + [[0.25, 0.75]] * 3)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("uses_bone", [True, False])
def test_deleting_a_locked_bone(scene, stack, uses_bone):
    """
    A deleted bone loses its lock, whether or not the skin uses it. Its weight
    has to go somewhere, so locked vertices are normalised but stay locked.

    Args:
        scene: The scene.
        stack: The undo stack.
        uses_bone: Whether the skin uses the bone which is deleted.

    """
    skin, (first, second) = build(scene)
    bone = first if uses_bone else add_bone_to_scene(scene)
    with skinned_alive.undo_suspended():
        skin.set_bone_locked(bone=bone, locked=True)
        skin.set_vertices_locked(vertices=[0], locked=True)

    bone.delete()

    assert skin.locked_bones() == []
    assert skin.locked_vertices().tolist() == [0]
    assert np.allclose(skin.weights_array().sum(axis=1), 1.0)

    stack.undo()
    assert skin.locked_bones() == [bone]
    assert np.allclose(skin.weights_array(), 0.5)


# ----------------------------------------------------------------------------------------------------------------------
def test_prune_unused_bones(scene, stack):
    """
    Only bones with no weight on any layer are removed, as one undo step.

    """
    skin, (first, second) = build(scene, weights=[[1.0, 0.0]] * 4)
    jaw, spare = add_bone_to_scene(scene), add_bone_to_scene(scene)
    with skinned_alive.undo_suspended():
        skin.add_bone(bone=jaw)
        skin.add_bone(bone=spare)
        skin.add_layer("fix", "override")
        skin.set_weight(vertex_id=0, bone=jaw, weight=1.0, layer_name="fix")
    before = skin.serialise()

    assert skin.prune_unused_bones() == [second, spare]
    assert skin.bones() == [first, jaw]
    assert skin.weights(layer_name="fix")[0] == [0.0, 1.0]

    stack.undo()
    assert skin.serialise() == before


# ----------------------------------------------------------------------------------------------------------------------
def test_rename_layer(scene, stack):
    """
    A renamed layer keeps its weights, stays active and can be found by its new
    name, along with its alpha. A name which cannot be used raises.

    """
    skin, bones = build(scene)
    with skinned_alive.undo_suspended():
        skin.add_layer("fix", "override")
        skin.add_layer("other", "override")
        skin.set_active_layer("fix")
    alpha = skin.parameter("layer.fix.alpha")

    skin.rename_layer("fix", "elbow")
    assert skin.layers() == ["base", "elbow", "other"]
    assert skin.active_layer() == "elbow"
    assert skin.parameter("layer.elbow.alpha") is alpha
    assert not skin.has_parameter("layer.fix.alpha")

    stack.undo()
    assert skin.layers() == ["base", "fix", "other"]
    assert skin.active_layer() == "fix"
    assert skin.parameter("layer.fix.alpha") is alpha

    for layer_name, new_name in [("fix", "other"), ("fix", ""), ("base", "elbow")]:
        with pytest.raises(ValueError):
            skin.rename_layer(layer_name, new_name)


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_are_saved(tmp_path, stack):
    """
    The locks and the active layer are the same after saving and opening.

    Args:
        tmp_path: A temporary folder.
        stack: The undo stack.

    """
    app = skinned_alive.App()
    skin, bones = build(app.scene())
    jaw = add_bone_to_scene(app.scene())
    skin.set_bone_locked(bone=jaw, locked=True)
    skin.set_vertices_locked(vertices=[3, 1], locked=True)
    saved = skin.serialise()

    path = tmp_path / "locks.sa"
    assert app.save(path)
    assert app.open(path)

    opened = app.scene().find_item(skin.item().guid()).trait("skin")
    assert opened is not skin
    assert opened.serialise() == saved
    assert [bone.guid() for bone in opened.locked_bones()] == [jaw.guid()]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_locked_bone_which_is_missing(scene):
    """
    A locked bone which is not in the scene only loses its lock.

    """
    skin, bones = build(scene)
    data = skin.serialise()

    fresh, _ = build(scene)
    data["locked_bones"] = ["not-a-bone"]
    messages = fresh.deserialise(data)
    assert len(messages) == 1 and "not-a-bone" in messages[0]
