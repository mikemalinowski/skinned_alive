"""
The Skin Trait's Four Rules: locks, redistribution, the influence limit and
normalisation, whichever way the weights of a skin are changed.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive import preferences
from skinned_alive.extensions.traits.plugins.skin.four_rules import weights_following_four_rules
from skinned_alive.testing import add_to_stack, check_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene():
    """
    Gives a scene, with an empty undo stack before and after the test.

    """
    skinned_alive.undo_stack().clear()
    yield skinned_alive.Scene()
    skinned_alive.undo_stack().clear()


# ----------------------------------------------------------------------------------------------------------------------
def build(scene, weights):
    """
    Adds a square mesh and a skin with a bone for each column of the weights.
    Nothing is recorded.

    Args:
        scene: The scene.
        weights: The weights of each vertex.

    Returns:
        The skin trait and a list of its bones.

    """
    weights = np.asarray(weights, dtype=np.float32)
    with skinned_alive.undo_suspended():
        mesh = scene.add_item("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
        item = scene.add_item("skin")
        add_to_stack(mesh=mesh, deformer=item)
        bones = [
            scene.add_item("bone")
            for _ in range(weights.shape[1])
        ]
        skin = item.trait("skin")
        for bone in bones:
            skin.add_bone(bone=bone)
        skin.set_weights_array(weights=weights)
    return skin, bones


# ----------------------------------------------------------------------------------------------------------------------
def edited(current, columns, values, locked=(), limit=8, sums_to_one=True):
    """
    Works out one vertex.

    Args:
        current: The weights of the vertex.
        columns: The columns being set.
        values: Their new values.
        locked: The locked columns.
        limit: The influence limit.
        sums_to_one: Whether the vertex must add up to one.

    Returns:
        The new weights as a list.

    """
    columns_of = np.arange(len(current))
    new_values = np.zeros((1, len(current)), dtype=np.float32)
    new_values[0, columns] = values
    return weights_following_four_rules(
        current=np.array([current], dtype=np.float32),
        values=new_values,
        is_set=np.isin(columns_of, columns)[np.newaxis, :],
        locked=np.isin(columns_of, locked)[np.newaxis, :],
        influence_limit=limit,
        sums_to_one=sums_to_one,
    )[0].tolist()


# -- The sums
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("current, columns, values, locked, expected", [
    # -- Worked examples of the rules
    ([0.5, 0.3, 0.2], [0], [0.8], [], [0.8, 0.12, 0.08]),
    ([0.5, 0.3, 0.2], [0], [0.8], [1], [0.7, 0.3, 0.0]),
    ([1.0, 0.0, 0.0], [0], [0.4], [], [1.0, 0.0, 0.0]),
    ([0.0, 0.0, 0.0], [0], [0.3], [], [1.0, 0.0, 0.0]),
    # -- The others share what is left, in proportion
    ([0.5, 0.3, 0.2], [0], [0.0], [], [0.0, 0.6, 0.4]),
    ([0.0, 0.6, 0.4], [0], [0.5], [], [0.5, 0.3, 0.2]),
    # -- A locked column keeps its weight, whether or not it is being set
    ([0.5, 0.3, 0.2], [0], [0.1], [1], [0.1, 0.3, 0.6]),
    ([0.5, 0.3, 0.2], [0, 1], [0.1, 0.9], [1], [0.1, 0.3, 0.6]),
    # -- What is set can only have what the locked columns leave
    ([0.2, 0.6, 0.2], [0], [1.0], [1], [0.4, 0.6, 0.0]),
    ([0.0, 1.0, 0.0], [0], [1.0], [1], [0.0, 1.0, 0.0]),
    # -- Too much is scaled down
    ([1.0, 0.0, 0.0], [1, 2], [1.0, 1.0], [], [0.0, 0.5, 0.5]),
    # -- With nothing to give the rest to, the vertex stays as it was
    ([1.0, 0.0, 0.0], [0], [0.0], [], [1.0, 0.0, 0.0]),
    ([0.0, 0.0, 0.0], [0], [0.0], [], [0.0, 0.0, 0.0]),
    # -- A weight which is only rounding does not take what is left
    ([1.0, 1e-9, 0.0], [0], [0.4], [], [1.0, 0.0, 0.0]),
])
def test_redistribution(current, columns, values, locked, expected):
    """
    Checks how the weights of a vertex are shared around an edit.

    Args:
        current: The weights before.
        columns: The columns being set.
        values: Their new values.
        locked: The locked columns.
        expected: The weights after.

    """
    assert edited(current, columns, values, locked) == pytest.approx(expected, abs=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("current, columns, values, locked, limit, expected", [
    # -- With nothing set, the smallest is shared in proportion
    ([0.5, 0.3, 0.2], [], [], [], 2, [0.625, 0.375, 0.0]),
    # -- What was set stays as it was asked for, and the others take the rest
    ([0.5, 0.3, 0.2, 0.0], [3], [0.4], [], 3, [0.375, 0.225, 0.0, 0.4]),
    # -- A new weight which is the smallest is the one which goes
    ([0.6, 0.4, 0.0], [2], [0.1], [], 2, [0.6, 0.4, 0.0]),
    # -- A locked weight is never dropped, however small it is
    ([0.5, 0.1, 0.4], [], [], [1], 2, [0.9, 0.1, 0.0]),
    # -- Only locked weights could be dropped, so it stays over the limit
    ([0.4, 0.3, 0.3], [], [], [0, 1, 2], 2, [0.4, 0.3, 0.3]),
    # -- One unlocked weight has to stay for the vertex to add up to one
    ([0.4, 0.3, 0.2, 0.1], [], [], [0, 1], 2, [0.4, 0.3, 0.3, 0.0]),
])
def test_influence_limit(current, columns, values, locked, limit, expected):
    """
    Checks which weights go when a vertex is over the limit, and where.

    Args:
        current: The weights before.
        columns: The columns being set.
        values: Their new values.
        locked: The locked columns.
        limit: The influence limit.
        expected: The weights after.

    """
    assert edited(current, columns, values, locked, limit) == pytest.approx(expected, abs=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("current, columns, values, limit, expected", [
    ([0.0, 0.0], [0], [0.3], 8, [0.3, 0.0]),
    ([0.2, 0.3], [0], [0.4], 8, [0.4, 0.3]),
    ([0.2, 0.5], [0], [0.8], 8, [0.8, 0.2]),
    ([0.2, 0.5], [0], [0.0], 8, [0.0, 0.5]),
    # -- One bone too many is refused
    ([0.2, 0.0], [1], [0.3], 1, [0.2, 0.0]),
])
def test_a_layer_whose_total_means_something(current, columns, values, limit, expected):
    """
    The others are left alone unless the vertex would go over one, and an edit
    which would go over the limit does nothing.

    Args:
        current: The weights before.
        columns: The columns being set.
        values: Their new values.
        limit: The influence limit.
        expected: The weights after.

    """
    assert edited(current, columns, values, limit=limit, sums_to_one=False) == pytest.approx(expected, abs=1e-6)


# -- Every way of changing weights
# ----------------------------------------------------------------------------------------------------------------------
BONE_COUNT = 7
WAYS = {
    "edit_weights": lambda skin, bones, table: skin.edit_weights([0, 1, 2, 3], bones[1:3], table[:, 1:3]),
    "set_weights": lambda skin, bones, table: skin.set_weights(table.tolist()),
    "set_weights_array": lambda skin, bones, table: skin.set_weights_array(table),
    "set_vertex_weights": lambda skin, bones, table: skin.set_vertex_weights(1, table[1]),
    "set_bone_weights": lambda skin, bones, table: skin.set_bone_weights(bones[2], table[:, 2]),
    "set_weight": lambda skin, bones, table: skin.set_weight(2, bones[0], table[2, 0]),
    "normalise": lambda skin, bones, table: skin.normalise(),
}


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("way", WAYS)
def test_every_way_of_changing_weights(scene, way):
    """
    Whatever is asked for and whatever is locked, the locked weights are the same
    to the last bit, every vertex adds up to one, and a vertex is only over the
    limit when its locked weights are in the way.

    Args:
        scene: The scene.
        way: The method to change the weights with.

    """
    random = np.random.default_rng(12)
    for _ in range(40):
        preferences.set_preference("skin.influences.max", BONE_COUNT)
        skin, bones = build(scene, random.random((4, BONE_COUNT)) ** 3)

        locked = random.random((4, BONE_COUNT)) < 0.25
        for column, bone in enumerate(bones):
            skin.set_cells_locked(np.flatnonzero(locked[:, column]), bone, True)
        skin.set_bone_locked(bones[1], random.random() < 0.3)
        skin.set_vertices_locked([3], random.random() < 0.3)
        locked = skin.locked_weights_for(vertices=[0, 1, 2, 3], bones=bones)

        limit = int(random.integers(1, BONE_COUNT))
        preferences.set_preference("skin.influences.max", limit)
        before = skin.weights_array()
        WAYS[way](skin, bones, random.random((4, BONE_COUNT)) * (random.random((4, BONE_COUNT)) < 0.7))
        after = skin.weights_array()

        assert np.array_equal(after[locked], before[locked])
        assert (after >= 0.0).all()
        assert np.allclose(after.sum(axis=1), 1.0, atol=1e-5)

        # -- Vertices which were not edited are as they were, over the limit or not
        changed = (after != before).any(axis=1)
        locked_counts = ((after > 0.0) & locked).sum(axis=1)
        over = (after > 0.0).sum(axis=1) > np.maximum(limit, locked_counts + 1)
        assert not (over & changed).any()
        assert set(np.flatnonzero(over)) <= set(skin.vertices_over_influence_limit())


# ----------------------------------------------------------------------------------------------------------------------
def test_rows_which_follow_the_rules_are_kept_exactly(scene):
    """
    Giving a skin the weights it has records nothing, so a tool can preview an
    edit, put the weights back and then commit it.

    """
    skin, bones = build(scene, np.random.default_rng(3).random((4, 5)))
    weights = skin.weights_array()

    skin.set_weights_array(weights)
    skin.normalise()
    assert np.array_equal(skin.weights_array(), weights)
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_weights_over_one_keep_their_proportions(scene):
    """
    A table which was never normalised, as an importer may have, is scaled down
    rather than cut off at one.

    """
    skin, bones = build(scene, [[3.0, 1.0], [0.25, 0.25], [0.0, 0.0], [1.0, 0.0]])
    assert np.allclose(skin.weights_array(), [[0.75, 0.25], [0.5, 0.5], [0.0, 0.0], [1.0, 0.0]])


# ----------------------------------------------------------------------------------------------------------------------
def test_the_limit_is_a_preference(scene):
    """
    It is four to begin with. Lowering it changes nothing until the weights are
    edited, but the vertices over it are flagged at once.

    """
    skin, bones = build(scene, [[0.5, 0.3, 0.2], [0.6, 0.4, 0.0], [0.5, 0.3, 0.2], [1.0, 0.0, 0.0]])
    assert skin.influence_limit() == 4
    assert skin.vertices_over_influence_limit().tolist() == []

    preferences.set_preference("skin.influences.max", 2)
    assert skin.vertices_over_influence_limit().tolist() == [0, 2]
    assert skin.vertices_over_influence_limit(resolved=True).tolist() == [0, 2]

    skin.set_vertices_locked([2], True)
    skinned_alive.undo_stack().clear()
    assert check_undo(skin.normalise, skin.item()) == 1
    assert np.allclose(skin.weights_array()[[0, 2]], [[0.625, 0.375, 0.0], [0.5, 0.3, 0.2]])
    assert skin.vertices_over_influence_limit().tolist() == [2]


# -- Locked cells
# ----------------------------------------------------------------------------------------------------------------------
def test_locked_cells(scene):
    """
    A locked cell only holds one bone on one vertex, can be of a bone the skin
    does not use yet, and is undone and saved.

    """
    skin, (first, second, third) = build(scene, [[0.5, 0.3, 0.2]] * 4)
    with skinned_alive.undo_suspended():
        jaw = scene.add_item("bone")

    assert check_undo(lambda: skin.set_cells_locked([2, 0], second, True), skin.item()) == 1
    assert skin.locked_cells(second).tolist() == [0, 2]
    skin.set_cells_locked([1], jaw, True)

    skin.edit_weights([0, 1], [first], [[0.8], [0.8]])
    assert np.allclose(skin.weights_array()[:2], [[0.7, 0.3, 0.0], [0.8, 0.12, 0.08]])

    skin.edit_weights([1], [jaw], [[1.0]])
    assert jaw not in skin.bones()

    saved = skin.serialise()
    fresh, _ = build(scene, [[1.0]] * 4)
    assert fresh.deserialise(saved) == []
    assert fresh.serialise() == saved
    assert fresh.locked_cells(jaw).tolist() == [1]


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_bone_follows_the_rules(scene):
    """
    Its weight goes to the unlocked weights. Only a vertex with none left has its
    locked ones scaled. The locked cells of the bone go with it.

    """
    skin, (first, second, third) = build(scene, [[0.5, 0.3, 0.2], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [1.0, 0.0, 0.0]])
    skin.add_layer("over", "override")
    skin.set_weights_array([[0.5, 0.25, 0.25]] * 4, layer_name="over")
    skin.set_bone_locked(second, True)
    skin.set_cells_locked([0], first, True)
    before = skin.serialise()
    skinned_alive.undo_stack().clear()

    first.delete()
    assert np.allclose(skin.weights_array("base"), [[0.3, 0.7], [1.0, 0.0], [0.5, 0.5], [0.0, 0.0]])
    assert np.allclose(skin.weights_array("over"), [[0.25, 0.75]] * 4)
    assert not len(skin.locked_cells(first))

    skinned_alive.undo()
    assert skin.serialise() == before


# -- What is not an edit
# ----------------------------------------------------------------------------------------------------------------------
def test_restoring_a_snapshot(scene):
    """
    The weights are put back exactly, for some vertices or all of them, even
    where there were none. Once the bones have changed it cannot be used.

    """
    skin, (first, second) = build(scene, [[0.3, 0.7], [0.0, 0.0], [1.0, 0.0], [0.5, 0.5]])
    before = skin.weights_array()
    snapshot = skin.weights_snapshot()

    skin.set_weights_array([[0.0, 1.0]] * 4)
    skin.restore_weights(snapshot, vertices=[1])
    assert skin.weights() == [[0, 1], [0, 0], [0, 1], [0, 1]]
    skin.restore_weights(snapshot)
    assert np.array_equal(skin.weights_array(), before)

    skin.remove_bone(second)
    with pytest.raises(ValueError):
        skin.restore_weights(snapshot)


# ----------------------------------------------------------------------------------------------------------------------
def test_opening_an_older_file(scene):
    """
    A file from before the rules has no locked cells, and may have vertices which
    do not add up to one. Those are normalised, unless something on them is
    locked.

    """
    skin, bones = build(scene, [[0.5, 0.5]] * 4)
    data = skin.serialise()
    del data["locked_cells"]
    data["layers"][0]["weights"] = [[0.25, 0.25], [0.25, 0.25], [2.0, 0.0], [0.0, 0.0]]
    data["locked_vertices"] = [1]

    assert skin.deserialise(data) == []
    assert skin.weights() == [[0.5, 0.5], [0.25, 0.25], [1.0, 0.0], [0.0, 0.0]]
