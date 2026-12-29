"""
Writing whole rows of weights, and being told which vertices were held back.
"""
import numpy as np
import pytest

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack, check_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def skin(app):
    """
    Gives a skin of three bones on a square, where each vertex is all on the
    first bone.

    Args:
        app: The app.

    Returns:
        The skin trait.

    """
    scene = app.scene()
    with skinned_alive.undo_suspended():
        mesh = scene.add_item("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
        item = scene.add_item("skin")
        add_to_stack(mesh=mesh, deformer=item)
        for _ in range(3):
            item.add_bone(scene.add_item("bone"))
        item.set_weights([[1, 0, 0]] * 4)
    return item.trait("skin")


# ----------------------------------------------------------------------------------------------------------------------
def test_nothing_is_held_back(skin):
    """
    A row which can be had in full is, and other bones are emptied.

    """
    library = skinned_alive.library("skinning")
    bones = skin.bones()

    def write():
        """
        Writes two rows with only two of the bones.

        """
        held = library.write_rows(skin=skin, vertices=[1, 2], bones=bones[1:], rows=[[0.3, 0.7], [1.0, 0.0]])
        assert held.tolist() == []

    assert check_undo(write, skin.item()) == 1
    assert np.allclose(skin.weights_array(), [[1, 0, 0], [0, 0.3, 0.7], [0, 1, 0], [1, 0, 0]])


# ----------------------------------------------------------------------------------------------------------------------
def test_an_empty_override_layer_gets_the_whole_row(skin):
    """
    A layer with no weights gets just what is written, where setting one bone of
    it would give that bone everything.

    """
    skin.add_layer("fix", "override")
    skin.set_active_layer("fix")
    bones = skin.bones()
    assert skin.edit_weights([0], [bones[1]], [[0.3]]).tolist() == [0]
    assert np.allclose(skin.weights_array("fix")[0], [0, 1, 0])

    skinned_alive.library("skinning").write_rows(skin=skin, vertices=[1], bones=bones[:2], rows=[[0.7, 0.3]])
    assert np.allclose(skin.weights_array("fix")[1], [0.7, 0.3, 0])


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_and_the_limit_hold_vertices_back(skin, app):
    """
    Those which are locked, or lose a weight to the limit, are given. One which
    is locked at what was asked for is not.

    """
    library = skinned_alive.library("skinning")
    bones = skin.bones()
    skin.set_vertices_locked([0, 3], True)
    rows = [[0, 1, 0], [0, 1, 0], [0.2, 0.3, 0.5], [1, 0, 0]]
    assert library.write_rows(skin, [0, 1, 2, 3], bones, rows).tolist() == [0]

    preferences.set_preference("skin.influences.max", 2)
    assert library.write_rows(skin, [1, 2], bones, [[0.2, 0.3, 0.5], [0, 0, 1]]).tolist() == [1]
    assert np.count_nonzero(skin.weights_array()[1]) == 2


# ----------------------------------------------------------------------------------------------------------------------
def test_a_new_bone_joins_only_with_weight(skin, app):
    """
    Bones the skin does not use are added when a row has weight for them.

    """
    library = skinned_alive.library("skinning")
    used, unused = app.scene().add_item("bone"), app.scene().add_item("bone")
    assert not len(library.write_rows(skin, [0], [used, unused], [[1.0, 0.0]]))
    assert used in skin.bones() and unused not in skin.bones()

    bones, rows = library.resolved_rows(skin, [0, 1])
    assert rows[0, bones.index(used)] == 1.0 and rows[1, 0] == 1.0
