"""
Tests for what happens to the transform of an item when its parent changes.
"""
import logging

import numpy as np
import pytest

import skinned_alive
from skinned_alive.testing import check_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def items(app):
    """
    Gives a left and a right bone, which are placed differently, and a child of
    the left one, as {name: item}.

    """
    scene = app.scene()
    items = {
        name: scene.add_item("bone")
        for name in ("left", "right", "child")
    }
    items["left"].set_position([1.0, 2.0, 3.0])
    items["left"].set_euler_rotation([10.0, 20.0, 30.0])
    items["right"].set_position([-4.0, 0.5, 2.0])
    items["right"].set_euler_rotation([0.0, 90.0, -45.0])
    items["right"].set_scale([2.0, 2.0, 2.0])

    items["left"].add_child(items["child"])
    items["child"].set_position([0.0, 1.0, 0.0])
    items["child"].set_euler_rotation([5.0, 0.0, 60.0])
    skinned_alive.undo_stack().clear()
    return items


# ----------------------------------------------------------------------------------------------------------------------
def world(item):
    """
    Gives the world matrix of an item.

    Args:
        item: The item.

    Returns:
        The matrix, as a numpy array.

    """
    return np.array(item.world_matrix().raw())


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("parent", ["right", None])
def test_an_item_stays_where_it_is(items, parent):
    """
    By default an item does not move, nor does what is below it, and undo puts
    everything back in one step.

    """
    child = items["child"]
    below = child.scene().add_item("bone")
    child.add_child(below)
    below.set_position([0.0, 2.0, 0.0])
    before = world(child), world(below)

    skinned_alive.undo_stack().clear()
    parent = items.get(parent)
    assert check_undo(lambda: child.set_parent(parent), child, items["left"], items["right"]) == 1
    assert child.parent() is parent
    np.testing.assert_allclose(world(child), before[0], atol=1e-9)
    np.testing.assert_allclose(world(below), before[1], atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_an_item_can_move_with_its_parent(items):
    """
    Without retaining it, the values of the item are left alone.

    """
    child = items["child"]
    local = child.local_matrix()
    child.set_parent(items["right"], retain_worldspace_transform=False)
    assert child.local_matrix() == local
    np.testing.assert_allclose(world(child), world(items["right"]) @ local.raw(), atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_adding_and_removing_a_child(items):
    """
    add_child and remove_child leave the values alone, unless asked not to.

    """
    child, right = items["child"], items["right"]
    local, before = child.local_matrix(), world(child)

    right.add_child(child)
    assert child.local_matrix() == local
    right.remove_child(child)
    assert child.local_matrix() == local

    items["left"].add_child(child)
    right.add_child(child, retain_worldspace_transform=True)
    np.testing.assert_allclose(world(child), before, atol=1e-9)
    right.remove_child(child, retain_worldspace_transform=True)
    assert child.parent() is None
    np.testing.assert_allclose(world(child), before, atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_only_the_base_layer_changes(items):
    """
    The other layers are kept, faded ones included, even when one is active.

    """
    child = items["child"]
    child.add_layer("pose")
    child.set_position([3.0, 0.0, 1.0], layer_name="pose")
    child.set_euler_rotation([0.0, 40.0, 0.0], layer_name="pose")
    child.set_layer_alpha("pose", 0.5)
    child.set_active_layer("pose")
    pose, before = child.matrix("pose"), world(child)

    child.set_parent(items["right"])
    np.testing.assert_allclose(world(child), before, atol=1e-9)
    assert child.matrix("pose") == pose
    assert child.active_layer() == "pose"


# ----------------------------------------------------------------------------------------------------------------------
def test_values_are_untouched_when_nothing_would_move(items):
    """
    A turn past 180 degrees is not lost when the new parent is in the same place
    as the last, or has no transform.

    """
    child = items["child"]
    child.set_parent(None)
    child.set_euler_rotation([0.0, 0.0, 400.0])
    child.set_parent(child.scene().add_item("hierarchical"))
    child.set_parent(child.scene().add_item("bone"))
    assert child.get_euler_rotation().tolist() == [0.0, 0.0, 400.0]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_driven_value_is_left_to_its_driver(items):
    """
    Setting a driven value is an error, so it is left out and the rest is kept.

    """
    child = items["child"]
    driver = child.scene().add_item("bone")
    driver.trait("transform").parameter("rotation").connect(child.trait("transform").parameter("rotation"))
    before = world(child)

    child.set_parent(items["right"])
    np.testing.assert_allclose(world(child)[:3, 3], before[:3, 3], atol=1e-9)
    assert child.get_euler_rotation() == driver.get_euler_rotation()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_parent_with_no_size(items, caplog):
    """
    Nothing can be retained under a zero scale. The parent still changes, and
    the log says that the item moves.

    """
    child, right = items["child"], items["right"]
    right.set_scale([0.0, 1.0, 1.0])
    local = child.local_matrix()
    with caplog.at_level(logging.WARNING):
        child.set_parent(right)
    assert child.parent() is right
    assert child.local_matrix() == local
    assert "zero scale" in caplog.text


# ----------------------------------------------------------------------------------------------------------------------
def test_an_uneven_scale_keeps_the_position(items):
    """
    The shape would need shear, which a layer does not have, but the position is
    exact.

    """
    child, right = items["child"], items["right"]
    right.set_scale([1.0, 3.0, 0.5])
    before = world(child)
    child.set_parent(right)
    np.testing.assert_allclose(world(child)[:3, 3], before[:3, 3], atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_saved_item_is_loaded_where_it_was(items):
    """
    Loading links the items without changing their values, whichever of them
    is read first.

    """
    child = items["child"]
    local, before = child.local_matrix(), world(child)
    trait = child.trait("hierarchical")
    data = trait.serialise()
    parent_data = items["left"].trait("hierarchical").serialise()

    for load in (
        lambda: trait.deserialise(data),
        lambda: items["left"].trait("hierarchical").deserialise(parent_data),
    ):
        child.set_parent(None, retain_worldspace_transform=False)
        load()
        assert child.parent() is items["left"]
        assert child.local_matrix() == local
        np.testing.assert_allclose(world(child), before, atol=1e-9)
