"""
Finding items in a scene by their traits.
"""
import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
def test_all_with_trait_gives_only_items_with_that_trait():
    """
    Checks all_with_trait gives only the items with that trait, in the order
    they were added.

    """
    scene = skinned_alive.Scene()
    with skinned_alive.undo_suspended():
        bone = scene.add_item("bone")
        mesh = scene.add_item("mesh")
        second_bone = scene.add_item("bone")

    assert scene.all_with_trait("bone") == [bone, second_bone]
    assert scene.all_with_trait("mesh") == [mesh]
    assert scene.all_with_trait("skin") == []

    # -- A trait every one of them has gives them all, in the order added
    assert scene.all_with_trait("hierarchical") == [bone, mesh, second_bone]
    skinned_alive.undo_stack().clear()
