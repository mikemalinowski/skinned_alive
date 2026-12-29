"""
Renaming transform layers, on one transform and on every transform through the
transform stack. Renaming skin layers is tested in test_skin_locks.py.
"""
import pytest

import skinned_alive
from skinned_alive.testing import check_undo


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
def build(scene):
    """
    Adds a transform stack with the layers "pose" and "fix", and two bones, one
    below the other, which are moved on "pose". Nothing is recorded.

    Args:
        scene: The scene.

    Returns:
        The stack item, and the two bones.

    """
    with skinned_alive.undo_suspended():
        layers = scene.add_item("transform_stack")
        layers.add_layer("pose")
        layers.add_layer("fix")
        layers.set_layer_alpha("pose", 0.5)
        layers.set_active_layer("pose")

        upper, lower = scene.add_item("bone"), scene.add_item("bone")
        upper.add_child(lower)
        for bone in (upper, lower):
            bone.set_position([2.0, 0.0, 0.0], layer_name="pose")
    return layers, upper, lower


# ----------------------------------------------------------------------------------------------------------------------
def test_renaming_on_one_transform(stack):
    """
    The layer keeps its values, place and connections and stays active, its
    parameters move to the new name, and nothing in the world moves.

    """
    scene = skinned_alive.Scene()
    with skinned_alive.undo_suspended():
        bone = scene.add_item("bone")
        bone.add_layer("pose")
        bone.add_layer("fix")
        bone.set_position([1.0, 2.0, 3.0], layer_name="pose")
        bone.set_active_layer("pose")
    trait = bone.trait("transform")
    position = trait.parameter("layer.pose.position")
    moves = []

    def on_world_changed(*args):
        """
        Counts the times the bone moved.

        Args:
            *args: Not used.

        """
        moves.append(args)

    trait.world_changed.connect(on_world_changed)

    assert check_undo(lambda: bone.rename_layer("pose", "arm"), bone) == 1
    assert bone.layers() == ["base", "arm", "fix"]
    assert bone.active_layer() == "arm"
    assert list(bone.get_position("arm")) == [1.0, 2.0, 3.0]
    assert trait.parameter("layer.arm.position") is position
    assert not [
        label
        for label in trait.parameter_labels()
        if label.startswith("layer.pose.")
    ]
    assert moves == []


# ----------------------------------------------------------------------------------------------------------------------
def test_renaming_on_the_stack(stack):
    """
    Every transform follows, in one step, and undo puts back both the names
    and the alpha parameter.

    """
    scene = skinned_alive.Scene()
    layers, upper, lower = build(scene)
    alpha = layers.trait("transform_stack").parameter("layer.pose.alpha")
    before = lower.world_matrix()

    assert check_undo(lambda: layers.rename_layer("pose", "arm"), layers, upper, lower) == 1
    assert layers.layers() == ["arm", "fix"]
    assert layers.active_layer() == "arm"
    assert layers.trait("transform_stack").parameter("layer.arm.alpha") is alpha
    assert not layers.trait("transform_stack").has_parameter("layer.pose.alpha")
    for bone in (upper, lower):
        assert bone.layers() == ["base", "arm", "fix"]
        assert bone.active_layer() == "arm"
    assert lower.world_matrix() == before

    # -- The stack still drives the alpha of the layer
    layers.set_layer_alpha("arm", 0.25)
    assert upper.get_layer_alpha("arm") == 0.25

    # -- A transform which joins later has the new name
    assert scene.add_item("bone").layers() == ["base", "arm", "fix"]

    skinned_alive.undo()
    skinned_alive.undo()
    skinned_alive.undo()
    assert layers.layers() == ["pose", "fix"]
    assert upper.layers() == ["base", "pose", "fix"]
    assert layers.trait("transform_stack").parameter("layer.pose.alpha") is alpha
    assert not layers.trait("transform_stack").has_parameter("layer.arm.alpha")
    layers.set_layer_alpha("pose", 0.75)
    assert upper.get_layer_alpha("pose") == 0.75


# ----------------------------------------------------------------------------------------------------------------------
def test_a_layer_which_is_not_active(stack):
    """
    Renaming another layer leaves the active one as it is.

    """
    layers, upper, lower = build(skinned_alive.Scene())
    layers.rename_layer("fix", "tidy")
    assert layers.layers() == ["pose", "tidy"]
    assert layers.active_layer() == upper.active_layer() == "pose"


# ----------------------------------------------------------------------------------------------------------------------
def test_names_which_cannot_be_used(stack):
    """
    A bad name raises and changes nothing, on any transform. This includes a
    name which only one transform uses, for a layer of its own.

    """
    layers, upper, lower = build(skinned_alive.Scene())
    with skinned_alive.undo_suspended():
        lower.add_layer("own")

    for new_name in ("", "base", "fix", "own"):
        with pytest.raises(ValueError):
            layers.rename_layer("pose", new_name)
    with pytest.raises(KeyError):
        layers.rename_layer("missing", "arm")

    for layer_name, new_name in (("base", "arm"), ("pose", ""), ("pose", "fix"), ("pose", "base")):
        with pytest.raises(ValueError):
            lower.rename_layer(layer_name, new_name)

    # -- The name it already has is fine
    layers.rename_layer("pose", "pose")

    assert layers.layers() == ["pose", "fix"]
    assert upper.layers() == ["base", "pose", "fix"]
    assert lower.layers() == ["base", "pose", "fix", "own"]
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_a_renamed_layer_is_saved(app, tmp_path):
    """
    The new name and everything on the layer are the same once opened, and the
    stack still drives it.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    layers, upper, lower = build(app.scene())
    layers.rename_layer("pose", "arm")
    saved = lower.trait("transform").serialise()
    path = tmp_path / "layers.sa"
    assert app.save(path)
    assert app.open(path)

    opened_layers, opened_lower = (
        app.scene().find_item(item.guid())
        for item in (layers, lower)
    )
    assert opened_lower.trait("transform").serialise() == saved
    assert opened_layers.layers() == ["arm", "fix"]
    assert opened_layers.active_layer() == "arm"
    opened_layers.set_layer_alpha("arm", 0.1)
    assert opened_lower.get_layer_alpha("arm") == pytest.approx(0.1)
