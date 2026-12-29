"""
Match, Aim, Mirror Transforms and Align Axis, and the transforms library they share.
"""
import numpy as np
import pytest
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.lib import transformation
from skinned_alive.testing import add_to_stack, check_undo
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    Builds bones and plain transforms, and notes what the tools say.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Starts with an empty scene.

        Args:
            app: The app.

        """
        self.app = app
        self.scene = app.scene()
        self.messages = []
        app.message_sent.connect(self.messages.append)

    # ------------------------------------------------------------------------------------------------------------------
    def add(self, name, position=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), parent=None, kind="bone"):
        """
        Adds an item.

        Args:
            name: Its name.
            position: Its position, relative to the parent.
            rotation: Its rotation.
            scale: Its scale.
            parent: Its parent.
            kind: The trait it has.

        Returns:
            The item.

        """
        with skinned_alive.undo_suspended():
            item = self.scene.add_item(kind)
            item.set_name(name)
            if parent is not None:
                item.set_parent(parent, retain_worldspace_transform=False)
            item.set_position(position)
            item.set_euler_rotation(rotation)
            item.set_scale(scale)
        return item

    # ------------------------------------------------------------------------------------------------------------------
    def choose(self, name, value):
        """
        Stores a setting.

        Args:
            name: The preference without the start which hides it.
            value: The value.

        """
        preferences.set_preference(preference_id=f"internal.{name}", value=value)

    # ------------------------------------------------------------------------------------------------------------------
    def select(self, *items):
        """
        Selects items.

        Args:
            *items: The items, the last being the active one.

        """
        self.app.selection().select_items(list(items))

    # ------------------------------------------------------------------------------------------------------------------
    def said(self, kind):
        """
        Gives the last thing said, which must be of a kind.

        Args:
            kind: The kind.

        Returns:
            The text.

        """
        assert self.messages[-1].kind is kind, self.messages[-1]
        return self.messages[-1].text


# ----------------------------------------------------------------------------------------------------------------------
def world(item):
    """
    Gives where an item shows.

    Args:
        item: The item.

    Returns:
        The 4x4 matrix.

    """
    return item.trait("transform").world_matrix().raw().copy()


# ----------------------------------------------------------------------------------------------------------------------
def rest(item):
    """
    Gives where an item is at rest.

    Args:
        item: The item.

    Returns:
        The 4x4 matrix.

    """
    return item.trait("transform").base_world_matrix().raw().copy()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(app):
    """
    Gives the scene.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return Scene(app=app)


# -- Match
# ----------------------------------------------------------------------------------------------------------------------
def test_match_everything_under_different_parents(scene):
    """
    With all three on the world matrices are equal, in one step, and the target is left
    out when it is selected.

    """
    first = scene.add("first", (1, 2, 3), (10, 40, 0), (2, 2, 2))
    second = scene.add("second", (-4, 0, 1), (0, 0, 70))
    target = scene.add("target", (0, 5, 0), (20, 30, 40), (1, 2, 3), parent=first)
    moved = scene.add("moved", (3, 0, 0), (5, 5, 5), parent=second)
    tool = scene.app.tool("match")
    scene.choose("match.scale", True)
    scene.select(target)
    tool.set_target()
    scene.select(moved, target)
    skinned_alive.undo_stack().clear()
    assert check_undo(tool.match, first, second) == 1
    np.testing.assert_allclose(world(moved), world(target), atol=1e-9)
    assert scene.said(KINDS.SUCCESS) == "Matched moved to target"


# ----------------------------------------------------------------------------------------------------------------------
def test_match_only_translate(scene):
    """
    The rotation and the scale stay, and a child which is also selected ends up there
    as well.

    """
    target = scene.add("target", (5, 6, 7), (90, 0, 0))
    moved = scene.add("moved", (1, 0, 0), (0, 30, 0), (2, 1, 1))
    child = scene.add("child", (1, 0, 0), parent=moved)
    before = world(moved)
    tool = scene.app.tool("match")
    scene.choose("match.rotate", False)
    scene.select(target)
    tool.set_target()
    scene.select(child, moved)
    tool.match()
    np.testing.assert_allclose(world(moved)[:3, :3], before[:3, :3], atol=1e-9)
    for item in (moved, child):
        np.testing.assert_allclose(world(item)[:3, 3], [5, 6, 7], atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_match_vertices(scene):
    """
    Several vertices are the middle of their bounds. They have no rotation, so it is
    refused with only that on.

    """
    with skinned_alive.undo_suspended():
        mesh = scene.scene.add_item("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [10, 4, 0]], [[0, 1, 2]])
    moved = scene.add("moved", rotation=(0, 45, 0))
    before = world(moved)
    tool = scene.app.tool("match")
    scene.app.selection().select("vertices", {mesh: [0, 1, 2]})
    tool.set_target()
    scene.select(moved)
    tool.match()
    np.testing.assert_allclose(world(moved)[:3, 3], [5, 2, 0], atol=1e-9)
    np.testing.assert_allclose(world(moved)[:3, :3], before[:3, :3], atol=1e-9)
    scene.choose("match.translate", False)
    tool.match()
    assert "only have a position" in scene.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_match_refuses(scene):
    """
    With no target, everything off, nothing selected, or a target which has gone.

    """
    target, moved = scene.add("target"), scene.add("moved")
    tool = scene.app.tool("match")
    tool.set_target()
    scene.said(KINDS.REFUSAL)
    tool.match()
    assert "set a target" in scene.said(KINDS.REFUSAL)
    scene.select(target)
    tool.set_target()
    tool.match()
    assert "Select what" in scene.said(KINDS.REFUSAL)
    for name in ("translate", "rotate"):
        scene.choose(f"match.{name}", False)
    tool.match()
    assert "Turn on" in scene.said(KINDS.REFUSAL)
    target.delete()
    scene.select(moved)
    tool.match()
    assert "deleted" in scene.said(KINDS.REFUSAL) and tool.target() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_what_can_not_be_moved(scene):
    """
    A muted active layer, a skinned mesh and something driven are named and left alone.
    A layer which is not at full strength is said.

    """
    target = scene.add("target", (4, 0, 0))
    moved, muted, driven = scene.add("moved"), scene.add("muted"), scene.add("driven")
    with skinned_alive.undo_suspended():
        mesh = scene.scene.add_item("mesh")
        mesh.set_name("skinned")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
        add_to_stack(mesh=mesh, deformer=scene.scene.add_item("skin"))
        for item, alpha in ((moved, 0.5), (muted, 0.0)):
            item.add_layer("pose")
            item.set_active_layer("pose")
            item.set_layer_alpha("pose", alpha)
        target.trait("transform").parameter("position").connect(driven.trait("transform").parameter("position"))
    tool = scene.app.tool("match")
    scene.select(target)
    tool.set_target()
    scene.select(moved, muted, driven, mesh)
    tool.match()
    text = scene.said(KINDS.PARTIAL)
    assert text.startswith("Matched moved to target")
    for expected in ("muted can not", "driven can not", "skinned can not", "not at full strength"):
        assert expected in text


# -- Aim
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("aim_axis, up_axis", [("+X", "+Y"), ("-Z", "+X"), ("+Y", "-Z")])
def test_aim(scene, aim_axis, up_axis):
    """
    The axis passes through the target, the up axis is in the plane of the up target, and
    the position and scale are kept. A child aims from where it was.

    Args:
        scene: The scene.
        aim_axis: The axis which points.
        up_axis: The axis which leans.

    """
    transforms = skinned_alive.library("transforms")
    target, up = scene.add("target", (5, 3, -2)), scene.add("up", (0, 9, 4))
    parent = scene.add("parent", (1, 1, 0), (0, 20, 30), (2, 2, 2))
    child = scene.add("child", (1, 0, 0), parent=parent)
    tool = scene.app.tool("aim")
    scene.choose("aim.aim_axis", aim_axis)
    scene.choose("aim.up_axis", up_axis)
    for item, which in ((target, "Aim"), (up, "Up")):
        scene.select(item)
        tool.set_target(which)
    scene.select(child, parent, target)
    before = {
        item: transformation.decompose(world(item))
        for item in (parent, child)
    }
    skinned_alive.undo_stack().clear()
    assert check_undo(tool.aim, parent) == 1

    column, sign = transforms.AXES[aim_axis]
    up_column, up_sign = transforms.AXES[up_axis]
    for item in (parent, child):
        position, rotation, scale = transformation.decompose(world(item))
        np.testing.assert_allclose(position, before[item][0], atol=1e-9)
        np.testing.assert_allclose(scale, before[item][2], atol=1e-9)
        direction = np.array([5, 3, -2]) - before[item][0]
        np.testing.assert_allclose(rotation[:, column] * sign, direction / np.linalg.norm(direction), atol=1e-9)
        to_up = np.array([0, 9, 4]) - before[item][0]
        assert np.dot(np.cross(direction, to_up), rotation[:, up_column]) == pytest.approx(0.0, abs=1e-9)
        assert np.dot(to_up, rotation[:, up_column] * up_sign) > 0.0
        assert np.linalg.det(rotation) == pytest.approx(1.0)


# ----------------------------------------------------------------------------------------------------------------------
def test_aim_straight_up_and_refusals(scene):
    """
    A target directly above is stable, and both axes being on one line is refused.

    """
    target, item = scene.add("target", (0, 5, 0)), scene.add("item")
    tool = scene.app.tool("aim")
    tool.aim()
    assert "set a target" in scene.said(KINDS.REFUSAL)
    scene.select(target)
    tool.set_target("Aim")
    scene.select(item)
    tool.aim()
    np.testing.assert_allclose(world(item)[:3, :3], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-9)
    scene.choose("aim.up_axis", "-X")
    tool.aim()
    assert "the same" in scene.said(KINDS.REFUSAL)
    target.delete()
    tool.aim()
    assert "deleted" in scene.said(KINDS.REFUSAL)


# -- Mirror
# ----------------------------------------------------------------------------------------------------------------------
def test_names(scene):
    """
    A side only counts at a word boundary, and the table can be changed.

    """
    transforms = skinned_alive.library("transforms")
    for name, expected in {
        "hand_l": "hand_r",
        "hand_l_end": "hand_r_end",
        "hand_leg": None,
        "Arm_R": "Arm_L",
        "eye_LF": "eye_RT",
        "L_arm": "R_arm",
        "rig_L_arm": "rig_R_arm",
        "ball_arm": None,
        "spine": None,
        "r_toe_r": "r_toe_l",
    }.items():
        assert transforms.counterpart_name(name) == expected, name
    preferences.set_preference("transforms.names.sides", "Left Right")
    assert transforms.counterpart_name("Left_arm") == "Right_arm"
    assert transforms.counterpart_name("hand_l") is None


# ----------------------------------------------------------------------------------------------------------------------
def arms(scene):
    """
    Adds two arms under parents which do not match, each with a hand.

    Args:
        scene: The scene.

    Returns:
        The left arm and hand, then the right arm and hand.

    """
    root = scene.add("root", (0, 10, 0), (0, 0, 15))
    other = scene.add("other", (3, 0, 2), (0, 50, 0))
    left = scene.add("arm_L", (2, 1, 0), (10, 20, 30), parent=root)
    left_hand = scene.add("hand_L", (3, 0, 0), (0, 40, 5), parent=left)
    right = scene.add("arm_R", (-2, 0, 0), parent=other)
    right_hand = scene.add("hand_R", (3, 0, 0), parent=right)
    return left, left_hand, right, right_hand


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("style", ["behaviour", "orientation"])
def test_mirror_across(scene, style):
    """
    The other side is symmetrical, and mirroring back changes nothing.

    Args:
        scene: The scene.
        style: The style.

    """
    left, left_hand, right, right_hand = arms(scene)
    tool = scene.app.tool("mirror_transforms")
    scene.choose("mirror_transforms.style", style)
    before = [world(left), world(left_hand)]
    scene.select(left_hand, left)
    skinned_alive.undo_stack().clear()
    assert check_undo(tool.mirror_across, right) == 1
    for source, target in ((left, right), (left_hand, right_hand)):
        np.testing.assert_allclose(world(target)[:3, 3], world(source)[:3, 3] * [-1, 1, 1], atol=1e-9)
        assert np.linalg.det(world(target)[:3, :3]) == pytest.approx(1.0)
    scene.select(right, right_hand)
    tool.mirror_across()
    np.testing.assert_allclose([world(left), world(left_hand)], before, atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_behaviour_poses_both_sides_alike(scene):
    """
    After a mirror, turning both by the same values stays symmetrical. With Orientation
    one which is aligned to the world stays so.

    """
    left, left_hand, right, right_hand = arms(scene)
    tool = scene.app.tool("mirror_transforms")
    scene.select(left, left_hand)
    tool.mirror_across()
    turn = np.eye(4)
    turn[:3, :3] = transformation.euler_to_rotation(np.array([25.0, -40.0, 60.0]))
    for item in (left, right):
        skinned_alive.library("transforms").set_world_matrix(item, world(item) @ turn)
    np.testing.assert_allclose(world(right_hand)[:3, 3], world(left_hand)[:3, 3] * [-1, 1, 1], atol=1e-9)

    guide = scene.add("guide_L", (4, 5, 6), kind="transform")
    other = scene.add("guide_R", (0, 0, 0), (20, 0, 0), kind="transform")
    scene.choose("mirror_transforms.style", "orientation")
    scene.select(guide)
    tool.mirror_across()
    np.testing.assert_allclose(world(other)[:3, :3], np.eye(3), atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_in_local_space(scene):
    """
    Under parents which are already mirrored, a pose is copied with the same rotation.

    """
    left, left_hand, right, right_hand = arms(scene)
    tool = scene.app.tool("mirror_transforms")
    scene.select(left, left_hand)
    tool.mirror_across()
    left_hand.set_euler_rotation([10, 20, 30])
    scene.choose("mirror_transforms.space", "local")
    scene.select(left_hand)
    tool.mirror_across()
    np.testing.assert_allclose(right_hand.get_euler_rotation().raw(), [10, 20, 30], atol=1e-9)
    np.testing.assert_allclose(world(right_hand)[:3, 3], world(left_hand)[:3, 3] * [-1, 1, 1], atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_leaves_alone_what_it_must(scene):
    """
    Both sides being selected, and one with no other side, are named. A guide is not
    matched by a bone.

    """
    left, left_hand, right, _ = arms(scene)
    spine = scene.add("spine")
    before = [world(left), world(right)]
    tool = scene.app.tool("mirror_transforms")
    scene.select(left, right)
    tool.mirror_across()
    assert "both sides are selected" in scene.said(KINDS.REFUSAL)
    np.testing.assert_allclose([world(left), world(right)], before)
    scene.select(left_hand, spine)
    tool.mirror_across()
    assert "nothing matches spine" in scene.said(KINDS.PARTIAL)
    guide = scene.add("knee_L", kind="transform")
    scene.add("knee_R")
    scene.select(guide)
    tool.mirror_across()
    assert "nothing matches knee_L" in scene.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_self(scene):
    """
    An item goes to its own mirror image across the chosen plane, on the active layer.

    """
    item = scene.add("item", (1, 2, 3), (0, 30, 0), (2, 1, 1))
    with skinned_alive.undo_suspended():
        item.add_layer("pose")
        item.set_active_layer("pose")
    at_rest = rest(item)
    scene.choose("mirror_transforms.plane", "XY")
    scene.select(item)
    scene.app.tool("mirror_transforms").mirror_self()
    np.testing.assert_allclose(world(item)[:3, 3], [1, 2, -3], atol=1e-9)
    np.testing.assert_allclose(rest(item), at_rest)


# -- Align axis
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def chain(scene):
    """
    Gives the scene with a bent chain, a branch, and a mesh skinned to both.

    Args:
        scene: The scene.

    """
    a = scene.add("a", (0, 0, 0), (0, 30, 0))
    b = scene.add("b", (2, 1, 0), (40, 0, 0), (1, 2, 1), parent=a)
    c = scene.add("c", (1, 0, 3), (0, 0, 80), parent=b)
    branch = scene.add("branch", (0, 2, 0), (5, 6, 7), parent=a)
    scene.bones = [a, b, c, branch]
    with skinned_alive.undo_suspended():
        scene.mesh = scene.scene.add_item("mesh")
        scene.mesh.set_faces([[0, 0, 0], [2, 1, 0], [3, 0, 4], [0, 3, 1]], [[0, 1, 2, 3]])
        item = scene.scene.add_item("skin")
        add_to_stack(mesh=scene.mesh, deformer=item)
        for bone in scene.bones:
            item.add_bone(bone)
        item.set_weights(np.full((4, 4), 0.25))
        scene.skin = item.trait("skin")
    return scene


# ----------------------------------------------------------------------------------------------------------------------
def test_align_axis(chain):
    """
    Joints and the branch stay, each bone points at the next, the end copies its parent,
    and the mesh is the same at rest.

    """
    a, b, c, branch = chain.bones
    before = [
        rest(bone)
        for bone in chain.bones
    ]
    shape = chain.mesh.trait("mesh").get_deformed_data().positions.copy()
    chain.select(c, a, b)
    skinned_alive.undo_stack().clear()
    assert check_undo(chain.app.tool("align_axis").align, a, chain.mesh) == 1
    after = [
        rest(bone)
        for bone in chain.bones
    ]
    np.testing.assert_allclose(np.array(after)[:, :3, 3], np.array(before)[:, :3, 3], atol=1e-9)
    np.testing.assert_allclose(after[3], before[3], atol=1e-9)
    for index in (0, 1):
        direction = after[index + 1][:3, 3] - after[index][:3, 3]
        rotation = transformation.decompose(after[index])[1]
        np.testing.assert_allclose(rotation[:, 0], direction / np.linalg.norm(direction), atol=1e-9)
        assert rotation[1, 1] > 0.0
    np.testing.assert_allclose(transformation.decompose(after[2])[1], transformation.decompose(after[1])[1], atol=1e-9)
    np.testing.assert_allclose(transformation.decompose(after[1])[2], transformation.decompose(before[1])[2])
    np.testing.assert_allclose(chain.mesh.trait("mesh").get_deformed_data().positions, shape, atol=1e-5)
    assert chain.said(KINDS.SUCCESS) == "Aligned c, a, b at rest"


# ----------------------------------------------------------------------------------------------------------------------
def test_align_axis_leaves_other_bones_bound_as_they_were(chain):
    """
    A bone which was not bound at its base pose keeps its own bind matrix, and so does the
    mesh its shape.

    """
    a, b, _, branch = chain.bones
    with skinned_alive.undo_suspended():
        branch.set_position([0, 5, 0])
        a.set_position([1, 0, 0])
    shape = chain.mesh.trait("mesh").get_deformed_data().positions.copy()
    chain.select(a, b)
    chain.app.tool("align_axis").align()
    np.testing.assert_allclose(chain.mesh.trait("mesh").get_deformed_data().positions, shape, atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def test_align_one_and_refusals(chain):
    """
    An end bone on its own takes the axes of the world. Poses are mentioned.

    """
    tool = chain.app.tool("align_axis")
    tool.align()
    assert "Select the bones" in chain.said(KINDS.REFUSAL)
    end = chain.bones[3]
    with skinned_alive.undo_suspended():
        end.add_layer("pose")
        end.set_position([1, 0, 0], layer_name="pose")
    chain.select(end)
    tool.align()
    np.testing.assert_allclose(transformation.decompose(rest(end))[1], np.eye(3), atol=1e-6)
    assert "poses" in chain.said(KINDS.PARTIAL)
    chain.choose("align_axis.up_axis", "-X")
    tool.align()
    assert "the same" in chain.said(KINDS.REFUSAL)


# -- The bind pose
# ----------------------------------------------------------------------------------------------------------------------
def test_entering_the_bind_pose(scene):
    """
    Layers of the scene's stack and of single transforms are muted, in one step, and base
    becomes active.

    """
    transforms = skinned_alive.library("transforms")
    item = scene.add("item")
    with skinned_alive.undo_suspended():
        stack = scene.scene.add_item("transform_stack")
        stack.add_layer("anim")
        stack.set_layer_alpha("anim", 0.5)
        stack.set_active_layer("anim")
        item.add_layer("own")
        item.set_position([1, 2, 3], layer_name="anim")
        item.set_position([1, 2, 3], layer_name="own")
    skinned_alive.undo_stack().clear()
    results = []
    assert check_undo(lambda: results.append(transforms.enter_bind_pose(scene.scene)), stack, item) == 1
    assert results == [("", ["anim", "own"])]
    np.testing.assert_allclose(world(item), rest(item))
    assert item.active_layer() in (None, "base") and stack.active_layer() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_a_driven_alpha_stops_the_bind_pose(scene):
    """
    Nothing changes, and it says which layer.

    """
    item = scene.add("item")
    with skinned_alive.undo_suspended():
        stack = scene.scene.add_item("transform_stack")
        stack.add_layer("anim")
        stack.add_layer("fix")
        item.add_layer("driver")
        item.trait("transform").parameter("layer.driver.alpha").connect(
            stack.trait("transform_stack").parameter("layer.fix.alpha"),
        )
    problem, muted = skinned_alive.library("transforms").enter_bind_pose(scene.scene)
    assert "fix can not be muted" in problem and not muted
    assert stack.get_layer_alpha("anim") == 1.0


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["match", "aim", "mirror_transforms", "align_axis"])
def test_every_button_has_a_name_and_an_icon(app, identifier):
    """
    A tool gives a widget whose buttons can all be told apart.

    Args:
        app: The app.
        identifier: The tool.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    container = app.tool(identifier).ui()
    for widget in container.widgets():
        assert widget.accessibleName() and widget.toolTip()
        if isinstance(widget, library.ColourButton):
            assert not widget.icon().isNull()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["match", "aim"])
def test_the_menu_names_the_target(scene, identifier):
    """
    Setting is greyed out with nothing selected, and clearing until there is a target.

    Args:
        scene: The scene.
        identifier: The tool.

    """
    tool = scene.app.tool(identifier)
    menu = tool._create_menu()
    assert not any(
        action.isEnabled()
        for action in menu.actions()
    )
    scene.select(scene.add("spine_02"))
    menu = tool._create_menu()
    actions = menu.actions()
    assert [actions[0].isEnabled(), actions[1].isEnabled()] == [True, False]
    actions[0].trigger()
    menu = tool._create_menu()
    assert "(spine_02)" in menu.actions()[1].text()
    scene.app.new()
    menu = tool._create_menu()
    assert not menu.actions()[1].isEnabled()
