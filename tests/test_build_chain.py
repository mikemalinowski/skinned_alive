"""
Build Chain: where bones go, how they are recorded, and how the chain is finished.
"""
import types

import numpy as np
import pytest
from Qt import QtWidgets

offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive import preferences
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind
SIZE = 200


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    A box from (-1, -1, 2) to (1, 1, 6), with another behind it, seen down -Z.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Builds the scene and a viewport.

        Args:
            app: The app.

        """
        self.app = app
        self.scene = app.scene()
        self.tool = app.tool("build_chain")
        self.messages = []
        app.message_sent.connect(self.messages.append)
        with skinned_alive.undo_suspended():
            self.box = self.add_box("front", 2.0, 6.0)
            self.add_box("back", -9.0, -7.0)
        skinned_alive.undo_stack().clear()
        self.viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(SIZE, SIZE), pixel_ratio=1))
        self.viewport.navigation.frame(middle=[0.0, 0.0, 1.0], radius=5.0, view_direction=(0.0, 0.0, -1.0))
        self.viewport.navigation.look_along([0.0, 0.0, 1.0])
        self.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def add_box(self, name, low, high):
        """
        Adds a box.

        Args:
            name: Its name.
            low: Where it starts in z.
            high: Where it ends.

        Returns:
            The mesh.

        """
        mesh = self.scene.add_item("mesh")
        mesh.set_name(name)
        mesh.set_faces(
            [[x, y, z] for z in (low, high) for y in (-1.0, 1.0) for x in (-1.0, 1.0)],
            [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]],
        )
        return mesh

    # ------------------------------------------------------------------------------------------------------------------
    def draw(self):
        """
        Draws a frame.

        """
        self.viewport.sync()
        self.viewport.canvas.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def send(self, name, position, button=1, modifiers=()):
        """
        Sends a pointer event for a world position.

        Args:
            name: down, move or up.
            position: The world position.
            button: The button.
            modifiers: The modifiers held.

        """
        screen, _ = skinned_alive.library("screen_space").to_screen(self.viewport, [position])
        event = types.SimpleNamespace(x=screen[0][0], y=screen[0][1], button=button, modifiers=modifiers)
        getattr(self.tool._session, f"on_pointer_{name}")(event)

    # ------------------------------------------------------------------------------------------------------------------
    def click(self, position):
        """
        Presses and lets go.

        Args:
            position: The world position.

        """
        self.send("down", position)
        self.send("up", position)

    # ------------------------------------------------------------------------------------------------------------------
    def bones(self):
        """
        Gives the bones.

        Returns:
            The bones, by name.

        """
        return {bone.name(): bone for bone in self.scene.items_with_traits("bone")}


# ----------------------------------------------------------------------------------------------------------------------
def rest(item):
    """
    Gives where an item is at rest.

    Args:
        item: The item.

    Returns:
        The 4x4 matrix.

    """
    return item.trait("transform").base_world_matrix().raw()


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


# ----------------------------------------------------------------------------------------------------------------------
def test_a_chain(scene):
    """
    Each bone is at zero depth in a front view, below the one before and one step. It is
    then aligned as another step, where each points at the next.

    """
    labels = skinned_alive.undo_stack
    with skinned_alive.undo_suspended():
        guide = scene.scene.add_item("transform")
        guide.set_position([1, 2, 3])
        guide.set_euler_rotation([10, 20, 30])
    scene.app.selection().select_items([guide])
    skinned_alive.undo_stack().clear()
    scene.tool.toggle()
    assert scene.tool.is_running()
    places = [[0, 0, 5], [2, 1, 0], [3, -1, -4]]
    for place in places:
        scene.click(place)
    assert len(labels().undo_labels) == 3
    scene.tool.toggle()
    assert len(labels().undo_labels) == 4 and not scene.tool.is_running()

    bones = list(scene.bones().values())
    assert [bone.name() for bone in bones] == ["Bone_001", "Bone_002", "Bone_003"]
    assert [bone.parent() for bone in bones] == [guide, *bones[:2]]
    for bone, place in zip(bones, places):
        np.testing.assert_allclose(rest(bone)[:3, 3], [place[0], place[1], 0.0], atol=1e-5)
    for bone, child in zip(bones, bones[1:]):
        along = rest(child)[:3, 3] - rest(bone)[:3, 3]
        np.testing.assert_allclose(rest(bone)[:3, 0], along / np.linalg.norm(along), atol=1e-6)
    assert "3 bones" in scene.messages[-1].text
    for _ in range(4):
        skinned_alive.undo()
    assert not scene.bones()
    for _ in range(4):
        skinned_alive.redo()
    assert len(scene.bones()) == 3


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_is_one_step(scene):
    """
    The bone shows on the press, a small move does nothing, and a drag carries it. All of
    it is one step.

    """
    scene.tool.start(scene.viewport)
    scene.send("down", [0, 0, 0])
    assert len(scene.bones()) == 1 and not skinned_alive.undo_stack().can_undo
    scene.send("move", [0.05, 0, 0])
    np.testing.assert_allclose(rest(scene.bones()["Bone_001"])[:3, 3], [0, 0, 0], atol=1e-5)
    for x in (1, 2, 3):
        scene.send("move", [x, 1, 0])
    np.testing.assert_allclose(rest(scene.bones()["Bone_001"])[:3, 3], [3, 1, 0], atol=1e-5)
    assert scene.viewport.handle_interaction_key("ctrl+z")
    scene.send("up", [3, 1, 0])
    assert len(skinned_alive.undo_stack().undo_labels) == 1
    skinned_alive.undo()
    assert not scene.bones()
    skinned_alive.redo()
    np.testing.assert_allclose(rest(scene.bones()["Bone_001"])[:3, 3], [3, 1, 0], atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def test_undo_part_way(scene):
    """
    It takes the last bone off, and the next goes below the one before it.

    """
    scene.tool.start(scene.viewport)
    scene.click([0, 0, 0])
    scene.click([1, 0, 0])
    skinned_alive.undo()
    scene.click([0, 2, 0])
    bones = scene.bones()
    assert sorted(bones) == ["Bone_001", "Bone_002"]
    assert bones["Bone_002"].parent() is bones["Bone_001"]
    scene.send("down", [0, 0, 0], button=2)
    assert not scene.tool.is_running()
    np.testing.assert_allclose(rest(bones["Bone_001"])[:3, 0], [0, 1, 0], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_centre_of_geometry(scene):
    """
    A click goes to the middle of the first mesh, also through an edge between two
    triangles. A drag off it stays as deep, and a miss uses the view.

    """
    preferences.set_preference("internal.build_chain.placement", "centre_of_geometry")
    scene.tool.start(scene.viewport)
    for place in ([0.3, 0.6, 4], [0, 0, 4], [0.5, 0.5, 4]):
        scene.click(place)
        bone = scene.app.selection().items("bones")[-1]
        np.testing.assert_allclose(rest(bone)[:3, 3], place, atol=1e-4)
    scene.send("down", [0.5, 0, 4])
    scene.send("move", [3, 0, 4])
    scene.send("up", [3, 0, 4])
    np.testing.assert_allclose(rest(scene.bones()["Bone_004"])[:3, 3], [3, 0, 4], atol=1e-4)
    scene.click([3, 1, 4])
    np.testing.assert_allclose(rest(scene.bones()["Bone_005"])[:3, 3], [3, 1, 0], atol=1e-4)
    with skinned_alive.undo_suspended():
        scene.box.set_visibility(False)
    scene.click([0.5, 0, 0])
    np.testing.assert_allclose(rest(scene.bones()["Bone_006"])[:3, 3], [0.5, 0, -8], atol=1e-4)


# ----------------------------------------------------------------------------------------------------------------------
def test_view_plane_at_an_angle(scene):
    """
    It goes through what the camera orbits round, facing the camera.

    """
    scene.viewport.navigation.frame(middle=[1.0, 2.0, 3.0], radius=5.0, view_direction=(-1.0, -0.5, -0.7))
    scene.draw()
    scene.tool.start(scene.viewport)
    scene.click([2.0, 1.0, 4.0])
    position = rest(scene.bones()["Bone_001"])[:3, 3]
    navigation = scene.viewport.navigation
    assert (position - navigation.centre()) @ navigation.forward() == pytest.approx(0.0, abs=1e-4)
    first, _ = skinned_alive.library("screen_space").to_screen(scene.viewport, [position])
    second, _ = skinned_alive.library("screen_space").to_screen(scene.viewport, [[2.0, 1.0, 4.0]])
    np.testing.assert_allclose(first, second, atol=1e-2)


# ----------------------------------------------------------------------------------------------------------------------
def test_starting_and_finishing(scene, tmp_path):
    """
    It is refused with one axis for both, goes to the bind pose until it is finished,
    which does not get into a file, leaves the camera alone, and changes nothing with no
    bones.

    """
    preferences.set_preference("internal.align_axis.up_axis", "-X")
    scene.tool.start(scene.viewport)
    assert not scene.tool.is_running() and scene.messages[-1].kind is KINDS.REFUSAL
    preferences.set_preference("internal.align_axis.up_axis", "+Y")
    with skinned_alive.undo_suspended():
        scene.box.add_layer("pose")
        scene.box.set_active_layer("pose")
    scene.tool.start(scene.viewport)
    assert scene.box.trait("transform").get_layer_alpha("pose") == 0.0
    steps = len(skinned_alive.undo_stack().undo_labels)
    scene.send("down", [0, 0, 0], modifiers=("Alt",))
    path = tmp_path / "chain.sa"
    assert scene.app.save(str(path))
    assert '"alpha": 0.0' not in path.read_text(encoding="utf-8")
    assert scene.box.trait("transform").get_layer_alpha("pose") == 0.0
    assert scene.viewport.handle_interaction_key("escape")
    assert not scene.tool.is_running() and not scene.bones()
    assert len(skinned_alive.undo_stack().undo_labels) == steps
    assert scene.box.trait("transform").get_layer_alpha("pose") == 1.0
    assert scene.box.active_layer() == "pose"


# ----------------------------------------------------------------------------------------------------------------------
def test_a_new_scene_while_a_button_is_down(scene):
    """
    Nothing is added to either scene.

    """
    scene.tool.start(scene.viewport)
    scene.send("down", [0, 0, 0])
    scene.app.new()
    assert not scene.tool.is_running()
    assert not scene.app.scene().items_with_traits("bone")


# ----------------------------------------------------------------------------------------------------------------------
def test_every_button_has_a_name_and_an_icon(app):
    """
    Its buttons can all be told apart.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    container = app.tool("build_chain").ui()
    for widget in container.widgets():
        assert widget.accessibleName() and widget.toolTip()
        if isinstance(widget, library.ColourButton):
            assert not widget.icon().isNull()
