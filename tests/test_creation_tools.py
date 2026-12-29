"""
Transform Creation, Bone Creation, Duplicate Bones and Duplicate Mesh.
"""
import numpy as np
import pytest
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack, check_undo
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    An arm of bones under a root and a guide, and a mesh skinned to it on two layers.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Builds the scene.

        Args:
            app: The app.

        """
        self.app = app
        self.scene = app.scene()
        self.messages = []
        app.message_sent.connect(self.messages.append)
        self.root = self.add("root", (0, 1, 0))
        self.clavicle = self.add("clavicle_L", (1, 0, 0), self.root, rotation=(0, 0, 10))
        self.other = self.add("clavicle_R", (-1, 0, 2), self.root, rotation=(30, 0, 0))
        self.arm = self.add("arm_L", (2, 0, 0), self.clavicle, rotation=(0, 30, 0))
        self.guide = self.add("guide_L", (1, 0, 0), self.arm, kind="transform")
        self.under_guide = self.add("under_guide_L", (1, 0, 0), self.guide)
        self.hand = self.add("hand_L", (3, 0, 0), self.arm, rotation=(5, 0, 40))
        self.bones = [self.root, self.clavicle, self.arm, self.hand]
        with skinned_alive.undo_suspended():
            self.mesh = self.scene.add_item("mesh")
            self.mesh.set_name("body")
            self.mesh.set_faces([[0, 0, 0], [4, 0, 0], [4, 2, 0], [0, 2, 0]], [[0, 1, 2, 3]])
            item = self.scene.add_item("skin")
            add_to_stack(mesh=self.mesh, deformer=item)
            for bone in self.bones:
                item.add_bone(bone)
            item.set_weights([[1, 0, 0, 0], [0, 0, 1, 0], [0.2, 0.3, 0.4, 0.1], [0, 0.5, 0.5, 0]])
            self.skin = item.trait("skin")
            self.skin.add_layer("fix", "override")
            self.skin.edit_weights([1, 2], [self.arm, self.hand], [[0.5, 0.5], [1, 0]], layer_name="fix")

    # ------------------------------------------------------------------------------------------------------------------
    def add(self, name, position=(0, 0, 0), parent=None, rotation=(0, 0, 0), kind="bone"):
        """
        Adds an item.

        Args:
            name: Its name.
            position: Its position, relative to the parent.
            parent: Its parent.
            rotation: Its rotation.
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
        return item

    # ------------------------------------------------------------------------------------------------------------------
    def pose(self, item, rotation=(0, 0, 50)):
        """
        Turns an item on a layer of the scene's stack, which is then active.

        Args:
            item: The item.
            rotation: The rotation.

        Returns:
            The stack.

        """
        with skinned_alive.undo_suspended():
            stack = self.scene.add_item("transform_stack")
            stack.add_layer("anim")
            stack.set_active_layer("anim")
            item.set_euler_rotation(rotation, layer_name="anim")
        return stack

    # ------------------------------------------------------------------------------------------------------------------
    def shape(self):
        """
        Gives where the vertices are drawn.

        Returns:
            The positions.

        """
        return self.mesh.trait("mesh").get_deformed_data().positions.copy()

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
    result = Scene(app=app)
    skinned_alive.undo_stack().clear()
    return result


# ----------------------------------------------------------------------------------------------------------------------
def one_step(action, scene):
    """
    Runs something, and checks that it is one step whose undo puts back every item.

    Args:
        action: What to run.
        scene: The scene.

    Returns:
        What it gave.

    """
    # -- The stack of layers stays connected to items an undo has taken out, on purpose
    results = []
    items = [
        item
        for item in scene.scene.all_items()
        if not item.has_trait("transform_stack")
    ]
    assert check_undo(lambda: results.append(action()), *items) == 1
    return results[0]


# -- Transform Creation
# ----------------------------------------------------------------------------------------------------------------------
def test_create_a_transform(scene):
    """
    All of the vertices count as one point beside each item, the vertices stay selected,
    and nothing selected is the origin.

    """
    tool = scene.app.tool("transform_creation")
    tool.create()
    first = scene.app.selection().items("transforms")[-1]
    np.testing.assert_allclose(world(first), np.eye(4))
    assert first.parent() is None

    scene.select(scene.hand)
    scene.app.selection().select("vertices", {scene.mesh: [0, 1, 2]})
    expected = (world(scene.hand)[:3, 3] + [2, 1, 0]) / 2.0
    one_step(tool.create, scene)
    second = scene.app.selection().items("transforms")[-1]
    np.testing.assert_allclose(world(second)[:3, 3], expected)
    assert scene.app.selection().get("vertices")[scene.mesh].tolist() == [0, 1, 2]
    assert [first.name(), second.name()] == ["transform01", "transform02"]


# ----------------------------------------------------------------------------------------------------------------------
def test_delete_transforms(scene):
    """
    Only plain transforms go, and what was below one stays where it shows.

    """
    scene.pose(scene.guide)
    before = world(scene.under_guide)
    tool = scene.app.tool("transform_creation")
    scene.select(scene.guide, scene.hand, scene.mesh)
    one_step(tool.delete, scene)
    np.testing.assert_allclose(world(scene.under_guide), before, atol=1e-9)
    assert scene.under_guide.parent() is scene.arm
    assert scene.scene.find_item(scene.guide.guid()) is None
    assert scene.scene.find_item(scene.hand.guid()) is scene.hand
    assert "leaving 2" in scene.said(KINDS.PARTIAL)
    scene.select(scene.hand)
    tool.delete()
    scene.said(KINDS.REFUSAL)


# -- Bone Creation
# ----------------------------------------------------------------------------------------------------------------------
def test_create_a_bone(scene):
    """
    It lands in the middle of the vertices at rest while the rig is posed, joins the
    skin, and changes no shape. The pose is left as it was.

    """
    at_rest = scene.shape()
    stack = scene.pose(scene.clavicle)
    posed = scene.shape()
    assert not np.allclose(posed, at_rest)
    tool = scene.app.tool("bone_creation")
    scene.select(scene.arm)
    scene.app.selection().select("vertices", {scene.mesh: [0, 1, 2, 3]})
    assert tool.offered_name() == "arm_L_child01"
    bone = one_step(lambda: tool.create(name="elbow"), scene)
    np.testing.assert_allclose(rest(bone)[:3, 3], [2, 1, 0], atol=1e-9)
    np.testing.assert_allclose(rest(bone)[:3, :3], rest(scene.arm)[:3, :3], atol=1e-9)
    assert bone.parent() is scene.arm and bone in scene.skin.bones()
    np.testing.assert_allclose(scene.shape(), posed, atol=1e-6)
    assert stack.get_layer_alpha("anim") == 1.0 and stack.active_layer() == "anim"
    assert scene.app.selection().items("bones") == [bone]
    scene.said(KINDS.SUCCESS)
    skinned_alive.undo()
    assert stack.get_layer_alpha("anim") == 1.0 and stack.active_layer() == "anim"


# ----------------------------------------------------------------------------------------------------------------------
def test_create_a_root_and_a_child(scene):
    """
    With nothing selected it is at the origin with no parent, and otherwise at the joint
    of its parent. Bad names are refused.

    """
    tool = scene.app.tool("bone_creation")
    scene.app.selection().clear()
    assert tool.offered_name() == "bone01"
    bone = tool.create(name="bone01")
    assert bone.parent() is None
    np.testing.assert_allclose(rest(bone), np.eye(4))
    scene.select(scene.hand)
    child = tool.create(name="finger")
    np.testing.assert_allclose(rest(child), rest(scene.hand), atol=1e-9)
    for name in ("body", "1st", "a b", ""):
        assert tool.create(name=name) is None
        scene.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_name_window(scene):
    """
    It says what is wrong as the user types, and can not be accepted until it is right.

    """
    transforms = skinned_alive.library("transforms")
    dialog = library.NameDialog(
        title="Create Bone",
        name="bone01",
        problem_of=lambda name: transforms.name_problem(scene=scene.scene, name=name),
    )
    assert dialog.accept_button.isEnabled() and not dialog.problem_label.text()
    dialog.field.setText("arm_L")
    assert not dialog.accept_button.isEnabled() and "arm_L" in dialog.problem_label.text()
    dialog.accept()
    assert dialog.result() != QtWidgets.QDialog.Accepted


# ----------------------------------------------------------------------------------------------------------------------
def test_delete_a_bone(scene):
    """
    Its weight goes to the bone above on every layer, past a plain transform, and every
    row still totals 1.

    """
    before = {
        layer_name: scene.skin.weights_for([0, 1, 2, 3], scene.bones, layer_name=layer_name)
        for layer_name in scene.skin.layers()
    }
    below = [scene.guide, scene.hand]
    where = [
        world(item)
        for item in below
    ]
    scene.select(scene.root, scene.arm)
    one_step(scene.app.tool("bone_creation").delete, scene)
    for layer_name, weights in before.items():
        after = scene.skin.weights_for([0, 1, 2, 3], scene.bones, layer_name=layer_name)
        np.testing.assert_allclose(after[:, 1], weights[:, 1] + weights[:, 2], atol=1e-6)
        np.testing.assert_allclose(after[:, [0, 3]], weights[:, [0, 3]], atol=1e-6)
        np.testing.assert_allclose(after.sum(axis=1), weights.sum(axis=1), atol=1e-6)
    for item, matrix in zip(below, where):
        assert item.parent() is scene.clavicle
        np.testing.assert_allclose(world(item), matrix, atol=1e-9)
    assert scene.app.selection().items("bones") == [scene.clavicle]
    scene.said(KINDS.SUCCESS)


# ----------------------------------------------------------------------------------------------------------------------
def test_delete_a_bone_below_a_guide(scene):
    """
    The nearest bone above is found past something which has no weight.

    """
    with skinned_alive.undo_suspended():
        scene.skin.edit_weights([0], [scene.under_guide, scene.root], [[1, 0]], layer_name="base")
    scene.select(scene.under_guide)
    scene.app.tool("bone_creation").delete()
    assert scene.skin.weights_for([0], [scene.arm], layer_name="base")[0, 0] == pytest.approx(1.0)
    assert scene.app.selection().items("transforms") == [scene.guide]


# ----------------------------------------------------------------------------------------------------------------------
def test_delete_a_posed_bone(scene):
    """
    What is below keeps where it shows, and it is said that the rest pose is different.

    """
    scene.pose(scene.arm)
    where = world(scene.hand)
    scene.select(scene.arm)
    scene.app.tool("bone_creation").delete()
    np.testing.assert_allclose(world(scene.hand), where, atol=1e-9)
    assert "at rest where it was posed" in scene.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lock", ["vertex", "receiver", "cell"])
def test_delete_refuses(scene, lock):
    """
    A lock on its weight or on the bone above, or no bone above, changes nothing.

    Args:
        scene: The scene.
        lock: What is locked.

    """
    tool = scene.app.tool("bone_creation")
    scene.app.selection().clear()
    tool.delete()
    assert "Select the bone" in scene.said(KINDS.REFUSAL)
    scene.select(scene.root)
    tool.delete()
    assert "No bone above" in scene.said(KINDS.REFUSAL)
    if lock == "vertex":
        scene.skin.set_vertices_locked([3], True)
    elif lock == "receiver":
        scene.skin.set_bone_locked(scene.clavicle, True)
    else:
        scene.skin.set_cells_locked([2], scene.arm, True)
    scene.select(scene.arm)
    tool.delete()
    assert "unlock" in scene.said(KINDS.REFUSAL)
    assert scene.scene.find_item(scene.arm.guid()) is scene.arm


# -- Duplicate Bones
# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_a_chain(scene):
    """
    The copies are symmetrical under a parent which is not, found by the same search. What
    is under a guide is left out, no weight is copied, and no mesh changes.

    """
    tool = scene.app.tool("duplicate_bones")
    shape = scene.shape()
    with skinned_alive.undo_suspended():
        scene.skin.set_bone_locked(scene.arm, True)
        scene.hand.set_visibility(False)
    scene.select(scene.arm)
    sources = tool.sources(whole_chain=True)
    assert sources == [scene.arm, scene.hand]
    search, replacement = tool.offered_names(source=scene.arm)
    copies = one_step(lambda: tool.duplicate(sources, search, replacement), scene)
    assert [copy.name() for copy in copies] == ["arm_R", "hand_R"]
    assert copies[0].parent() is scene.other and copies[1].parent() is copies[0]
    for source, copy in zip(sources, copies):
        np.testing.assert_allclose(rest(copy)[:3, 3], rest(source)[:3, 3] * [-1, 1, 1], atol=1e-9)
        assert copy not in scene.skin.bones()
    assert scene.skin.is_bone_locked(copies[0]) and not scene.skin.is_bone_locked(copies[1])
    assert copies[0].visibility() and not copies[1].visibility()
    assert scene.app.selection().items("bones")[-1] is copies[0]
    np.testing.assert_allclose(scene.shape(), shape)


# ----------------------------------------------------------------------------------------------------------------------
def test_copy_without_mirroring(scene):
    """
    The copy is exactly on its source, below the same parent.

    """
    preferences.set_preference("internal.duplicate_bones.mirror", False)
    tool = scene.app.tool("duplicate_bones")
    scene.select(scene.hand)
    copy, = tool.duplicate(tool.sources(whole_chain=False), *tool.offered_names(source=scene.hand))
    assert copy.name() == "hand_L_copy" and copy.parent() is scene.arm
    np.testing.assert_allclose(rest(copy), rest(scene.hand), atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_duplicate_window(scene):
    """
    It previews the names, and says when they can not be used.

    """
    from skinned_alive.extensions.tools.plugins.duplicate_bones.dialog import DuplicateBonesDialog
    transforms = skinned_alive.library("transforms")
    dialog = DuplicateBonesDialog(
        names=["arm_L", "hand_L"],
        search="_L$",
        replacement="_R",
        problem_of_name=lambda name: transforms.name_problem(scene=scene.scene, name=name),
    )
    assert dialog.preview.item(1, 1).text() == "hand_R" and dialog.accept_button.isEnabled()
    for search, replacement, expected in (
        ("(", "_R", "not valid"),
        ("_L$", r"\4", "not valid"),
        ("nothing", "_R", "already"),
        (".+", "same", "Two copies"),
        ("_L$", " R", "letters"),
    ):
        dialog.search.setText(search)
        dialog.field.setText(replacement if replacement.strip() == replacement else "a b")
        assert expected in dialog.problem_label.text(), search
        assert not dialog.accept_button.isEnabled()


# ----------------------------------------------------------------------------------------------------------------------
def test_duplicate_bones_refuses(scene):
    """
    With no bone active, or a name which is taken.

    """
    tool = scene.app.tool("duplicate_bones")
    scene.select(scene.guide)
    tool.duplicate_with_prompt(whole_chain=True)
    assert "Select the bone" in scene.said(KINDS.REFUSAL)
    assert tool.duplicate([scene.clavicle], "_L$", "_R") == []
    assert "already" in scene.said(KINDS.REFUSAL)


# -- Duplicate Mesh
# ----------------------------------------------------------------------------------------------------------------------
def test_duplicate_a_posed_mesh(scene):
    """
    The copy is in the bind pose with the same materials and no skin, the source is
    hidden, and editing the copy leaves the source alone.

    """
    with skinned_alive.undo_suspended():
        material = scene.scene.add_item("material")
        scene.mesh.add_material(material)
        scene.mesh.trait("mesh").compute_normals()
        scene.mesh.add_uv_set("map")
        scene.mesh.set_corner_uv(2, [0.25, 0.5], "map")
    scene.pose(scene.clavicle)
    tool = scene.app.tool("duplicate_mesh")
    assert tool.offered_name(scene.mesh) == "body_shell"
    copy = one_step(lambda: tool.duplicate(mesh=scene.mesh, name="body_shell"), scene)
    source_data, data = scene.mesh.trait("mesh").get_mesh_data(), copy.trait("mesh").get_mesh_data()
    np.testing.assert_allclose(data.positions, source_data.positions)
    np.testing.assert_allclose(data.corner_normals, source_data.corner_normals)
    np.testing.assert_allclose(data.uv_sets["map"], source_data.uv_sets["map"])
    assert copy.materials() == [material]
    assert not skinned_alive.library("skinning").skins_on_mesh(copy)
    assert not scene.mesh.visibility() and scene.app.selection().items("transforms") == [copy]
    np.testing.assert_allclose(rest(copy), rest(scene.mesh))
    copy.set_vertex_position(0, [9, 9, 9])
    assert scene.mesh.get_vertex_position(0) == [0, 0, 0]
    assert tool.offered_name(scene.mesh) == "body_shell2"
    assert tool.duplicate(mesh=scene.mesh, name="body_shell") is None
    scene.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_duplicate_where_an_unskinned_mesh_shows(scene):
    """
    It is copied as it is posed, below the same parent.

    """
    prop = scene.add("prop", (1, 2, 3), scene.hand, kind="mesh")
    with skinned_alive.undo_suspended():
        prop.set_faces([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    scene.pose(prop)
    copy = scene.app.tool("duplicate_mesh").duplicate(mesh=prop, name="prop2")
    assert copy.parent() is scene.hand
    np.testing.assert_allclose(world(copy), world(prop), atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_source_and_the_order_of_the_list(scene):
    """
    Show Source follows the mesh however it is shown, and is forgotten with the scene.

    """
    prop = scene.add("prop", kind="mesh")
    tool = scene.app.tool("duplicate_mesh")
    assert tool.meshes()[0] is scene.mesh
    scene.select(scene.mesh, prop)
    assert tool.meshes()[0] is prop
    scene.app.selection().select("vertices", {scene.mesh: [0]})
    assert tool.meshes()[0] is scene.mesh

    tool.toggle_source()
    scene.said(KINDS.REFUSAL)
    seen = []
    tool.source_changed.connect(lambda: seen.append(tool.is_source_shown()))
    tool.duplicate(mesh=scene.mesh, name="copy")
    tool.toggle_source()
    assert scene.mesh.visibility() and seen[-1]
    scene.mesh.set_visibility(False)
    assert not seen[-1]
    scene.app.new()
    assert tool.source() is None


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["transform_creation", "bone_creation", "duplicate_bones", "duplicate_mesh"])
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
