"""
The skinning tools which are one press or one drag: Copy Paste Weights, Seam Copy,
Forward Flood, Tube Skin and Skin Lerp.
"""
import numpy as np
import pytest
from Qt import QtCore, QtTest, QtWidgets
from rendercanvas.offscreen import RenderCanvas

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack, check_undo
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(app):
    """
    Gives helpers to build a scene in the app, along with what the tools say.

    Args:
        app: The app.

    Returns:
        The helpers.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return Scene(app=app)


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    Builds skinned meshes without recording it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Starts listening to the tools.

        Args:
            app: The app.

        """
        self.app = app
        self.messages = []
        app.message_sent.connect(self.messages.append)

    # ------------------------------------------------------------------------------------------------------------------
    def bone(self, name, position=(0, 0, 0), parent=None):
        """
        Adds a bone.

        Args:
            name: Its name.
            position: Where it is, relative to its parent.
            parent: Its parent, or None.

        Returns:
            The bone.

        """
        with skinned_alive.undo_suspended():
            bone = self.app.scene().add_item("bone")
            bone.set_name(name)
            if parent is not None:
                bone.set_parent(parent=parent)
            bone.set_position(position)
        return bone

    # ------------------------------------------------------------------------------------------------------------------
    def mesh(self, positions, faces, bones, weights):
        """
        Adds a mesh with a skin.

        Args:
            positions: The vertices.
            faces: The faces.
            bones: The bones.
            weights: The weights.

        Returns:
            The mesh item and the skin trait.

        """
        with skinned_alive.undo_suspended():
            mesh = self.app.scene().add_item("mesh")
            mesh.set_faces([list(position) for position in positions], faces)
            item = self.app.scene().add_item("skin")
            add_to_stack(mesh=mesh, deformer=item)
            for bone in bones:
                item.add_bone(bone)
            item.set_weights(weights)
        return mesh, item.trait("skin")

    # ------------------------------------------------------------------------------------------------------------------
    def select(self, vertices, bones=()):
        """
        Selects vertices and bones.

        Args:
            vertices: {mesh: vertex ids}.
            bones: The bones.

        """
        with skinned_alive.undo_suspended():
            self.app.selection().select("vertices", vertices)
            self.app.selection().select("bones", list(bones))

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


SQUARE = ([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])


# ----------------------------------------------------------------------------------------------------------------------
def tube(around, along, closed=False):
    """
    Builds an open cylinder along x, or a torus.

    Args:
        around: How many vertices are in each ring.
        along: How many rings there are.
        closed: Whether the last ring joins the first.

    Returns:
        The positions and the faces. Vertex (ring, index) is ring * around + index.

    """
    positions = []
    for ring in range(along):
        for index in range(around):
            angle = 2 * np.pi * index / around
            if closed:
                turn = 2 * np.pi * ring / along
                radius = 5 + np.cos(angle)
                positions.append([radius * np.cos(turn), radius * np.sin(turn), np.sin(angle)])
            else:
                positions.append([ring, np.cos(angle), np.sin(angle)])
    faces = [
        [
            ring * around + index,
            (ring + 1) % along * around + index,
            (ring + 1) % along * around + (index + 1) % around,
            ring * around + (index + 1) % around,
        ]
        for ring in range(along if closed else along - 1)
        for index in range(around)
    ]
    return positions, faces


# -- Copy and paste
# ----------------------------------------------------------------------------------------------------------------------
def test_copy_and_paste(app, scene):
    """
    Two vertices are averaged, and pasted onto another mesh whose skin has not
    got those bones. Copying is not recorded, and pasting is one step.

    """
    bones = [scene.bone(name) for name in ("arm", "hand", "other")]
    mesh, skin = scene.mesh(*SQUARE, bones[:2], [[1, 0], [0, 1], [0.5, 0.5], [1, 0]])
    target_mesh, target = scene.mesh(*SQUARE, bones[2:], [[1]] * 4)
    skinned_alive.undo_stack().clear()

    tool = app.tool("copy_paste_weights")
    scene.select({mesh: [0, 1]})
    tool.copy()
    assert not skinned_alive.undo_stack().can_undo
    assert tool.copied_text() == "arm 0.50, hand 0.50"
    assert scene.said(KINDS.SUCCESS) == "Copied the average of 2 vertices: arm 0.50, hand 0.50"

    scene.select({target_mesh: [1, 2]})
    with skinned_alive.undo_suspended():
        target.set_vertices_locked([2], True)
    assert check_undo(tool.paste, target.item()) == 1
    weights = target.weights_for([1, 2], bones)
    assert np.allclose(weights, [[0.5, 0.5, 0], [0, 0, 1]])
    assert scene.said(KINDS.PARTIAL) == "Pasted onto 2 vertices, 1 held back by locks or the influence limit"


# ----------------------------------------------------------------------------------------------------------------------
def test_pasting_back_changes_nothing(app, scene):
    """
    A vertex which is given its own weights is not an edit.

    """
    mesh, skin = scene.mesh(*SQUARE, [scene.bone("a"), scene.bone("b")], [[0.3, 0.7]] * 4)
    skinned_alive.undo_stack().clear()
    scene.select({mesh: [0]})
    app.tool("copy_paste_weights").copy()
    app.tool("copy_paste_weights").paste()
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_copy_keeps_every_bone(app, scene):
    """
    The influence limit is only for the paste, so raising it loses nothing.

    """
    bones = [scene.bone(f"b{index}") for index in range(5)]
    mesh, skin = scene.mesh(*SQUARE, bones, [[0.2] * 5] * 4)
    scene.select({mesh: [0]})
    preferences.set_preference("skin.influences.max", 5)
    with skinned_alive.undo_suspended():
        skin.set_weights([[0.4, 0.3, 0.15, 0.1, 0.05]] * 4)
    tool = app.tool("copy_paste_weights")
    preferences.set_preference("skin.influences.max", 2)
    tool.copy()
    assert len(tool.copied()) == 5 and tool.copied_text().endswith("and 1 more")

    scene.select({mesh: [1]})
    tool.paste()
    assert np.count_nonzero(skin.weights_array()[1]) == 2
    preferences.set_preference("skin.influences.max", 5)
    tool.paste()
    assert np.allclose(skin.weights_array()[1], [0.4, 0.3, 0.15, 0.1, 0.05], atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def test_copy_and_paste_refuse(app, scene):
    """
    They say what is missing, and another scene forgets the copy.

    """
    tool = app.tool("copy_paste_weights")
    tool.copy()
    assert "Select" in scene.said(KINDS.REFUSAL)
    tool.paste()
    assert scene.said(KINDS.REFUSAL) == "No weights have been copied"

    mesh, _ = scene.mesh(*SQUARE, [scene.bone("a")], [[1]] * 4)
    scene.select({mesh: [0]})
    tool.copy()
    scene.select({})
    tool.paste()
    assert "Select" in scene.said(KINDS.REFUSAL)
    app.new()
    assert tool.copied() == {}


# -- Seam copy
# ----------------------------------------------------------------------------------------------------------------------
def test_seam_copy(app, scene):
    """
    The nearest source within the tolerance is used, whatever the pose. Hidden
    meshes and those beyond it are left alone.

    """
    bones = [scene.bone(name) for name in ("a", "b", "c")]
    mesh, skin = scene.mesh(*SQUARE, bones[:2], [[1, 0], [0.4, 0.6], [0, 1], [1, 0]])
    near = [[1, 0, 0.0005], [2, 0, 0], [2, 1, 0], [1, 1.002, 0]]
    near_mesh, near_skin = scene.mesh(near, [[0, 1, 2, 3]], bones[2:], [[1]] * 4)
    hidden_mesh, hidden = scene.mesh(near, [[0, 1, 2, 3]], bones[2:], [[1]] * 4)
    with skinned_alive.undo_suspended():
        hidden_mesh.set_visibility(False)
        bones[0].add_layer("pose")
        mesh.add_layer("pose")
        mesh.set_position([9, 9, 9], layer_name="pose")
    scene.select({mesh: [1, 2]})

    tool = app.tool("seam_copy")
    assert check_undo(tool.copy_seam, near_skin.item(), hidden.item(), skin.item()) == 1
    assert np.allclose(near_skin.weights_for(range(4), bones), [[0.4, 0.6, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
    assert np.allclose(hidden.weights_array(), 1)
    assert scene.said(KINDS.SUCCESS) == "Matched 1 vertex across the seam"

    preferences.set_preference("internal.seam_copy.tolerance", 0.01)
    tool.copy_seam()
    assert np.allclose(near_skin.weights_for([3], bones), [[0, 1, 0]])


# ----------------------------------------------------------------------------------------------------------------------
def test_seam_copy_between_two_selected_meshes(app, scene):
    """
    Each takes the weights the other had, as all are read first.

    """
    bones = [scene.bone("a"), scene.bone("b")]
    first_mesh, first = scene.mesh(*SQUARE, bones, [[1, 0]] * 4)
    second_mesh, second = scene.mesh(*SQUARE, bones, [[0, 1]] * 4)
    scene.select({first_mesh: [0], second_mesh: [0]})
    app.tool("seam_copy").copy_seam()
    assert first.weights_array()[0].tolist() == [0, 1]
    assert second.weights_array()[0].tolist() == [1, 0]


# ----------------------------------------------------------------------------------------------------------------------
def test_seam_copy_refuses(app, scene):
    """
    It asks for a selection, and names the tolerance when nothing is near. A
    mesh never copies from itself.

    """
    app.tool("seam_copy").copy_seam()
    assert "Select" in scene.said(KINDS.REFUSAL)
    mesh, _ = scene.mesh(*SQUARE, [scene.bone("a")], [[1]] * 4)
    scene.select({mesh: [0]})
    app.tool("seam_copy").copy_seam()
    assert "within 0.001" in scene.said(KINDS.REFUSAL)


# -- Forward flood
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def chain(scene):
    """
    Gives a tube of eight rings along x, with bones at 0, 2.5 and 5.5.

    Args:
        scene: The helpers.

    Returns:
        The mesh, the skin and the bones.

    """
    first = scene.bone("first")
    second = scene.bone("second", (2.5, 0, 0), first)
    third = scene.bone("third", (3.0, 0, 0), second)
    mesh, skin = scene.mesh(*tube(4, 8), [first], [[1]] * 32)
    skinned_alive.undo_stack().clear()
    return mesh, skin, [first, second, third]


# ----------------------------------------------------------------------------------------------------------------------
def test_forward_flood_gives_bands(app, scene, chain):
    """
    Each bone has the rings after it, whatever order they were selected in and
    however they are posed.

    """
    mesh, skin, bones = chain
    scene.select({mesh: range(32)}, [bones[2], bones[0], bones[1]])
    preferences.set_preference("internal.forward_flood.axis", "+X")
    preferences.set_preference("internal.forward_flood.offset", 0.0)
    tool = app.tool("forward_flood")
    assert check_undo(tool.flood, skin.item()) == 1
    owners = skin.weights_for(range(32), bones).argmax(axis=1).reshape(8, 4)
    assert (owners == owners[:, :1]).all()
    assert owners[:, 0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    assert scene.said(KINDS.SUCCESS) == "Flooded 32 vertices between 3 bones"

    # -- The opposite axis is in front of the first, which is behind the others
    preferences.set_preference("internal.forward_flood.axis", "-X")
    tool.flood()
    owners = skin.weights_for(range(32), bones).argmax(axis=1).reshape(8, 4)
    assert owners[:, 0].tolist() == [2] * 6 + [0, 0]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("axis", "offset", "expected"),
    [
        ("+X", 1.0, [0, 0, 0, 0, 1, 1, 1, 2]),
        ("+X", -1.0, [0, 0, 1, 1, 1, 2, 2, 2]),
        ("-X", 1.0, [2, 2, 2, 2, 2, 0, 0, 0]),
    ],
)
def test_forward_flood_offset(app, scene, chain, axis, offset, expected):
    """
    The planes move along the axis which was chosen, by the same distance however a bone
    is scaled.

    """
    mesh, skin, bones = chain
    with skinned_alive.undo_suspended():
        bones[2].set_scale((3, 3, 3))
    preferences.set_preference("internal.forward_flood.axis", axis)
    preferences.set_preference("internal.forward_flood.offset", offset)
    scene.select({mesh: range(32)}, bones)
    app.tool("forward_flood").flood()
    owners = skin.weights_for(range(32), bones).argmax(axis=1).reshape(8, 4)
    assert (owners == owners[:, :1]).all()
    assert owners[:, 0].tolist() == expected


# ----------------------------------------------------------------------------------------------------------------------
def test_forward_offset_shows_planes(app, scene, chain):
    """
    A plane shows at each selected bone while the offset is dragged, and moves with it.

    """
    mesh, _, bones = chain
    viewport = app.add_viewport(canvas=RenderCanvas(size=(64, 64)))
    preferences.set_preference("internal.forward_flood.axis", "+X")
    preferences.set_preference("internal.forward_flood.offset", 0.0)
    before = len(viewport.interaction_drawn.children)
    widget = app.tool("forward_flood").ui()
    button, = [
        child
        for child in widget.findChildren(library.NumberButton)
        if child.accessibleName() == "Forward Offset"
    ]

    def drag(distance):
        """
        Presses the button and moves the mouse.

        Args:
            distance: How far to the right, in pixels.

        """
        QtTest.QTest.mousePress(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(5, 5))
        for pixels in (distance // 2, distance):
            QtTest.QTest.mouseMove(button, QtCore.QPoint(5 + pixels, 5))

    # -- With no bones there is nowhere to show one
    drag(distance=40)
    assert len(viewport.interaction_drawn.children) == before
    QtTest.QTest.mouseRelease(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(45, 5))
    assert preferences.get_preference("internal.forward_flood.offset") == button.value() == 20.0

    scene.select({mesh: range(32)}, bones)
    drag(distance=-40)
    group = viewport.interaction_drawn.children[-1]
    corners = group.children[0].geometry.positions.data.reshape(3, 4, 3)
    assert button.value() == 0.0
    assert np.allclose(corners.mean(axis=1)[:, 0], [0.0, 2.5, 5.5])
    QtTest.QTest.mouseMove(button, QtCore.QPoint(-31, 5))
    assert np.allclose(corners.mean(axis=1)[:, 0], np.array([0.0, 2.5, 5.5]) + button.value())
    assert np.ptp(corners[:, :, 0], axis=1).max() < 1e-5
    assert viewport.canvas.draw() is not None

    QtTest.QTest.mouseRelease(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(-31, 5))
    assert len(viewport.interaction_drawn.children) == before


# ----------------------------------------------------------------------------------------------------------------------
def test_forward_offset_resets(app, scene):
    """
    A double click puts the offset back to 0, and that is stored.

    """
    preferences.set_preference("internal.forward_flood.offset", 12.0)
    widget = app.tool("forward_flood").ui()
    button, = [
        child
        for child in widget.findChildren(library.NumberButton)
        if child.accessibleName() == "Forward Offset"
    ]
    assert button.value() == 12.0
    QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
    assert button.value() == 12.0
    QtTest.QTest.mouseDClick(button, QtCore.Qt.LeftButton)
    assert button.value() == preferences.get_preference("internal.forward_flood.offset") == 0.0


# ----------------------------------------------------------------------------------------------------------------------
def test_forward_flood_with_items_which_have_no_children(app, scene, chain):
    """
    A material can not be a parent, and is passed over.

    """
    mesh, skin, bones = chain
    material = app.scene().add_item("material")
    assert not material.has_trait("hierarchical")
    scene.select({mesh: range(32)}, bones)
    app.tool("forward_flood").flood()
    assert scene.said(KINDS.SUCCESS) == "Flooded 32 vertices between 3 bones"



# ----------------------------------------------------------------------------------------------------------------------
def test_forward_flood_warns_about_branches(app, scene, chain):
    """
    Two bones below one, or two at the top, are flooded with a warning.
    Unselected bones between are passed over.

    """
    mesh, skin, bones = chain
    branch = scene.bone("branch", (1, 1, 0), bones[0])
    leaf = scene.bone("leaf", (1, 0, 0), branch)
    scene.select({mesh: range(32)}, [bones[0], bones[2], leaf])
    app.tool("forward_flood").flood()
    assert "branch" in scene.said(KINDS.PARTIAL)

    scene.select({mesh: range(32)}, [bones[0], bones[2]])
    app.tool("forward_flood").flood()
    scene.said(KINDS.SUCCESS)

    scene.select({mesh: range(32)}, [bones[2], leaf])
    app.tool("forward_flood").flood()
    assert "branch" in scene.said(KINDS.PARTIAL)

    scene.select({mesh: [0]})
    app.tool("forward_flood").flood()
    assert "bones" in scene.said(KINDS.REFUSAL)


# -- Tube skin
# ----------------------------------------------------------------------------------------------------------------------
def gradient(count, around):
    """
    Gives weights for two bones which change with every vertex.

    Args:
        count: How many vertices.
        around: How many there are in each ring.

    Returns:
        The weights.

    """
    first = np.linspace(0.05, 0.95, count)
    return np.column_stack([first, 1 - first])


# ----------------------------------------------------------------------------------------------------------------------
def test_tube_skin_makes_rings_rigid(app, scene):
    """
    A line down a cylinder makes every ring inside the borders the same as its
    selected vertex. Those at the open ends are on no ring.

    """
    weights = gradient(48, 8)
    mesh, skin = scene.mesh(*tube(8, 6), [scene.bone("a"), scene.bone("b")], weights)
    scene.select({mesh: [ring * 8 + 3 for ring in range(6)]})
    assert check_undo(app.tool("tube_skin").fill_rings, skin.item()) == 1

    result = skin.weights_array().reshape(6, 8, 2)
    for ring in range(1, 5):
        assert np.allclose(result[ring], weights[ring * 8 + 3], atol=1e-5)
    assert np.allclose(result[0], weights[:8], atol=1e-5)
    assert scene.said(KINDS.PARTIAL) == "Filled 4 rings of 32 vertices, 2 on no closed ring"


# ----------------------------------------------------------------------------------------------------------------------
def test_tube_skin_on_a_torus(app, scene):
    """
    Both loops close, so the one along the selection is not used. One vertex on
    its own uses the shorter, and the whole torus has nothing to use.

    """
    weights = gradient(96, 8)
    mesh, skin = scene.mesh(*tube(8, 12, closed=True), [scene.bone("a"), scene.bone("b")], weights)
    tool = app.tool("tube_skin")
    scene.select({mesh: [2, 10, 18]})
    tool.fill_rings()
    result = skin.weights_array().reshape(12, 8, 2)
    for ring in range(3):
        assert np.allclose(result[ring], weights[ring * 8 + 2], atol=1e-5)
    assert np.allclose(result[3:].reshape(-1, 2), weights[24:], atol=1e-5)

    scene.select({mesh: [45]})
    tool.fill_rings()
    assert np.allclose(skin.weights_array()[40:48], weights[45], atol=1e-5)
    assert "1 closed both ways" in scene.said(KINDS.PARTIAL)

    scene.select({mesh: range(96)})
    before = skin.weights_array()
    tool.fill_rings()
    assert np.array_equal(skin.weights_array(), before)
    assert "96 skipped" in scene.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_tube_skin_averages(app, scene):
    """
    Two selected vertices on one ring give it their average.

    """
    weights = gradient(48, 8)
    mesh, skin = scene.mesh(*tube(8, 6), [scene.bone("a"), scene.bone("b")], weights)
    scene.select({mesh: [16, 20]})
    app.tool("tube_skin").fill_rings()
    assert np.allclose(skin.weights_array()[16:24], (weights[16] + weights[20]) / 2, atol=1e-5)
    assert scene.said(KINDS.SUCCESS) == "Filled 1 ring of 8 vertices"


# -- Skin lerp
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def lerp(app, scene):
    """
    Gives the tool with vertices of two meshes marked, and two others of the
    second selected.

    Args:
        app: The app.
        scene: The helpers.

    Returns:
        The tool, the skin of the second mesh and the bones.

    """
    bones = [scene.bone("a"), scene.bone("b"), scene.bone("c")]
    first_mesh, _ = scene.mesh(*SQUARE, bones[:1], [[1]] * 4)
    second_mesh, skin = scene.mesh(*SQUARE, bones[1:], [[1, 0], [0.5, 0.5], [0, 1], [0.2, 0.8]])
    tool = app.tool("skin_lerp")
    scene.select({first_mesh: [2]})
    tool.set_vertex(which="First")
    scene.select({second_mesh: [0]})
    tool.set_vertex(which="Second")
    scene.select({second_mesh: [1, 3]})
    skinned_alive.undo_stack().clear()
    return tool, skin, bones


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_the_lerp_slider(app, scene, lerp):
    """
    100 pixels up has all of the first, and going back to the middle has exactly
    half. The whole drag is one step, and a locked vertex never changes.

    """
    tool, skin, bones = lerp
    with skinned_alive.undo_suspended():
        skin.set_vertices_locked([3], True)
    container = tool.ui()
    container.setAttribute(QtCore.Qt.WA_DontShowOnScreen)
    container.show()
    slider = container.widgets()[0]
    start = QtCore.QPoint(10, 40)

    def drag():
        """
        Drags up, past the end, and then back to where it began.

        """
        QtTest.QTest.mousePress(slider, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, start)
        QtTest.QTest.mouseMove(slider, start - QtCore.QPoint(0, 100))
        assert np.allclose(skin.weights_for([1, 3], bones), [[1, 0, 0], [0, 0.2, 0.8]])
        assert not skinned_alive.undo_stack().can_undo
        QtTest.QTest.mouseMove(slider, start - QtCore.QPoint(0, 50))
        assert np.allclose(skin.weights_for([1], bones), [[0.75, 0.25, 0]])
        QtTest.QTest.mouseMove(slider, start)
        QtTest.QTest.mouseRelease(slider, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, start)

    assert check_undo(drag, skin.item()) == 1
    assert np.allclose(skin.weights_for([1, 3], bones), [[0.5, 0.5, 0], [0, 0.2, 0.8]])
    assert scene.said(KINDS.PARTIAL).startswith("Skin lerp at first 50% second 50%, 1 held back")
    assert slider.value() == 0.5


# ----------------------------------------------------------------------------------------------------------------------
def test_clicking_the_lerp_slider(scene, lerp):
    """
    A click without a drag gives half of each.

    """
    tool, skin, bones = lerp
    container = tool.ui()
    slider = container.widgets()[0]
    slider.click_event()
    assert np.allclose(skin.weights_for([1, 3], bones), [[0.5, 0.5, 0]] * 2)
    assert "first (none" not in slider.toolTip() and "vertex 2 of" in slider.toolTip()


# ----------------------------------------------------------------------------------------------------------------------
def test_lerp_refuses(app, scene, lerp):
    """
    It names what is missing. A mark is which vertex it is, so its weights are
    read when the drag begins. One whose mesh is deleted is forgotten.

    """
    tool, skin, bones = lerp
    mesh = tool.mark("Second")[0]
    scene.select({mesh: [1, 2]})
    tool.set_vertex(which="First")
    assert "not 2" in scene.said(KINDS.REFUSAL)

    skin.set_vertex_weights(0, [0, 1])
    assert tool.begin()
    tool.finish(first_share=0.0)
    assert np.allclose(skin.weights_for([1], bones), [[0, 0, 1]])

    scene.select({})
    assert not tool.begin()
    assert "Select" in scene.said(KINDS.REFUSAL)

    tool.mark("First")[0].delete()
    assert not tool.begin()
    assert "first vertex can no longer be used" in scene.said(KINDS.REFUSAL)
    assert not tool.begin()
    assert scene.said(KINDS.REFUSAL) == "Right-click the slider to set the first vertex"


# ----------------------------------------------------------------------------------------------------------------------
def test_the_lerp_menu(scene, lerp):
    """
    What can not be chosen is greyed out and says why.

    """
    tool, skin, bones = lerp
    menu = tool._create_menu()
    labels = [action.text() for action in menu.actions() if action.text()]
    assert labels[0] == "Set First Vertex (select one skinned vertex)"
    assert labels[2:] == ["Clear First Vertex", "Clear Second Vertex"]
    menu.actions()[3].trigger()
    assert tool.mark("First") is None and tool.mark("Second") is not None


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "identifier",
    ["copy_paste_weights", "seam_copy", "forward_flood", "tube_skin", "skin_lerp"],
)
def test_every_button_has_a_name_and_an_icon(app, identifier):
    """
    A tool gives a widget with and without a domain.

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
