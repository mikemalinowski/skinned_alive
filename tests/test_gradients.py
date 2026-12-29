"""
Flood Line and Gradient Stroke, and how both share weight along the selected bones.
"""
import types

import numpy as np
import pytest
from Qt import QtWidgets

offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack, check_undo
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind
SIZE = 200


# ----------------------------------------------------------------------------------------------------------------------
class Grid:
    """
    A grid of 11 by 5 vertices, seen from +Z. Its columns are further apart along x the
    further they are, so that its edges are uneven. All of it is on the first bone.
    """

    COLUMNS = np.array([0, 1, 2, 3, 4, 5, 6.5, 8, 10, 12, 15], dtype=np.float64)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Builds the scene and a viewport.

        Args:
            app: The app.

        """
        self.app = app
        self.messages = []
        app.message_sent.connect(self.messages.append)
        with skinned_alive.undo_suspended():
            self.bones = []
            for name in ("base", "a", "b", "c"):
                bone = app.scene().add_item("bone")
                bone.set_name(name)
                bone.set_position([500.0, 0.0, 0.0])
                self.bones.append(bone)
            self.mesh, self.skin = self.add_mesh(name="grid")
        skinned_alive.undo_stack().clear()
        self.viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(SIZE, SIZE), pixel_ratio=1))
        self.viewport.navigation.frame(middle=[7.5, 2.0, 0.0], radius=9.0, view_direction=(0.0, 0.0, -1.0))
        self.viewport.navigation.look_along([0.0, 0.0, 1.0])
        self.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def add_mesh(self, name):
        """
        Adds a grid with a shell of its own beside it.

        Args:
            name: The name of the mesh.

        Returns:
            The mesh item and the skin trait.

        """
        mesh = self.app.scene().add_item("mesh")
        mesh.set_name(name)
        positions = [
            [float(x), float(y), 0.0]
            for y in range(5)
            for x in self.COLUMNS
        ]
        faces = [
            [y * 11 + x, y * 11 + x + 1, y * 11 + x + 12, y * 11 + x + 11]
            for y in range(4)
            for x in range(10)
        ]
        positions += [[0.0, 9.0, 0.0], [1.0, 9.0, 0.0], [1.0, 9.5, 0.0]]
        mesh.set_faces(positions, [*faces, [55, 56, 57]])
        item = self.app.scene().add_item("skin")
        add_to_stack(mesh=mesh, deformer=item)
        for bone in self.bones:
            item.add_bone(bone)
        item.set_weights([[1.0, 0.0, 0.0, 0.0]] * 58)
        return mesh, item.trait("skin")

    # ------------------------------------------------------------------------------------------------------------------
    def draw(self):
        """
        Draws a frame.

        """
        self.viewport.sync()
        self.viewport.canvas.draw()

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
    def pick(self, vertex, mesh=None, modifier=skinned_alive.SelectionModifier.REPLACE):
        """
        Selects one vertex as a click does.

        Args:
            vertex: The vertex.
            mesh: The mesh, or None for the first.
            modifier: How to combine it.

        """
        self.app.selection().select("vertices", {mesh or self.mesh: [vertex]}, modifier)

    # ------------------------------------------------------------------------------------------------------------------
    def line(self, *vertices):
        """
        Builds a flood line.

        Args:
            *vertices: The vertices to add.

        Returns:
            The tool.

        """
        tool = self.app.tool("flood_line")
        for vertex in vertices:
            self.pick(vertex)
            tool.add()
        return tool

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

    # ------------------------------------------------------------------------------------------------------------------
    def row(self, row=2, skin=None):
        """
        Gives the weights of one row of the grid.

        Args:
            row: Which row.
            skin: The skin, or None for the first.

        Returns:
            The weights by column and bone.

        """
        return (skin or self.skin).weights_for(np.arange(row * 11, row * 11 + 11), self.bones)

    # ------------------------------------------------------------------------------------------------------------------
    def pixel(self, x, y=2.0):
        """
        Gives where a point is on the screen.

        Args:
            x: Its position along x.
            y: Its position along y.

        Returns:
            The position in pixels.

        """
        screen, _ = skinned_alive.library("screen_space").to_screen(self.viewport, [[x, y, 0.0]])
        return screen[0]

    # ------------------------------------------------------------------------------------------------------------------
    def send(self, name, position, button=1, modifiers=()):
        """
        Sends a pointer event to the gradient stroke.

        Args:
            name: down, move or up.
            position: The position in pixels.
            button: The button.
            modifiers: The modifiers held.

        """
        handler = getattr(self.app.tool("gradient_stroke")._session, f"on_pointer_{name}")
        handler(types.SimpleNamespace(x=position[0], y=position[1], button=button, modifiers=modifiers))
        self.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def stroke(self, start, end):
        """
        Draws a gradient stroke.

        Args:
            start: Where it starts, in pixels.
            end: Where it ends.

        """
        self.app.tool("gradient_stroke").start(viewport=self.viewport)
        self.send("down", start)
        self.send("move", end)
        self.send("up", end)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def grid(app):
    """
    Gives the scene.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return Grid(app=app)


# -- Sharing
# ----------------------------------------------------------------------------------------------------------------------
def test_shares():
    """
    The example of the spec, every curve at its ends and middle, and a place on a bone.

    """
    painting = skinned_alive.library("painting")
    np.testing.assert_allclose(painting.gradient_shares([0.4], 3, "smooth"), [[0.104, 0.896, 0.0]])
    np.testing.assert_allclose(painting.gradient_shares([-1, 0.5, 2], 3, "linear"), np.eye(3))
    middles = {"linear": 0.5, "smooth": 0.5, "smoother": 0.5, "ease_in": 0.125, "ease_out": 0.875, "step": 1.0}
    assert set(middles) == set(painting.CURVES)
    for curve, middle in middles.items():
        shares = painting.gradient_shares([0.0, 0.5, 1.0], 2, curve)
        np.testing.assert_allclose(shares[:, 1], [0.0, middle, 1.0])


# -- Flood line
# ----------------------------------------------------------------------------------------------------------------------
def test_flood_line_is_even_over_distance(grid):
    """
    Uneven edges give an even gradient, only the vertices on the line are written, and
    it is one step.

    """
    tool = grid.line(22, 32)
    assert tool.route().tolist() == list(range(22, 33))
    grid.app.selection().select("bones", [grid.bones[1], grid.bones[2]])
    grid.choose("flood_line.curve", "linear")
    skinned_alive.undo_stack().clear()
    assert check_undo(tool.flood, grid.skin.item()) == 1
    np.testing.assert_allclose(grid.row()[:, 2], grid.COLUMNS / 15.0, atol=1e-6)
    np.testing.assert_allclose(grid.row()[:, :1], 0.0, atol=1e-6)
    np.testing.assert_allclose(grid.row(row=1)[:, 0], 1.0)
    assert grid.said(KINDS.SUCCESS) == "Flooded a line of 11 vertices with 2 bones"


# ----------------------------------------------------------------------------------------------------------------------
def test_flood_line_ignores_the_pose_and_the_camera(grid):
    """
    Posing the mesh and moving the camera between picks changes nothing.

    """
    tool = grid.line(22)
    with skinned_alive.undo_suspended():
        grid.mesh.add_layer("pose")
        grid.mesh.set_scale([1.0, 40.0, 1.0], layer_name="pose")
        grid.bones[0].add_layer("pose")
        grid.bones[0].set_euler_rotation([0.0, 70.0, 20.0], layer_name="pose")
    grid.viewport.navigation.look_along([1.0, 0.2, 0.4])
    grid.draw()
    grid.line(32)
    assert tool.route().tolist() == list(range(22, 33))
    grid.app.selection().select("bones", [grid.bones[1], grid.bones[2]])
    grid.choose("flood_line.curve", "linear")
    tool.flood()
    np.testing.assert_allclose(grid.row()[:, 2], grid.COLUMNS / 15.0, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_flood_line_refuses_picks(grid):
    """
    A vertex on another shell or mesh, the last one again, and several at once are all
    refused, leaving the line as it was.

    """
    with skinned_alive.undo_suspended():
        other, _ = grid.add_mesh(name="other")
        bare = grid.app.scene().add_item("mesh")
        bare.set_faces([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    tool = grid.app.tool("flood_line")
    tool.add()
    assert "Click one vertex" in grid.said(KINDS.REFUSAL)
    grid.pick(0, mesh=bare)
    tool.add()
    assert "no skin" in grid.said(KINDS.REFUSAL)

    grid.line(0, 3)
    grid.pick(56)
    tool.add()
    assert "No edges join" in grid.said(KINDS.REFUSAL)
    grid.pick(3)
    tool.add()
    assert "already the end" in grid.said(KINDS.REFUSAL)
    grid.pick(4, mesh=other)
    tool.add()
    assert "The line is on grid" in grid.said(KINDS.REFUSAL)
    grid.app.selection().select("vertices", {grid.mesh: [5, 6]})
    tool.add()
    assert "Click one vertex" in grid.said(KINDS.REFUSAL)
    assert tool.picks() == [0, 3]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_last_pick(grid):
    """
    A shift-click gives the vertex it added, though it is not the last by its id.

    """
    tool = grid.app.tool("flood_line")
    grid.pick(9)
    grid.pick(4, modifier=skinned_alive.SelectionModifier.TOGGLE)
    assert tool.last_pick() == (grid.mesh, 4)
    grid.pick(4, modifier=skinned_alive.SelectionModifier.TOGGLE)
    assert tool.last_pick() == (grid.mesh, 9)


# ----------------------------------------------------------------------------------------------------------------------
def test_back_and_clear(grid):
    """
    Back takes one pick off at a time until there is no line. None of it is recorded.

    """
    tool = grid.line(0, 3, 14)
    steps = len(skinned_alive.undo_stack().undo_labels)
    tool.back()
    assert tool.picks() == [0, 3] and tool.route().tolist() == [0, 1, 2, 3]
    tool.back()
    assert tool.picks() == [0] and tool.route().tolist() == [0]
    tool.back()
    assert tool.picks() == [] and not len(tool.route())
    tool.back()
    grid.said(KINDS.REFUSAL)
    grid.line(0, 3)
    tool.clear()
    assert tool.picks() == []
    assert len(skinned_alive.undo_stack().undo_labels) <= steps + 2


# ----------------------------------------------------------------------------------------------------------------------
def test_flooding_again(grid):
    """
    The line is kept, so it can be undone and flooded with another curve.

    """
    tool = grid.line(22, 32)
    grid.app.selection().select("bones", [grid.bones[1], grid.bones[2]])
    tool.flood()
    smooth = grid.row()[:, 2]
    skinned_alive.undo()
    grid.choose("flood_line.curve", "step")
    tool.flood()
    assert set(grid.row()[:, 2].tolist()) == {0.0, 1.0}
    assert not np.allclose(smooth, grid.row()[:, 2])


# ----------------------------------------------------------------------------------------------------------------------
def test_a_line_which_crosses_itself(grid):
    """
    A vertex which is passed twice takes the middle of its places, and is counted.

    """
    tool = grid.line(22, 25, 22)
    grid.app.selection().select("bones", [grid.bones[1], grid.bones[2]])
    grid.choose("flood_line.curve", "linear")
    tool.flood()
    np.testing.assert_allclose(grid.row()[:4, 2], 0.5, atol=1e-6)
    assert "3 on the line more than once" in grid.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_flood_line_refuses_to_flood(grid):
    """
    It needs two picks, two bones and a mesh which can be seen.

    """
    tool = grid.line(0)
    tool.flood()
    assert "two vertices" in grid.said(KINDS.REFUSAL)
    grid.line(3)
    grid.app.selection().select("bones", [grid.bones[1]])
    tool.flood()
    assert "two or more bones" in grid.said(KINDS.REFUSAL)
    grid.app.selection().select("bones", grid.bones[1:3])
    grid.mesh.set_visibility(False)
    tool.flood()
    assert "hidden" in grid.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", ["delete", "vertices"])
def test_the_line_is_dropped(grid, change):
    """
    It goes with its mesh, or when the number of vertices changes, and says so at the
    next frame.

    Args:
        grid: The scene.
        change: What happens to the mesh.

    """
    tool = grid.line(0, 3)
    grid.draw()
    if change == "delete":
        grid.mesh.delete()
    else:
        grid.mesh.add_vertex([0.0, 0.0, 5.0])
    grid.draw()
    assert tool.picks() == []
    assert "The line was dropped" in grid.said(KINDS.PARTIAL)
    assert not any(child.visible for child in grid.viewport.interaction_drawn.children)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_line_is_drawn(grid):
    """
    It shows over the mesh with a tick for each bone, on the posed surface, and goes when
    it is cleared.

    """
    before = np.asarray(grid.viewport.canvas.draw()).copy()
    tool = grid.line(22, 32)
    grid.app.selection().select("bones", grid.bones[1:])
    grid.app.selection().clear("vertices")
    grid.draw()
    drawing = tool._drawings[grid.viewport]
    assert drawing._ticks.visible
    ticks = drawing._ticks.geometry.positions.data.reshape(3, 2, 3)
    np.testing.assert_allclose(ticks.mean(axis=1)[:, 0], [0.0, 7.5, 15.0], atol=1e-3)
    np.testing.assert_allclose(ticks[:, 0, 0], ticks[:, 1, 0], atol=1e-3)
    x, y = grid.pixel(7.0).astype(int)
    after = np.asarray(grid.viewport.canvas.draw())
    assert tuple(after[y, x, :3]) != tuple(before[y, x, :3])

    tool.clear()
    assert not any(child.visible for child in grid.viewport.interaction_drawn.children)
    assert "Line: none" in tool.description()


# ----------------------------------------------------------------------------------------------------------------------
def test_another_scene_forgets_the_line(grid):
    """
    The line goes, and picks in the new scene are still noticed.

    """
    tool = grid.line(0, 3)
    grid.app.new()
    assert tool.picks() == [] and tool.last_pick() is None
    mesh = grid.app.scene().add_item("mesh")
    mesh.set_faces([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    grid.pick(1, mesh=mesh)
    assert tool.last_pick() == (mesh, 1)


# -- Gradient stroke
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stroke(grid):
    """
    Gives the scene with one row and two bones selected, and a linear curve.

    Args:
        grid: The scene.

    """
    grid.app.selection().select("vertices", {grid.mesh: list(range(22, 33))})
    grid.app.selection().select("bones", grid.bones[1:3])
    grid.choose("gradient_stroke.curve", "linear")
    skinned_alive.undo_stack().clear()
    return grid


# ----------------------------------------------------------------------------------------------------------------------
def test_gradient_stroke(stroke):
    """
    Half way along has half of each bone, those beyond the ends are wholly the end
    bones', and it is one step after which the tool is off.

    """
    tool = stroke.app.tool("gradient_stroke")

    def draw_line():
        """
        Draws from x of 2 to x of 8, away from the vertices.

        """
        stroke.stroke(stroke.pixel(2.0, 0.0), stroke.pixel(8.0, 0.0))

    assert check_undo(draw_line, stroke.skin.item()) == 1
    expected = np.clip((stroke.COLUMNS - 2.0) / 6.0, 0.0, 1.0)
    np.testing.assert_allclose(stroke.row()[:, 2], expected, atol=1e-3)
    assert stroke.row()[5, 1] == pytest.approx(0.5, abs=1e-3)
    assert not tool.is_running()
    assert stroke.said(KINDS.SUCCESS) == "Weighted 11 vertices along 2 bones"


# ----------------------------------------------------------------------------------------------------------------------
def test_drawing_backwards_reverses_it(stroke):
    """
    The first bone is always where the line starts.

    """
    stroke.stroke(stroke.pixel(1.0), stroke.pixel(9.0))
    forwards = stroke.row()
    stroke.stroke(stroke.pixel(9.0), stroke.pixel(1.0))
    np.testing.assert_allclose(stroke.row()[:, [2, 1]], forwards[:, [1, 2]], atol=1e-3)


# ----------------------------------------------------------------------------------------------------------------------
def test_within_the_chosen_bones(stroke):
    """
    Weight on the others is unchanged, and a vertex with none on the chosen is left alone.

    """
    weights = np.tile([0.4, 0.6, 0.0, 0.0], (58, 1))
    weights[22] = [1.0, 0.0, 0.0, 0.0]
    with skinned_alive.undo_suspended():
        stroke.skin.set_weights(weights)
    stroke.choose("gradient_stroke.blend", "within")
    stroke.stroke(stroke.pixel(0.0), stroke.pixel(15.0))
    np.testing.assert_allclose(stroke.row()[0], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(stroke.row()[1:, 0], 0.4, atol=1e-5)
    np.testing.assert_allclose(stroke.row()[1:, 2], 0.6 * stroke.COLUMNS[1:] / 15.0, atol=1e-3)
    assert "1 with no weight on the bones left alone" in stroke.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_cancelling_a_stroke(stroke):
    """
    A right-click or escape during a drag writes nothing and stops. A press which does
    not move leaves it on.

    """
    tool = stroke.app.tool("gradient_stroke")
    tool.start(viewport=stroke.viewport)
    stroke.send("down", stroke.pixel(1.0))
    stroke.send("up", stroke.pixel(1.0) + 1.0)
    assert tool.is_running()

    stroke.send("down", stroke.pixel(1.0))
    stroke.send("move", stroke.pixel(9.0))
    assert tool._session.line.visible
    stroke.send("down", stroke.pixel(9.0), button=2)
    assert not tool.is_running()

    tool.start(viewport=stroke.viewport)
    stroke.send("down", stroke.pixel(1.0))
    stroke.send("move", stroke.pixel(9.0))
    assert stroke.viewport.handle_interaction_key("ctrl+z")
    assert stroke.viewport.handle_interaction_key("escape")
    assert not tool.is_running() and not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_what_a_stroke_leaves_alone(stroke):
    """
    Hidden meshes and vertices behind the camera are counted.

    """
    with skinned_alive.undo_suspended():
        hidden, hidden_skin = stroke.add_mesh(name="hidden")
        hidden.set_visibility(False)
        behind, behind_skin = stroke.add_mesh(name="behind")
        behind.set_vertex_position(22, [0.0, 0.0, 5000.0])
        stroke.app.selection().select("vertices", {stroke.mesh: [22], hidden: [22, 23], behind: [22]})
    stroke.stroke(stroke.pixel(5.0), stroke.pixel(9.0))
    text = stroke.said(KINDS.PARTIAL)
    assert text.startswith("Weighted 1 vertex along 2 bones")
    assert "2 on hidden meshes" in text and "1 behind the camera" in text
    assert hidden_skin.weights_array()[22, 0] == behind_skin.weights_array()[22, 0] == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_a_stroke_follows_the_pose(stroke):
    """
    It goes by where the vertices are seen.

    """
    with skinned_alive.undo_suspended():
        stroke.bones[0].add_layer("pose")
        stroke.bones[0].set_position([3.0, 0.0, 0.0], layer_name="pose")
    stroke.draw()
    stroke.stroke(stroke.pixel(3.0), stroke.pixel(13.0))
    np.testing.assert_allclose(stroke.row()[:, 2], np.clip(stroke.COLUMNS / 10.0, 0, 1), atol=1e-3)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_stroke_refuses(stroke):
    """
    It says what is missing when the button goes down, and stays on so it can be fixed.

    """
    tool = stroke.app.tool("gradient_stroke")
    stroke.app.selection().select("bones", stroke.bones[1:2])
    tool.start(viewport=stroke.viewport)
    stroke.send("down", stroke.pixel(1.0))
    assert "two or more bones" in stroke.said(KINDS.REFUSAL) and tool.is_running()
    stroke.app.selection().clear("vertices")
    stroke.send("down", stroke.pixel(1.0))
    assert "skinned vertices" in stroke.said(KINDS.REFUSAL)
    tool.toggle()
    assert not tool.is_running()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["flood_line", "gradient_stroke"])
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
