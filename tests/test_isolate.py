"""
Isolating the selection, and that drawing, selecting and painting all leave out what is
hidden. They ask the mesh for it, so most of this hides vertices without the tool.
"""
import numpy as np
import pytest
from Qt import QtWidgets

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack
from skinned_alive.ui.rich_tool_tips import PAGE
from skinned_alive.ui.widgets import library

# -- How many vertices there are along each side of the sheet
SIDE = 6

# -- How wide and high the viewport is, with room beside the sheet for its camera control
SIZE = 800

# -- The vertices of the four quads in its lower left corner, which are faces 0, 1, 5, 6
CORNER = [0, 1, 2, 6, 7, 8, 12, 13, 14]
CORNER_FACES = [0, 1, 5, 6]


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    A sheet of quads facing +Z with a skin, seen by an offscreen viewport, and a chain
    of three bones beside it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Builds it.

        Args:
            app: The app.

        """
        self.app = app
        self.tool = app.tool("isolate")
        self.messages = []
        app.message_sent.connect(self.messages.append)
        with skinned_alive.undo_suspended():
            self.mesh = app.scene().add_item("mesh")
            self.mesh.set_faces(
                [[float(x), float(y), 0.0] for y in range(SIDE) for x in range(SIDE)],
                [
                    [y * SIDE + x, y * SIDE + x + 1, (y + 1) * SIDE + x + 1, (y + 1) * SIDE + x]
                    for y in range(SIDE - 1)
                    for x in range(SIDE - 1)
                ],
            )
            self.bones = []
            for index in range(3):
                bone = app.scene().add_item("bone")
                if self.bones:
                    bone.set_parent(self.bones[-1])
                bone.set_position([0.0, 1.0, 0.0] if index else [7.0, 0.0, 0.0])
                self.bones.append(bone)
            skin = app.scene().add_item("skin")
            add_to_stack(mesh=self.mesh, deformer=skin)
            for bone in self.bones[:2]:
                skin.add_bone(bone)
            skin.set_weights([[1.0, 0.0]] * SIDE * SIDE)
        self.skin = skinned_alive.library("skinning").skins_on_mesh(mesh=self.mesh)[0]
        skinned_alive.undo_stack().clear()

        self.viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(SIZE, SIZE), pixel_ratio=1))
        self.viewport.navigation.frame(middle=[3.5, 2.5, 0.0], radius=5.0, view_direction=(0.0, 0.0, -1.0))
        self.viewport.navigation.look_along([0.0, 0.0, 1.0])
        self.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def draw(self):
        """
        Draws a frame.

        """
        self.viewport.sync()
        self.viewport.canvas.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def drawable(self, identifier="mesh"):
        """
        Gives a drawable of the sheet.

        Args:
            identifier: Which.

        Returns:
            The drawable.

        """
        return self.viewport.drawable(item=self.mesh, identifier=identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def pixel(self, x, y):
        """
        Gives where a point of the sheet is on the screen.

        Args:
            x: Its position along x.
            y: Its position along y.

        Returns:
            The position in pixels.

        """
        positions, _ = skinned_alive.library("screen_space").to_screen(
            viewport=self.viewport,
            positions=[[x, y, 0.0]],
        )
        return tuple(map(float, positions[0]))

    # ------------------------------------------------------------------------------------------------------------------
    def picked(self, x, y):
        """
        Gives which drawable is in front at a point of the sheet.

        Args:
            x: Its position along x.
            y: Its position along y.

        Returns:
            The identifier, or None if nothing of a drawable is there.

        """
        info = self.viewport.renderer.get_pick_info(self.pixel(x, y))
        drawable = self.viewport.drawable_for_world_object(world_object=info.get("world_object"))
        return drawable.identifier if drawable is not None else None

    # ------------------------------------------------------------------------------------------------------------------
    def send(self, event_type, position, button=1):
        """
        Sends one event through the canvas.

        Args:
            event_type: Such as "pointer_down".
            position: The x and the y.
            button: The button.

        """
        self.viewport.canvas.submit_event(
            {
                "event_type": event_type,
                "x": position[0],
                "y": position[1],
                "button": button,
                "buttons": () if event_type == "pointer_up" else (button,),
                "modifiers": (),
            },
        )
        self.viewport.canvas._events.flush()

    # ------------------------------------------------------------------------------------------------------------------
    def drag(self, start, end, button=1):
        """
        Drags a box.

        Args:
            start: The point it starts at.
            end: The opposite corner.
            button: The button.

        """
        self.app.tool("select").region_mode = "box"
        self.send("pointer_down", self.pixel(*start), button=button)
        self.send("pointer_move", self.pixel(*end), button=button)
        self.send("pointer_up", self.pixel(*end), button=button)
        self.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def selected(self):
        """
        Gives the selected vertices of the sheet.

        Returns:
            The vertex ids.

        """
        return [int(vertex) for vertex in self.app.selection().get("vertices").get(self.mesh, [])]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(app):
    """
    Gives the scene.

    Args:
        app: The app.

    Returns:
        The Scene.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return Scene(app=app)


# -- What the traits hold
# ----------------------------------------------------------------------------------------------------------------------
def test_a_face_needs_all_of_its_vertices(scene):
    """
    Three of its four are not enough. It is not an undo step, and does not count as the
    shape changing.

    """
    mesh = scene.mesh.trait("mesh")
    heard = []
    on_changed = lambda *args: heard.append("changed")  # noqa: E731
    on_visibility = lambda *args: heard.append("visibility")  # noqa: E731
    mesh.changed.connect(on_changed)
    mesh.shape_changed.connect(on_changed)
    mesh.vertex_visibility_changed.connect(on_visibility)

    assert not mesh.has_hidden_vertices() and mesh.face_visibility().all()
    mesh.set_visible_vertices([*CORNER, 3, 9])
    assert np.flatnonzero(mesh.face_visibility()).tolist() == [0, 1, 2, 5, 6]
    mesh.set_visible_vertices([0, 1, 6])
    assert not mesh.face_visibility().any()
    assert np.flatnonzero(mesh.vertex_visibility()).tolist() == [0, 1, 6]
    mesh.set_visible_vertices(range(SIDE * SIDE))
    assert not mesh.has_hidden_vertices()
    mesh.set_visible_vertices(None)

    assert heard == ["visibility"] * 3
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_only_other_faces_show_everything(scene):
    """
    Moving vertices leaves the rest hidden, and so does undoing it. New vertices or
    faces do not, as an id may then be another vertex.

    """
    mesh = scene.mesh.trait("mesh")
    mesh.set_visible_vertices(CORNER)
    mesh.set_vertex_position(0, [0.0, 0.0, 1.0])
    mesh.set_vertex_positions(mesh.get_vertex_positions())
    mesh.compute_normals()
    skinned_alive.undo()
    skinned_alive.undo()
    assert mesh.has_hidden_vertices()

    mesh.add_vertex([9.0, 9.0, 0.0])
    assert not mesh.has_hidden_vertices()
    mesh.set_visible_vertices(CORNER)
    skinned_alive.undo()
    assert not mesh.has_hidden_vertices()


# ----------------------------------------------------------------------------------------------------------------------
def test_hidden_for_now_is_apart_from_what_the_user_chose(scene):
    """
    Showing it again does not show what the user has hidden, and it is never saved.

    """
    bone = scene.bones[0].trait("default")
    bone.set_temporarily_hidden(True)
    assert bone.visibility() and not bone.is_drawable()
    assert bone.serialise()["visibility"] is True
    assert not skinned_alive.undo_stack().can_undo

    bone.set_visibility(False)
    bone.set_temporarily_hidden(False)
    assert not bone.is_drawable()


# -- What is drawn
# ----------------------------------------------------------------------------------------------------------------------
def test_only_visible_faces_are_drawn(scene):
    """
    There is nothing to click where a face is hidden, and the vertex of a click on
    another is still right. All of it comes back.

    """
    scene.viewport.display_settings.set(key="mesh.vertices", value=False)
    scene.draw()
    assert scene.picked(0.5, 0.5) == scene.picked(4.5, 4.5) == "mesh"

    # -- Those furthest from the first, so that a wrong triangle number would show
    far = [SIDE * SIDE - 1 - vertex for vertex in CORNER]
    scene.mesh.set_visible_vertices(far)
    scene.draw()
    assert scene.picked(0.5, 0.5) is None
    assert scene.picked(4.5, 4.5) == "mesh"
    info = scene.viewport.renderer.get_pick_info(scene.pixel(4.8, 4.9))
    assert scene.drawable().vertex_from_pick(info) == SIDE * SIDE - 1

    scene.mesh.set_visible_vertices(None)
    scene.draw()
    assert scene.picked(0.5, 0.5) == "mesh"


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("surface", ["mesh.shaded", "mesh.wireframe", "mesh.weight_bands", "mesh.bone_colours"])
def test_every_surface_leaves_out_hidden_faces(scene, surface):
    """
    Also when it is chosen while something is hidden.

    Args:
        scene: The scene.
        surface: The surface.

    """
    scene.viewport.display_settings.set(key="mesh.vertices", value=False)
    scene.mesh.set_visible_vertices(CORNER)
    scene.viewport.display_settings.set(key="mesh.surface", value=surface)
    scene.draw()
    assert scene.drawable(surface) is not None
    assert scene.picked(0.5, 0.5) == "mesh"
    assert scene.picked(4.5, 4.5) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_edges_and_points_leave_out_what_is_hidden(scene):
    """
    An edge is drawn with either of its faces, and a point with its vertex.

    """
    settings = scene.viewport.display_settings
    settings.set(key="mesh.edges", value="mesh.polygon_edges")
    settings.set(key="mesh.surface", value="mesh.wireframe")
    settings.set(key="mesh.vertices", value=True)
    scene.skin.set_vertices_locked(np.array([0, 35]), True)
    scene.draw()

    def counts():
        """
        Counts the edges, the points and the marks of locked vertices.

        Returns:
            How many there are of each.

        """
        return (
            scene.drawable("mesh.polygon_edges").line.geometry.positions.nitems // 2,
            scene.drawable("mesh.wireframe").edges.world_object.geometry.positions.nitems // 2,
            scene.drawable("mesh.vertices").vertex_points.geometry.positions.nitems,
            scene.drawable("mesh.locked_vertices").points.geometry.positions.nitems,
        )

    whole = counts()
    assert whole == (60, 60, 36, 2)
    scene.mesh.set_visible_vertices(CORNER)
    scene.draw()
    assert counts() == (12, 12, 9, 1)

    # -- With no face there is no edge, but the vertices are still there
    scene.mesh.set_visible_vertices([0, 14])
    scene.draw()
    assert not scene.drawable("mesh.polygon_edges").line.visible
    assert scene.drawable("mesh.vertices").vertex_points.geometry.positions.nitems == 2

    scene.mesh.set_visible_vertices(None)
    scene.draw()
    assert counts() == whole


# ----------------------------------------------------------------------------------------------------------------------
def test_marks_of_vertices_over_the_limit_are_hidden(scene):
    """
    Only those at visible vertices are drawn.

    """
    scene.viewport.display_settings.set(key="mesh.vertex_marks", value="mesh.bones_per_vertex")
    scene.draw()
    drawable = scene.drawable("mesh.bones_per_vertex")
    drawable._flagged = np.array([0, 1, 35])
    scene.mesh.set_visible_vertices(CORNER)
    scene.draw()
    assert drawable.points.geometry.positions.nitems == 2


# ----------------------------------------------------------------------------------------------------------------------
def test_a_mesh_with_every_vertex_hidden(scene):
    """
    Nothing of it is drawn, and a deformer can still move it.

    """
    scene.mesh.set_visible_vertices([])
    scene.draw()
    assert scene.picked(0.5, 0.5) is None
    scene.bones[0].set_position([8.0, 0.0, 0.0])
    scene.draw()
    assert scene.picked(1.5, 0.5) is None


# -- Selecting and painting
# ----------------------------------------------------------------------------------------------------------------------
def test_a_point_is_still_its_own_vertex(scene):
    """
    The points which are left are not numbered as the vertices are.

    """
    scene.viewport.display_settings.set(key="mesh.vertices", value=True)
    scene.mesh.set_visible_vertices([14, 28])
    scene.draw()
    for vertex in (14, 28):
        position = (vertex % SIDE, vertex // SIDE)
        assert scene.picked(*position) == "mesh.vertices"
        scene.send("pointer_down", scene.pixel(*position))
        scene.send("pointer_up", scene.pixel(*position))
        assert scene.selected() == [vertex]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("select_through", [False, True])
def test_a_drag_leaves_out_hidden_vertices(scene, select_through):
    """
    Whether or not it selects through.

    Args:
        scene: The scene.
        select_through: Whether it does.

    """
    scene.app.tool("select").select_through = select_through
    scene.mesh.set_visible_vertices(CORNER)
    scene.draw()
    scene.drag((-0.5, -0.5), (5.5, 5.5))
    assert scene.selected() == CORNER


# ----------------------------------------------------------------------------------------------------------------------
def test_a_double_click_leaves_out_hidden_vertices(scene):
    """
    It selects what can be seen of the surface.

    """
    scene.mesh.set_visible_vertices(CORNER)
    scene.draw()
    position = scene.pixel(1, 1)
    for event_type in ("pointer_down", "pointer_up", "pointer_down", "double_click", "pointer_up"):
        scene.send(event_type, position)
    assert scene.selected() == CORNER


# ----------------------------------------------------------------------------------------------------------------------
def test_a_drag_leaves_out_hidden_bones(scene):
    """
    Bones which are hidden for now are left out by the middle button.

    """
    scene.bones[1].trait("default").set_temporarily_hidden(True)
    scene.draw()
    scene.drag((6.5, -0.5), (7.5, 2.5), button=3)
    assert set(scene.app.selection().get("bones")) == {scene.bones[0], scene.bones[2]}


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("reach_hidden", [False, True])
def test_the_brush_leaves_out_hidden_vertices(scene, reach_hidden):
    """
    It does not land on a hidden face, and does not reach a hidden vertex from beside it.

    Args:
        scene: The scene.
        reach_hidden: Whether the brush reaches what is behind something.

    """
    for name, value in (
        ("radius", 1.2),
        ("falloff", "constant"),
        ("reach_hidden", reach_hidden),
        ("back_faces", True),
    ):
        preferences.set_preference(preference_id=f"internal.brush.{name}", value=value)
    scene.app.selection().select("bones", scene.bones[1])
    scene.mesh.set_visible_vertices(CORNER)
    scene.draw()

    tool = scene.app.tool("weight_brush")
    tool.start(viewport=scene.viewport)
    for point in ((4.5, 4.5), (1.9, 1.0)):
        for event_type in ("pointer_down", "pointer_up"):
            scene.send(event_type, scene.pixel(*point))
            scene.draw()
        painted = np.flatnonzero(scene.skin.weights_array()[:, 1]).tolist()
        assert painted == ([] if point[0] > 4.0 else [2, 7, 8, 14])
    tool.stop()


# -- The tool
# ----------------------------------------------------------------------------------------------------------------------
def test_isolating_vertices(scene):
    """
    What was selected stays visible whatever is selected next, and a second press shows
    everything. A mesh with nothing selected is hidden whole, and bones are left alone.

    """
    other = scene.app.scene().add_item("mesh")
    other.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    skinned_alive.undo_stack().clear()
    scene.app.selection().select("vertices", {scene.mesh: CORNER})
    skinned_alive.undo_stack().clear()

    scene.tool.toggle()
    assert scene.tool.is_isolated()
    scene.app.selection().clear(type_identifier="vertices")
    skinned_alive.undo_stack().clear()
    assert np.flatnonzero(scene.mesh.trait("mesh").face_visibility()).tolist() == CORNER_FACES
    assert not other.trait("mesh").vertex_visibility().any()
    assert all(bone.is_drawable() for bone in scene.bones)

    scene.tool.toggle()
    assert not scene.tool.is_isolated()
    assert not scene.mesh.trait("mesh").has_hidden_vertices()
    assert not other.trait("mesh").has_hidden_vertices()
    assert not skinned_alive.undo_stack().can_undo
    assert scene.messages == []


# ----------------------------------------------------------------------------------------------------------------------
def test_isolating_bones(scene):
    """
    With only bones ticked the mesh is left alone, and with both each hides its own.

    """
    preferences.set_preference(preference_id="internal.isolate.vertices", value=False)
    preferences.set_preference(preference_id="internal.isolate.bones", value=True)
    scene.app.selection().select("bones", scene.bones[1])
    scene.app.selection().select("vertices", {scene.mesh: CORNER})
    scene.tool.toggle()
    scene.draw()
    assert [bone.is_drawable() for bone in scene.bones] == [False, True, False]
    assert scene.viewport.drawable(item=scene.bones[0], identifier="bone") is None
    assert scene.viewport.drawable(item=scene.bones[1], identifier="bone") is not None
    assert not scene.mesh.trait("mesh").has_hidden_vertices()
    scene.tool.toggle()

    preferences.set_preference(preference_id="internal.isolate.vertices", value=True)
    scene.tool.toggle()
    assert [bone.is_drawable() for bone in scene.bones] == [False, True, False]
    assert scene.mesh.trait("mesh").has_hidden_vertices()
    scene.tool.toggle()
    assert all(bone.is_drawable() for bone in scene.bones)


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_refused(scene):
    """
    Nothing is hidden with nothing selected of what is ticked, with everything selected,
    or with nothing ticked.

    """
    scene.app.selection().select("bones", scene.bones[1])
    scene.tool.toggle()
    scene.app.selection().select("vertices", {scene.mesh: range(SIDE * SIDE)})
    scene.tool.toggle()
    preferences.set_preference(preference_id="internal.isolate.vertices", value=False)
    scene.tool.toggle()
    assert [message.kind for message in scene.messages] == [skinned_alive.MessageKind.REFUSAL] * 3
    assert not scene.tool.is_isolated()
    assert not scene.mesh.trait("mesh").has_hidden_vertices()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_bone_which_comes_back_is_shown(scene):
    """
    Undo can bring back a bone which was deleted while it was hidden, after everything
    else was shown.

    """
    preferences.set_preference(preference_id="internal.isolate.bones", value=True)
    scene.app.selection().select("bones", scene.bones[0])
    scene.tool.toggle()
    bone = scene.bones[2]
    bone.delete()
    scene.tool.toggle()
    skinned_alive.undo()
    assert bone in scene.app.scene().all_items()
    assert bone.is_drawable()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons(scene):
    """
    The first is down while something is isolated, also when the mesh shows itself, and
    the second lists the types with a tick by those which are hidden.

    """
    widget = scene.tool.ui()
    isolate, types = widget.widgets()
    assert widget.property(PAGE) == "isolate"
    assert not any(button.icon().isNull() for button in (isolate, types))

    scene.app.selection().select("vertices", {scene.mesh: CORNER})
    isolate.click()
    assert isolate.isChecked() and scene.tool.is_isolated()
    scene.mesh.add_vertex([9.0, 9.0, 0.0])
    assert not isolate.isChecked()

    types.click()
    popup = widget.findChild(library.OptionsPopup)
    ticks = popup.findChildren(QtWidgets.QCheckBox)
    assert [(tick.text(), tick.isChecked()) for tick in ticks] == [("Vertices", True), ("Bones", False)]
    ticks[1].click()
    assert popup.isVisible()
    assert preferences.get_preference(preference_id="internal.isolate.bones") is True
    popup.close()
    widget.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_new_scene_has_nothing_isolated(scene):
    """
    The button does not stay down for a scene which has gone.

    """
    scene.app.selection().select("vertices", {scene.mesh: CORNER})
    scene.tool.toggle()
    scene.app.new()
    assert not scene.tool.is_isolated()
