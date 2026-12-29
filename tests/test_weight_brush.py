"""
The weight brush, painting in a viewport which draws into an offscreen canvas.
"""
import types

import numpy as np
import pytest
from Qt import QtCore, QtGui, QtWidgets

offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack
from skinned_alive.ui.keys import KeyFilter
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind
SIZE = 200


# ----------------------------------------------------------------------------------------------------------------------
class Canvas:
    """
    A brush running over two grids, seen from +Z. Each is 10 units across with a
    vertex every unit, and they are at z = 1 and z = 0. All of both is on the first
    bone, and the second is selected.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Builds the scene and starts the brush.

        Args:
            app: The app.

        """
        self.app = app
        self.messages = []
        app.message_sent.connect(self.messages.append)
        with skinned_alive.undo_suspended():
            self.bones = [
                app.scene().add_item("bone")
                for _ in range(2)
            ]
            for bone in self.bones:
                bone.set_position([500.0, 0.0, 0.0])
            self.meshes = [
                self.grid(z=1.0),
                self.grid(z=0.0),
            ]
            app.selection().select("bones", self.bones[1])
        self.skins = [
            skinned_alive.library("skinning").skins_on_mesh(mesh=mesh)[0]
            for mesh in self.meshes
        ]
        skinned_alive.undo_stack().clear()

        self.viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(SIZE, SIZE), pixel_ratio=1))
        self.viewport.navigation.frame(middle=[5.0, 5.0, 0.5], radius=8.0, view_direction=(0.0, 0.0, -1.0))
        self.viewport.navigation.look_along([0.0, 0.0, 1.0])
        self.draw()

        self.tool = app.tool("weight_brush")
        self.choose("brush.radius", 1.2)
        self.choose("brush.falloff", "constant")
        self.tool.start(viewport=self.viewport)

    # ------------------------------------------------------------------------------------------------------------------
    def grid(self, z):
        """
        Adds one of the grids.

        Args:
            z: How high it is.

        Returns:
            The mesh item.

        """
        mesh = self.app.scene().add_item("mesh")
        mesh.set_faces(
            [
                [float(x), float(y), z]
                for y in range(11)
                for x in range(11)
            ],
            [
                [y * 11 + x, y * 11 + x + 1, y * 11 + x + 12, y * 11 + x + 11]
                for y in range(10)
                for x in range(10)
            ],
        )
        item = self.app.scene().add_item("skin")
        add_to_stack(mesh=mesh, deformer=item)
        for bone in self.bones:
            item.add_bone(bone)
        item.set_weights([[1.0, 0.0]] * 121)
        return mesh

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
        Stores a setting as the user would.

        Args:
            name: The preference without the start which hides it.
            value: The value.

        """
        preferences.set_preference(preference_id=f"internal.{name}", value=value)

    # ------------------------------------------------------------------------------------------------------------------
    def pixel(self, x, y, z=1.0):
        """
        Gives where a point is on the screen.

        Args:
            x: Its position along x.
            y: Its position along y.
            z: Its position along z.

        Returns:
            The position in pixels.

        """
        clip = self.viewport.camera.camera_matrix @ np.array([x, y, z, 1.0])
        width, height = self.viewport.renderer.logical_size
        return (clip[0] / clip[3] + 1.0) * 0.5 * width, (1.0 - clip[1] / clip[3]) * 0.5 * height

    # ------------------------------------------------------------------------------------------------------------------
    def send(self, name, x, y, button=1, modifiers=()):
        """
        Sends a pointer event to the brush, and draws.

        Args:
            name: down, move or up.
            x: The x position in pixels.
            y: The y position in pixels.
            button: The button.
            modifiers: The modifiers held.

        """
        handler = getattr(self.tool._session, f"on_pointer_{name}")
        handler(types.SimpleNamespace(x=x, y=y, button=button, modifiers=modifiers))
        self.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def mouse(self, event_type, x, y, button=1, held=None):
        """
        Sends a mouse event through the canvas, as the real mouse does, and draws.

        Args:
            event_type: Such as "pointer_down".
            x: The x position in pixels.
            y: The y position in pixels.
            button: The button.
            held: The buttons which are down, or None for only this one until its
                release.

        """
        if held is None:
            held = () if event_type == "pointer_up" else (button,)
        self.viewport.canvas.submit_event(
            {
                "event_type": event_type,
                "x": x,
                "y": y,
                "button": 0 if event_type == "pointer_move" else button,
                "buttons": held,
                "modifiers": (),
                "ntouches": 0,
                "touches": {},
                "time_stamp": 0.0,
            },
        )
        self.viewport.canvas._events.flush()
        self.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def stroke(self, *points, modifiers=()):
        """
        Paints a stroke through some points on the upper grid.

        Args:
            *points: The (x, y) positions in the world.
            modifiers: The modifiers held.

        """
        self.send("down", *self.pixel(*points[0]), modifiers=modifiers)
        for point in points[1:]:
            self.send("move", *self.pixel(*point), modifiers=modifiers)
        self.send("up", *self.pixel(*points[-1]), modifiers=modifiers)

    # ------------------------------------------------------------------------------------------------------------------
    def painted(self, grid=0):
        """
        Gives the weights of the painted bone.

        Args:
            grid: Which grid, where the upper is first.

        Returns:
            The weights by y and x.

        """
        return self.skins[grid].weights_array()[:, 1].reshape(11, 11)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def canvas(app):
    """
    Gives the running brush.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    result = Canvas(app=app)
    yield result
    result.tool.stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_press_dabs_and_a_stroke_is_one_undo(canvas):
    """
    A press paints everything within the radius, and a fast drag leaves an even line
    with no gaps. All of it is undone at once.

    Args:
        canvas: The brush.

    """
    canvas.send("down", *canvas.pixel(2, 5))
    expected = np.zeros((11, 11))
    expected[5, 1:4] = 1.0
    expected[[4, 6], 2] = 1.0
    np.testing.assert_allclose(canvas.painted(), expected)
    assert not skinned_alive.undo_stack().can_undo

    canvas.send("move", *canvas.pixel(8, 5))
    canvas.send("up", *canvas.pixel(8, 5))
    np.testing.assert_allclose(canvas.painted()[4:7, 2:9], np.ones((3, 7)))
    assert not canvas.painted()[[3, 7]].any()

    skinned_alive.undo()
    assert not canvas.painted().any()
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "falloff, expected",
    [("constant", 1.0), ("linear", 0.5), ("smooth", 0.5), ("soft", 0.75), ("sharp", 0.25)],
)
def test_falloff(canvas, falloff, expected):
    """
    Half way to the edge each falloff has the strength its curve gives, and the
    middle always has all of it.

    Args:
        canvas: The brush.
        falloff: The falloff.
        expected: The strength.

    """
    canvas.choose("brush.falloff", falloff)
    canvas.choose("brush.radius", 2.0)
    canvas.stroke((5, 5))
    assert canvas.painted()[5, 5] == pytest.approx(1.0, abs=0.01)
    assert canvas.painted()[5, 6] == pytest.approx(expected, abs=0.01)


# ----------------------------------------------------------------------------------------------------------------------
def test_reaching_hidden_surfaces(canvas):
    """
    The brush reaches the grid behind, unless Reach Hidden is off.

    Args:
        canvas: The brush.

    """
    canvas.choose("brush.reach_hidden", True)
    canvas.stroke((5, 5))
    assert canvas.painted(grid=1)[5, 5] == 1.0
    skinned_alive.undo()

    canvas.choose("brush.reach_hidden", False)
    canvas.stroke((5, 5))
    assert canvas.painted()[5, 4:7].all()
    assert not canvas.painted(grid=1).any()

    # -- The vertices on the outline of the grid can still be painted
    canvas.stroke((0.2, 0.2))
    assert canvas.painted()[0, 0] == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_back_faces(canvas):
    """
    With Reach Hidden on, what faces away is only painted with Back Faces on.

    Args:
        canvas: The brush.

    """
    canvas.choose("brush.reach_hidden", True)
    canvas.viewport.navigation.look_along([0.0, 0.0, -1.0])
    canvas.draw()
    canvas.stroke((5, 5, 0.0))
    assert not canvas.painted().any()

    canvas.choose("brush.back_faces", True)
    canvas.stroke((5, 5, 0.0))
    assert canvas.painted()[5, 5] == 1.0
    assert canvas.painted(grid=1)[5, 5] == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_selected_only(canvas):
    """
    Only selected vertices are painted, or anything once Selected Only is off.

    Args:
        canvas: The brush.

    """
    canvas.app.selection().select("vertices", {canvas.meshes[0]: [60]})
    canvas.stroke((5, 5))
    assert np.count_nonzero(canvas.painted()) == 1
    assert not canvas.painted(grid=1).any()

    canvas.choose("brush.selected_only", False)
    canvas.stroke((5, 5))
    assert np.count_nonzero(canvas.painted()) == 5


# ----------------------------------------------------------------------------------------------------------------------
def test_shift_smooths_and_ctrl_inverts(canvas):
    """
    Both leave the mode the user chose alone.

    Args:
        canvas: The brush.

    """
    canvas.stroke((5, 5))
    canvas.stroke((5, 5), modifiers=("Shift",))
    assert 0.0 < canvas.painted()[5, 6] < 1.0
    canvas.stroke((5, 5), modifiers=("Control",))

    # -- The middle one has all of its weight on the bone, with nothing to give it to
    np.testing.assert_allclose(canvas.painted()[5, 4:7], [0.0, 1.0, 0.0], atol=1e-6)
    assert skinned_alive.library("painting").settings().mode == "replace"


# ----------------------------------------------------------------------------------------------------------------------
def test_locked_vertices_turn_the_cursor_red(canvas):
    """
    A locked vertex never changes, and the circle shows that the dab was held back.

    Args:
        canvas: The brush.

    """
    canvas.skins[0].set_vertices_locked(vertices=[60], locked=True)
    canvas.send("down", *canvas.pixel(5, 5))
    assert canvas.painted()[5, 5] == 0.0
    assert canvas.painted()[5, 4] == 1.0
    assert canvas.tool._session.cursor._material.color.r > 0.9
    assert canvas.tool._session.cursor._material.color.g < 0.5
    canvas.send("move", *canvas.pixel(8, 8))
    canvas.send("up", *canvas.pixel(8, 8))
    assert canvas.tool._session.cursor._material.color.g > 0.5


# ----------------------------------------------------------------------------------------------------------------------
def test_painting_a_mask(canvas):
    """
    The mask is painted instead of the weights. On the base layer it is refused, and
    the circle is crossed out.

    Args:
        canvas: The brush.

    """
    canvas.choose("painting.target", "mask")
    canvas.choose("painting.value", 0.0)
    cursor = canvas.tool._session.cursor
    canvas.stroke((5, 5))
    assert canvas.messages[-1].kind is KINDS.REFUSAL
    assert cursor._cross.visible

    for skin in canvas.skins:
        skin.add_layer(layer_name="fix", layer_type="override")
        skin.set_active_layer("fix")
    canvas.stroke((5, 5))
    assert not cursor._cross.visible
    assert canvas.skins[0].layer_mask()[60] == 0.0
    assert not canvas.painted().any()
    skinned_alive.undo()
    assert not canvas.skins[0].has_painted_mask()


# ----------------------------------------------------------------------------------------------------------------------
def test_escape_cancels_a_stroke_then_stops(canvas):
    """
    The stroke is put back with nothing to undo. No other key does anything during
    one.

    Args:
        canvas: The brush.

    """
    canvas.send("down", *canvas.pixel(5, 5))
    assert canvas.app.handle_key("ctrl+z")
    assert canvas.painted().any()
    assert canvas.app.handle_key("escape")
    assert not canvas.painted().any()
    assert not skinned_alive.undo_stack().can_undo
    assert canvas.tool.is_running()
    assert canvas.app.handle_key("escape")
    assert not canvas.tool.is_running()


# ----------------------------------------------------------------------------------------------------------------------
def test_holding_the_key_changes_the_radius_and_strength(canvas):
    """
    150 pixels double the radius, and 400 are all of the strength. Neither is stored
    until the drag ends, the button shows it throughout, and nothing is painted.

    Args:
        canvas: The brush.

    """
    widget = canvas.tool.ui()
    x, y = canvas.pixel(5, 5)
    stored = []
    on_changed = stored.append
    preferences.Preferences.changed.connect(on_changed)
    try:
        canvas.app.handle_key("b")
        canvas.send("down", x, y)
        canvas.send("move", x + 150, y)
        assert button_of(widget, "Radius").value() == pytest.approx(2.4)
        assert canvas.tool._session.cursor.number.visible
        assert not stored
        canvas.send("up", x + 150, y)
        assert stored
        canvas.app.handle_key_up("b")
        assert canvas.tool.is_running()
        assert preferences.get_preference(preference_id="internal.brush.radius") == pytest.approx(2.4)
        assert not canvas.tool._session.cursor.number.visible

        canvas.app.handle_key("shift+b")
        canvas.send("down", x, y, modifiers=("Shift",))
        canvas.send("move", x - 100, y, modifiers=("Shift",))
        canvas.app.handle_key_up("shift+b")
        assert skinned_alive.library("painting").settings().strength == pytest.approx(0.75)
    finally:
        preferences.Preferences.changed.disconnect(on_changed)
    assert not canvas.painted().any()


# ----------------------------------------------------------------------------------------------------------------------
def test_keys_and_pointer_events_keep_their_order(canvas):
    """
    The canvas holds pointer events back until its next frame. A key pressed straight
    after a stroke must still come after the end of it.

    Args:
        canvas: The brush.

    """
    x, y = canvas.pixel(5, 5)

    def submit(name, button_x):
        canvas.viewport.canvas.submit_event(
            {
                "event_type": f"pointer_{name}",
                "x": button_x,
                "y": y,
                "button": 1,
                "buttons": (1,),
                "modifiers": (),
                "ntouches": 0,
                "touches": {},
                "time_stamp": 0,
            },
        )

    submit(name="down", button_x=x)
    submit(name="up", button_x=x)
    canvas.app.handle_key("b")
    assert canvas.painted().any()
    painted = canvas.painted().copy()

    submit(name="down", button_x=x)
    submit(name="move", button_x=x + 150)
    submit(name="up", button_x=x + 150)
    canvas.app.handle_key_up("b")
    assert canvas.tool.is_running()
    np.testing.assert_array_equal(canvas.painted(), painted)
    assert preferences.get_preference(preference_id="internal.brush.radius") == pytest.approx(2.4)


# ----------------------------------------------------------------------------------------------------------------------
def test_tapping_the_key_starts_and_stops(canvas):
    """
    Letting go of the press which started the brush does not stop it again.

    Args:
        canvas: The brush.

    """
    for is_running in (False, True, False):
        canvas.app.handle_key("b")
        canvas.app.handle_key_up("b")
        assert canvas.tool.is_running() is is_running


# ----------------------------------------------------------------------------------------------------------------------
def test_the_middle_button_selects_the_bone(canvas):
    """
    A click on a bone paints with that one from then on, and one on nothing keeps it.
    A drag round bones selects them, and nothing but bones, all without stopping.

    Args:
        canvas: The brush.

    """
    with skinned_alive.undo_suspended():
        parent, child = (
            canvas.app.scene().add_item("bone")
            for _ in range(2)
        )
        child.set_parent(parent=parent)
        parent.set_position([3.0, 5.0, 1.0])
        child.set_position([4.0, 0.0, 0.0])
        canvas.app.selection().select("bones", canvas.bones[1])
    canvas.draw()

    # -- Bones are drawn as thin lines, so look for a pixel with one
    centre = canvas.pixel(5, 5)
    pixels = (
        (centre[0] + x, centre[1] + y)
        for x in range(-12, 13)
        for y in range(-12, 13)
    )
    x, y = next(
        pixel
        for pixel in pixels
        if (found := canvas.viewport.renderer.get_pick_info(pixel)["world_object"]) is not None
        and canvas.viewport.drawable_for_world_object(world_object=found).item() is parent
    )
    canvas.mouse("pointer_down", x, y, button=3)
    canvas.mouse("pointer_up", x + 50, y, button=3)
    assert canvas.app.selection().items("bones") == [canvas.bones[1]]
    canvas.mouse("pointer_down", x, y, button=3)
    canvas.mouse("pointer_up", x, y, button=3)
    assert canvas.app.selection().items("bones") == [parent]

    canvas.mouse("pointer_down", 2, 2, button=3)
    canvas.mouse("pointer_up", 2, 2, button=3)
    assert canvas.app.selection().items("bones") == [parent]
    assert canvas.tool.is_running()

    with skinned_alive.undo_suspended():
        canvas.app.scene().add_item("transform").set_position([5.0, 5.0, 1.0])
    canvas.draw()
    canvas.app.tool("select").region_mode = "box"
    canvas.mouse("pointer_down", 1, 1, button=3)
    canvas.mouse("pointer_move", SIZE - 1, SIZE - 1, button=3)
    canvas.mouse("pointer_up", SIZE - 1, SIZE - 1, button=3)
    assert set(canvas.app.selection().last_items()) == {parent, child}


# ----------------------------------------------------------------------------------------------------------------------
def test_a_press_has_the_mouse_to_itself(canvas):
    """
    The middle button does nothing during a stroke, and the brush nothing during a
    drag of the middle button.

    Args:
        canvas: The brush.

    """
    # -- Above the control of the camera, which has the mouse before any tool
    start, end = canvas.pixel(3, 9), canvas.pixel(8, 9)
    canvas.mouse("pointer_down", *start)
    canvas.mouse("pointer_down", 2, 2, button=3, held=(1, 3))
    canvas.mouse("pointer_up", 2, 2, button=3, held=(1,))
    assert canvas.tool._session._strokes is not None
    canvas.mouse("pointer_up", *start)
    assert canvas.tool._session._strokes is None
    assert canvas.app.selection().items("bones") == [canvas.bones[1]]

    canvas.mouse("pointer_down", *start, button=3)
    canvas.mouse("pointer_move", *end, button=3)
    canvas.mouse("pointer_down", *end, held=(1, 3))
    assert canvas.tool._session._strokes is None

    # -- Escape first drops the drag, and then stops the brush
    canvas.app.handle_key("escape")
    assert canvas.tool.is_running()
    canvas.mouse("pointer_up", *end, button=3)
    assert canvas.app.selection().items("bones") == [canvas.bones[1]]
    canvas.app.handle_key("escape")
    assert not canvas.tool.is_running()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_release_which_was_never_heard(canvas):
    """
    A drag whose release went to another window is over once a button goes down
    without it.

    Args:
        canvas: The brush.

    """
    start = canvas.pixel(3, 9)
    canvas.mouse("pointer_down", *start, button=3)
    canvas.mouse("pointer_down", *start, held=(1,))
    assert canvas.tool._session._strokes is not None
    canvas.mouse("pointer_up", *start)
    assert not canvas.viewport._pointer_router._held


# ----------------------------------------------------------------------------------------------------------------------
def button_of(widget, label):
    """
    Finds a button of the brush, whichever container it is in.

    Args:
        widget: What the tool gave from ui.
        label: What the button is called.

    Returns:
        The button.

    """
    return next(
        button
        for container in widget.findChildren(library.BorderedContainer)
        for button in container.widgets()
        if button.accessibleName() == label
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons_are_in_three_containers(canvas):
    """
    The brush and its numbers are first, then a button for each mode, then the rest.

    Args:
        canvas: The brush.

    """
    containers = canvas.tool.ui().findChildren(library.BorderedContainer)
    assert {container.label(): container.labels() for container in containers} == {
        "Brush": ["Brush", "Radius", "Strength", "Value"],
        "Modes": ["Replace", "Add", "Remove", "Scale", "Smooth"],
        "Applying": ["Paint", "Factor", "Falloff", "Selected Only", "Reach Hidden", "Back Faces"],
    }


# ----------------------------------------------------------------------------------------------------------------------
def test_only_the_mode_in_use_is_down(canvas):
    """
    A click on a mode uses it, and a click on the one in use changes nothing. They
    follow the mode when it is changed some other way.

    Args:
        canvas: The brush.

    """
    painting = skinned_alive.library("painting")
    widget = canvas.tool.ui()

    def modes_down():
        return [
            mode
            for mode, label in painting.MODES.items()
            if button_of(widget, label).isChecked()
        ]

    assert modes_down() == ["replace"]
    for _ in range(2):
        button_of(widget, "Smooth").click()
        assert painting.settings().mode == "smooth"
        assert modes_down() == ["smooth"]
    canvas.choose("painting.mode", "add")
    assert modes_down() == ["add"]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons_follow_the_settings(canvas):
    """
    Value and Factor show for the modes which use them, Back Faces needs Reach Hidden, and choosing what
    to paint shows it.

    Args:
        canvas: The brush.

    """
    widget = canvas.tool.ui()

    def is_shown(label):
        return not button_of(widget, label).isHidden()

    for mode, value, factor in (("add", True, False), ("scale", False, True), ("smooth", False, False)):
        canvas.choose("painting.mode", mode)
        assert (is_shown("Value"), is_shown("Factor")) == (value, factor)

    assert not button_of(widget, "Back Faces").isEnabled()
    button_of(widget, "Reach Hidden").click()
    assert button_of(widget, "Back Faces").isEnabled()

    button_of(widget, "Paint").click()
    assert canvas.viewport.active_drawable(slot="mesh.surface") == "mesh.layer_mask"
    button_of(widget, "Paint").click()
    assert canvas.viewport.active_drawable(slot="mesh.surface") == "mesh.selected_bone_weights"

    # -- Others show the weights as well, so they are kept and come back to
    canvas.viewport.display_settings.set(key="mesh.surface", value="mesh.weight_contours")
    canvas.tool.show_target(target="weights")
    assert canvas.viewport.active_drawable(slot="mesh.surface") == "mesh.weight_contours"
    canvas.viewport.display_settings.set(key="mesh.surface", value="mesh.selected_bone_weights_constant")
    canvas.tool.show_target(target="weights")
    assert canvas.viewport.active_drawable(slot="mesh.surface") == "mesh.selected_bone_weights_constant"
    button_of(widget, "Paint").click()
    assert canvas.viewport.active_drawable(slot="mesh.surface") == "mesh.layer_mask"
    button_of(widget, "Paint").click()
    assert canvas.viewport.active_drawable(slot="mesh.surface") == "mesh.selected_bone_weights_constant"


# ----------------------------------------------------------------------------------------------------------------------
def test_the_key_filter_passes_on_releases(app):
    """
    A release is given in the form of its press, even once shift was let go of, and
    a window which loses the focus lets go of everything.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QWidget()
    key_filter = KeyFilter(app=app, scope=window)
    released = []
    app.add_viewport(canvas=offscreen.RenderCanvas(size=(64, 64))).begin_interaction(
        handlers={
            "key_down": lambda key: True,
            "key_up": released.append,
        },
    )

    def send(kind, modifiers=QtCore.Qt.NoModifier):
        key_filter.eventFilter(window, QtGui.QKeyEvent(kind, QtCore.Qt.Key_B, modifiers))

    send(QtCore.QEvent.KeyPress, QtCore.Qt.ShiftModifier)
    send(QtCore.QEvent.KeyRelease)
    send(QtCore.QEvent.KeyRelease)
    assert released == ["shift+b"]

    send(QtCore.QEvent.KeyPress)
    key_filter.eventFilter(window, QtCore.QEvent(QtCore.QEvent.WindowDeactivate))
    send(QtCore.QEvent.KeyRelease)
    assert released == ["shift+b", "b"]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_key_goes_through_the_modes(canvas):
    """
    T goes to the next mode and shift+T back, each round the end. The buttons follow,
    and the name of the mode shows by the cursor for a moment.

    Args:
        canvas: The brush.

    """
    painting = skinned_alive.library("painting")
    text = canvas.tool._session.settings_text
    canvas.send("move", *canvas.pixel(5, 5))
    assert not text._written.startswith("Replace")

    found = []
    for _ in range(5):
        assert canvas.app.handle_key("t")
        found.append(painting.settings().mode)
        assert text._written.startswith(painting.MODES[found[-1]])
    assert found == ["add", "remove", "scale", "smooth", "replace"]
    assert button_of(canvas.tool.ui(), "Replace").isChecked()

    canvas.app.handle_key("shift+t")
    assert painting.settings().mode == "smooth"
    text._mode_until = 0.0
    text._on_announced()
    assert text._written == "Strength 1.00"


# ----------------------------------------------------------------------------------------------------------------------
def test_the_key_does_nothing_during_a_stroke(canvas):
    """
    A stroke keeps the mode it began with.

    Args:
        canvas: The brush.

    """
    canvas.send("down", *canvas.pixel(5, 5))
    canvas.app.handle_key("t")
    canvas.send("up", *canvas.pixel(5, 5))
    assert skinned_alive.library("painting").settings().mode == "replace"


# ----------------------------------------------------------------------------------------------------------------------
def test_the_settings_by_the_cursor(canvas):
    """
    They show below and to the right of the pointer while it is over a mesh, with the
    ones the mode uses. A preference turns them off.

    Args:
        canvas: The brush.

    """
    text = canvas.tool._session.settings_text
    assert not text.text.visible
    canvas.send("move", *canvas.pixel(5, 5))
    assert text.text.visible
    assert text._written == "Strength 1.00\nValue 1.00"
    assert text.text.material.opacity < 1.0

    corner, pointer = canvas.pixel(*text.text.local.position), canvas.pixel(5, 5)
    assert corner[0] > pointer[0] and corner[1] > pointer[1]

    canvas.choose("painting.strength", 0.25)
    canvas.choose("painting.mode", "scale")
    assert text._written == "Strength 0.25\nFactor 0.50"
    canvas.choose("painting.mode", "smooth")
    assert text._written == "Strength 0.25"

    canvas.send("down", *canvas.pixel(5, 5))
    assert text.text.visible
    canvas.send("up", *canvas.pixel(5, 5))

    preferences.set_preference(preference_id="tools.brush.show_settings", value=False)
    assert not text.text.visible
    preferences.set_preference(preference_id="tools.brush.show_settings", value=True)
    assert text.text.visible
    canvas.send("move", 1, 1)
    assert not text.text.visible


# ----------------------------------------------------------------------------------------------------------------------
def test_a_large_brush_keeps_its_settings_in_view(canvas):
    """
    They are never far from the pointer, even with a circle larger than the view.

    Args:
        canvas: The brush.

    """
    canvas.choose("brush.radius", 500.0)
    canvas.send("move", *canvas.pixel(5, 5))
    corner = canvas.pixel(*canvas.tool._session.settings_text.text.local.position)
    assert np.abs(np.subtract(corner, canvas.pixel(5, 5))).max() < 100


# ----------------------------------------------------------------------------------------------------------------------
def test_the_keys_can_be_changed(canvas):
    """
    With a key of its own to start it, the brush is only stopped by that, and the other
    keys do what they were changed to. The tool tips say so.

    """
    shortcuts = canvas.app.shortcuts
    widget = canvas.tool.ui()
    assert button_of(widget, "Brush").toolTip().startswith("Brush (B)")
    assert "hold B and drag" in button_of(widget, "Radius").toolTip()
    shortcuts.set_keys("tool.weight_brush.toggle", ["p"])
    shortcuts.set_keys("tool.weight_brush.radius", ["g", "ctrl+g"])
    shortcuts.set_keys("tool.weight_brush.next_mode", ["m"])
    shortcuts.set_keys("tool.weight_brush.previous_mode", [])
    assert button_of(widget, "Brush").toolTip().startswith("Brush (P)")
    assert "hold G and drag" in button_of(widget, "Radius").toolTip()
    assert "M goes to the next mode" in button_of(widget, "Replace").toolTip()
    assert "before" not in button_of(widget, "Replace").toolTip()

    assert canvas.tool.is_running()
    for key in ("b", "g", "ctrl+g", "shift+b"):
        canvas.app.handle_key(key)
        canvas.app.handle_key_up(key)
        assert canvas.tool.is_running(), key
    canvas.app.handle_key("m")
    assert skinned_alive.library("painting").settings().mode == "add"
    assert not canvas.app.handle_key("t")

    # -- Held, either of its keys changes the radius
    radius = preferences.get_preference(preference_id="internal.brush.radius")
    x, y = canvas.pixel(5, 5)
    canvas.app.handle_key("ctrl+g")
    canvas.send("down", x, y, modifiers=("Control",))
    canvas.send("move", x + 150, y, modifiers=("Control",))
    canvas.send("up", x + 150, y, modifiers=("Control",))
    canvas.app.handle_key_up("ctrl+g")
    assert preferences.get_preference(preference_id="internal.brush.radius") == pytest.approx(radius * 2.0)

    for is_running in (False, True, False):
        canvas.app.handle_key("p")
        canvas.app.handle_key_up("p")
        assert canvas.tool.is_running() is is_running


# ----------------------------------------------------------------------------------------------------------------------
def test_shift_can_follow_the_held_key(canvas):
    """
    Shift pressed once the key is held changes the strength, and let go of again it is
    the radius.

    """
    x, y = canvas.pixel(5, 5)
    canvas.app.handle_key("b")
    canvas.send("down", x, y, modifiers=("Shift",))
    canvas.send("move", x - 100, y, modifiers=("Shift",))
    canvas.send("up", x - 100, y, modifiers=("Shift",))
    assert skinned_alive.library("painting").settings().strength == pytest.approx(0.75)
    canvas.app.handle_key_up("b")
    assert canvas.tool.is_running()

    radius = preferences.get_preference(preference_id="internal.brush.radius")
    canvas.app.handle_key("shift+b")
    canvas.send("down", x, y)
    canvas.send("move", x + 150, y)
    canvas.send("up", x + 150, y)
    canvas.app.handle_key_up("shift+b")
    assert preferences.get_preference(preference_id="internal.brush.radius") == pytest.approx(radius * 2.0)
