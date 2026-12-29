"""
The numbers above the transform tools: what they show in each space, and what dragging
one or typing in it changes.
"""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from Qt import QtCore, QtGui, QtWidgets
from rendercanvas.offscreen import RenderCanvas

import skinned_alive
from skinned_alive.extensions.tools.plugins.transform import boxes
from skinned_alive.ui.widgets import library

KINDS = ("move", "rotate", "scale")
ORANGE = QtGui.QColor("#e3aa65")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def qt_application():
    """
    Gives the Qt application.

    """
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def shown(app, qt_application):
    """
    Gives the boxes, in a window.

    """
    widget = boxes.ValueBoxes(tool=app.tool("move"), colour=ORANGE)
    widget.show()
    yield widget
    widget.close()
    widget.deleteLater()
    qt_application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def pair(app):
    """
    Gives a parent and a child, both moved, turned and scaled. The parent has an even
    scale, so there is no shear.

    """
    parent, child = app.scene().add_item("transform"), app.scene().add_item("transform")
    parent.add_child(child)
    parent.set_position([1.0, 2.0, 3.0])
    parent.set_euler_rotation([10.0, 20.0, 30.0])
    parent.set_scale([2.0, 2.0, 2.0])
    child.set_position([4.0, 5.0, 6.0])
    child.set_euler_rotation([40.0, 50.0, 60.0])
    child.set_scale([1.0, 2.0, 3.0])
    return parent, child


# ----------------------------------------------------------------------------------------------------------------------
def world(item):
    """
    Gives the world matrix of an item.

    Args:
        item: The item.

    Returns:
        A copy of it, as an array.

    """
    return item.trait("transform").world_matrix().raw().copy()


# ----------------------------------------------------------------------------------------------------------------------
def numbers(widget):
    """
    Gives every number shown.

    Args:
        widget: The boxes.

    Returns:
        The nine numbers, by row.

    """
    widget.refresh()
    return np.array([[widget.field(kind, axis).value() for axis in range(3)] for kind in KINDS])


# ----------------------------------------------------------------------------------------------------------------------
def send_mouse(widget, kind, x, y=13.0):
    """
    Sends a left button mouse event.

    Args:
        widget: The widget.
        kind: "press", "move" or "release".
        x: Where, across.
        y: Where, down.

    """
    types = {
        "press": QtCore.QEvent.Type.MouseButtonPress,
        "move": QtCore.QEvent.Type.MouseMove,
        "release": QtCore.QEvent.Type.MouseButtonRelease,
    }
    point = QtCore.QPointF(x, y)
    event = QtGui.QMouseEvent(
        types[kind],
        point,
        widget.mapToGlobal(point),
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.NoButton if kind == "release" else QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(widget, event)


# ----------------------------------------------------------------------------------------------------------------------
def send_key(widget, key):
    """
    Presses a key.

    Args:
        widget: The widget it goes to.
        key: The key.

    """
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, QtCore.Qt.KeyboardModifier.NoModifier)
    QtWidgets.QApplication.sendEvent(widget, event)


# ----------------------------------------------------------------------------------------------------------------------
def type_in(field, text):
    """
    Clicks a field, types and presses enter.

    Args:
        field: The field.
        text: What to type.

    """
    send_mouse(field, "press", 20.0)
    send_mouse(field, "release", 20.0)
    assert field.is_typing()
    field._editor.setText(text)
    send_key(field._editor, QtCore.Qt.Key.Key_Return)


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_shown(app, shown, pair):
    """
    The parent space gives the numbers of the item, the local one gives zeros, and
    with nothing selected there are none.

    """
    assert not shown.field("move", 0).isEnabled()
    app.selection().select_items([pair[1]])
    tool = app.tool("move")

    tool.space = "parent"
    assert np.allclose(numbers(shown), [[4, 5, 6], [40, 50, 60], [1, 2, 3]], atol=1e-6)
    tool.space = "local"
    assert np.allclose(numbers(shown), [[0, 0, 0], [0, 0, 0], [1, 1, 1]])
    tool.space = "world"
    shown_numbers = numbers(shown)
    assert np.allclose(shown_numbers[0], world(pair[1])[:3, 3])
    assert np.allclose(shown_numbers[2], [2, 4, 6])

    app.selection().clear()
    shown.refresh()
    assert not shown.field("move", 0).isEnabled()
    assert shown.field("move", 0).text() == ""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("space", ["world", "parent"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_only_the_typed_number_changes(app, shown, pair, space, kind, axis):
    """
    The number typed is the one there is afterwards, and the other eight stay. Undo
    gives back everything in one step.

    """
    app.selection().select_items([pair[1]])
    app.tool("move").space = space
    expected = numbers(shown)
    before = world(pair[1])
    expected[KINDS.index(kind), axis] = 7.5
    type_in(field=shown.field(kind, axis), text="7.5")
    assert np.allclose(numbers(shown), expected, atol=1e-5)

    skinned_alive.undo_stack().undo()
    assert np.allclose(world(pair[1]), before, atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def layered(pair):
    """
    Gives the child with a layer either side of its active one, all three moved, turned
    and scaled.

    """
    transform = pair[1].trait("transform")
    for index, name in enumerate(("under", "active", "over")):
        transform.add_layer(name)
        transform.set_position([1.0 + index, 2.0, 3.0], layer_name=name)
        transform.set_euler_rotation([15.0, 25.0 * index, 35.0], layer_name=name)
        transform.set_scale([2.0, 2.0, 2.0], layer_name=name)
    transform.set_active_layer("active")
    return pair[1]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_layer_space_is_the_active_layer(app, shown, layered, alpha, kind, axis):
    """
    The numbers are those the active layer holds, and typing one changes only that one,
    whatever the layers either side and its alpha are.

    """
    transform = layered.trait("transform")
    transform.set_layer_alpha("active", alpha)
    app.selection().select_items([layered])
    app.tool("move").space = "layer"
    expected = np.array([[2, 2, 3], [15, 25, 35], [2, 2, 2]], dtype=np.float64)
    assert np.allclose(numbers(shown), expected, atol=1e-6)

    expected[KINDS.index(kind), axis] = 7.5
    others = [transform.matrix(layer_name=name).raw().copy() for name in ("under", "over")]
    type_in(field=shown.field(kind, axis), text="7.5")
    assert np.allclose(numbers(shown), expected, atol=1e-5)
    assert np.allclose(transform.get_position(layer_name="active").raw(), expected[0], atol=1e-5)
    assert np.allclose(transform.get_scale(layer_name="active").raw(), expected[2], atol=1e-5)
    for name, matrix in zip(("under", "over"), others):
        assert np.allclose(transform.matrix(layer_name=name).raw(), matrix)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_layer_space_follows_the_active_layer(app, shown, layered):
    """
    On the base layer it is the same as the parent space, and the numbers and the
    handles change with the active layer.

    """
    transform = layered.trait("transform")
    app.selection().select_items([layered])
    tool = app.tool("move")
    tool.space = "layer"
    handles = tool.pivot_frame()
    viewport = app.add_viewport(canvas=RenderCanvas(size=(64, 64)))
    asked = []
    viewport.request_draw = lambda *args: asked.append(True)

    transform.set_active_layer(transform.base_layer)
    assert asked
    assert np.allclose(numbers(shown), [[4, 5, 6], [40, 50, 60], [1, 2, 3]], atol=1e-6)
    base_handles = tool.pivot_frame()
    assert not np.allclose(handles, base_handles)
    tool.space = "parent"
    assert np.allclose(tool.pivot_frame(), base_handles)


# ----------------------------------------------------------------------------------------------------------------------
def test_offsets_are_along_the_axes_of_the_item(app, shown, pair):
    """
    In its own space an item moves along its axes, turns around them and is scaled by
    the number, which then goes back to where it was.

    """
    child = pair[1]
    app.selection().select_items([child])
    app.tool("move").space = "local"
    shown.refresh()

    before = world(child)
    type_in(field=shown.field("move", 1), text="2")
    along = before[:3, 1] / np.linalg.norm(before[:3, 1])
    assert np.allclose(world(child)[:3, 3], before[:3, 3] + 2.0 * along, atol=1e-6)

    before = world(child)
    type_in(field=shown.field("rotate", 2), text="90")
    lengths = np.linalg.norm(before[:3, :3], axis=0)
    assert np.allclose(world(child)[:3, 0] / lengths[0], before[:3, 1] / lengths[1], atol=1e-6)

    before = world(child)
    type_in(field=shown.field("scale", 0), text="3")
    assert np.allclose(world(child)[:3, 0], before[:3, 0] * 3.0, atol=1e-6)
    assert np.allclose(world(child)[:3, 1:], before[:3, 1:], atol=1e-6)
    assert np.allclose(numbers(shown), [[0, 0, 0], [0, 0, 0], [1, 1, 1]])


# ----------------------------------------------------------------------------------------------------------------------
def test_several_items_change_by_the_same_amount(app, shown):
    """
    The numbers are those of the last one, and the others go along.

    """
    items = [app.scene().add_item("transform") for _ in range(3)]
    for index, item in enumerate(items):
        item.set_position([float(index), 0.0, 0.0])
    app.selection().select_items(items)
    assert numbers(shown)[0, 0] == 2.0
    type_in(field=shown.field("move", 0), text="12")
    assert [world(item)[0, 3] for item in items] == pytest.approx([10.0, 11.0, 12.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_angles_stay_as_they_were_typed(app, shown):
    """
    The angles past a quarter turn are not swapped for others which give the same
    rotation, in every space which has them.

    """
    item = app.scene().add_item("transform")
    app.selection().select_items([item])
    for space in ("world", "parent"):
        app.tool("move").space = space
        for axis, angle in enumerate((100.0, 120.0, -170.0)):
            shown.refresh()
            type_in(field=shown.field("rotate", axis), text=str(angle))
        assert np.allclose(numbers(shown)[1], [100.0, 120.0, -170.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_vertices(app, shown):
    """
    Vertices have the position of the pivot, and turn and scale by offsets.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_faces([[0, 0, 0], [2, 0, 0], [3, 1, 0]], [[0, 1, 2]])
    mesh.set_position([5.0, 0.0, 0.0])
    app.tool("move").selection_type = "vertices"
    app.selection().select("vertices", {mesh: [1, 2]})
    shown.refresh()
    first = numbers(shown)
    assert np.allclose(first[1:], [[0, 0, 0], [1, 1, 1]])

    type_in(field=shown.field("move", 0), text=str(first[0, 0] + 4.0))
    assert np.allclose(np.asarray(mesh.get_vertex_positions()), [[0, 0, 0], [6, 0, 0], [7, 1, 0]], atol=1e-5)
    type_in(field=shown.field("scale", 0), text="2")
    positions = np.asarray(mesh.get_vertex_positions())
    assert positions[2][0] - positions[1][0] == pytest.approx(2.0, abs=1e-5)
    assert np.allclose(numbers(shown)[1:], [[0, 0, 0], [1, 1, 1]])


# ----------------------------------------------------------------------------------------------------------------------
def test_a_drag(app, shown):
    """
    Only going sideways counts, the item follows while it lasts, and it is one undo
    step. Escape goes back and leaves none.

    """
    parent, child = app.scene().add_item("transform"), app.scene().add_item("transform")
    parent.add_child(child)
    app.selection().select_items([parent])
    app.tool("move").child_compensation = True
    shown.refresh()
    field = shown.field("move", 0)

    send_mouse(field, "press", 10.0)
    send_mouse(field, "move", 60.0)
    assert world(parent)[0, 3] == pytest.approx(0.5)
    send_mouse(field, "move", 110.0, y=90.0)
    assert field.value() == pytest.approx(1.0)
    send_mouse(field, "release", 110.0)
    assert world(parent)[0, 3] == pytest.approx(1.0)
    assert np.allclose(world(child), np.eye(4))
    skinned_alive.undo_stack().undo()
    assert np.allclose(world(parent), np.eye(4))

    # -- A step which was recorded would take away what can be redone
    assert skinned_alive.undo_stack().can_redo
    shown.refresh()
    send_mouse(field, "press", 10.0)
    send_mouse(field, "move", 60.0)
    send_key(shown, QtCore.Qt.Key.Key_Escape)
    send_mouse(field, "move", 90.0)
    send_mouse(field, "release", 90.0)
    assert np.allclose(world(parent), np.eye(4))
    assert field.value() == 0.0 and not field.is_typing()
    assert skinned_alive.undo_stack().can_redo


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_typed_can_be_wrong(app, shown):
    """
    Enter on something which is not a number stays there, escape goes back, and leaving
    without a change makes none. A comma is as good as a point.

    """
    item = app.scene().add_item("transform")
    app.selection().select_items([item])
    shown.refresh()
    field = shown.field("move", 0)
    for text in ("abc", "", "nan", "inf"):
        type_in(field=field, text=text)
        assert field.is_typing()
        send_key(field._editor, QtCore.Qt.Key.Key_Escape)
        assert not field.is_typing()
    assert np.allclose(world(item), np.eye(4))

    typed = []
    field.typed.connect(typed.append)
    type_in(field=field, text="0")
    assert typed == []
    type_in(field=field, text="1,5")
    assert world(item)[0, 3] == pytest.approx(1.5)

    # -- Nothing comes back from a scale of zero
    type_in(field=shown.field("scale", 0), text="0")
    assert np.linalg.det(world(item)[:3, :3]) > 0.0
    type_in(field=shown.field("scale", 0), text="1")
    assert np.allclose(world(item)[:3, :3], np.eye(3), atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def test_tab_goes_to_the_next(app, shown):
    """
    Tab keeps the number and goes on to the next field, and around from the last.

    """
    item = app.scene().add_item("transform")
    app.selection().select_items([item])
    shown.refresh()
    shown.field("move", 0).start_typing()
    shown.field("move", 0)._editor.setText("3")
    send_key(shown.field("move", 0)._editor, QtCore.Qt.Key.Key_Tab)
    assert world(item)[0, 3] == pytest.approx(3.0)
    assert shown.field("move", 1).is_typing() and not shown.field("move", 0).is_typing()
    shown.field("move", 1).cancel()
    shown.field("scale", 2).start_typing()
    send_key(shown.field("scale", 2)._editor, QtCore.Qt.Key.Key_Tab)
    assert shown.field("move", 0).is_typing()


# ----------------------------------------------------------------------------------------------------------------------
def test_it_follows_what_else_moves_the_item(app, shown, pair, qt_application):
    """
    A move of the item or of its parent, an undo and another selection are all shown
    without being asked for. What is being typed for the one before is dropped.

    """
    parent, child = pair
    app.selection().select_items([child])
    app.tool("move").space = "world"
    qt_application.processEvents()
    field = shown.field("move", 0)

    child.set_position([9.0, 5.0, 6.0])
    qt_application.processEvents()
    assert field.value() == pytest.approx(world(child)[0, 3])
    parent.set_position([-20.0, 0.0, 0.0])
    qt_application.processEvents()
    assert field.value() == pytest.approx(world(child)[0, 3])

    field.start_typing()
    field._editor.setText("500")
    app.selection().select_items([parent])
    qt_application.processEvents()
    assert not field.is_typing()
    assert field.value() == pytest.approx(-20.0)
    assert world(parent)[0, 3] == pytest.approx(-20.0)


# ----------------------------------------------------------------------------------------------------------------------
def test_it_lets_go_of_everything(app, qt_application):
    """
    Nothing is listened to once the widget is gone.

    """
    item = app.scene().add_item("transform")
    signals = [
        skinned_alive.preferences.Preferences.changed,
        app.scene_changed,
        app.selection().changed,
        item.trait("transform").world_changed,
    ]
    before = [len(signal._callables) for signal in signals]
    widget = boxes.ValueBoxes(tool=app.tool("move"), colour=ORANGE)
    app.selection().select_items([item])
    assert [len(signal._callables) for signal in signals] != before
    widget.deleteLater()
    qt_application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert [len(signal._callables) for signal in signals] == before


# ----------------------------------------------------------------------------------------------------------------------
def test_long_numbers_fit(qt_application, monkeypatch):
    """
    There are fewer decimals when there is no room, and never a minus zero.

    """
    field = library.ValueField(letter="X", label="Move X", colour=ORANGE, letter_colour=ORANGE)
    metrics = QtGui.QFontMetrics(field._text_font())

    # -- Without a screen Qt may have no fonts, and every character is then as wide
    if QtGui.QFontInfo(field._text_font()).family():
        assert metrics.horizontalAdvance("-180.00") <= field._text_rect().width()
    room = metrics.horizontalAdvance("0000.00")
    monkeypatch.setattr(field, "_text_rect", lambda: QtCore.QRect(0, 0, room, 26))
    for value in (0.0, -12.5, 180.0, -1234.56, 123456.7, -98765432.0, 1e20, -1e-9):
        field.set_value(value)
        assert metrics.horizontalAdvance(field.text()) <= room, field.text()
    assert field.text() == "0.00"
    field.set_value(-12.5)
    assert field.text() == "-12.50"
    field.set_value(1234.5678)
    assert "1234.5678" in field.toolTip()
    field.deleteLater()
