"""
Reordering a deformer stack, and the widget which shows one.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtTest, QtWidgets

import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def qt_application():
    """
    Gives the QApplication, creating one if there is none.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
def process_events():
    """
    Lets Qt do what is waiting, deleting widgets included.

    """
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stack(app):
    """
    Gives a stack with the deformers "a", "b" and "c", under a mesh.

    """
    scene = app.scene()
    with skinned_alive.undo_suspended():
        mesh = scene.add_item("mesh")
        mesh.set_name("body")
        item = scene.add_item("deformer_stack")
        item.set_parent(mesh)
        for name in ("a", "b", "c"):
            deformer = scene.add_item("deformer")
            deformer.set_name(name)
            item.add_deformer(deformer)
    skinned_alive.undo_stack().clear()
    return item.trait("deformer_stack")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def widget(stack):
    """
    Gives the widget of the stack.

    """
    widget = stack.ui()
    widget.resize(260, 200)
    widget.show()
    process_events()
    yield widget
    widget.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def names(stack):
    """
    Gives the order of a stack.

    Args:
        stack: The stack.

    Returns:
        The names of its deformers.

    """
    return [
        deformer.name()
        for deformer in stack.deformers()
    ]


# ----------------------------------------------------------------------------------------------------------------------
def shown(widget):
    """
    Gives what a widget shows, once it is up to date.

    Args:
        widget: The widget.

    Returns:
        The labels from the top.

    """
    process_events()
    return [
        row._label
        for row in widget._list._rows
    ]


# ----------------------------------------------------------------------------------------------------------------------
def guid_of(stack, name):
    """
    Finds a deformer.

    Args:
        stack: The stack.
        name: The name of the deformer.

    Returns:
        Its guid.

    """
    return next(
        deformer.guid()
        for deformer in stack.deformers()
        if deformer.name() == name
    )


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, index, expected",
    [
        ("a", 2, ["b", "c", "a"]),
        ("c", 0, ["c", "a", "b"]),
        ("a", 1, ["b", "a", "c"]),
        ("b", 1, ["a", "b", "c"]),
    ],
)
def test_moving_a_deformer(stack, name, index, expected):
    """
    It ends up at the index, makes the result out of date, and can be undone and
    redone. Moving it to where it is records nothing.

    """
    stack.ensure_evaluated()
    deformer = stack.deformers()["abc".index(name)]
    stack.set_deformer_index(deformer, index)
    moved = expected != ["a", "b", "c"]
    assert names(stack) == expected
    assert stack.is_dirty() == moved
    assert skinned_alive.undo_stack().can_undo == moved

    if moved:
        skinned_alive.undo()
        assert names(stack) == ["a", "b", "c"]
        skinned_alive.redo()
        assert names(stack) == expected


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index", [-1, 3])
def test_moving_to_a_place_there_is_not(stack, index):
    """
    This raises and changes nothing.

    """
    with pytest.raises(IndexError):
        stack.set_deformer_index(stack.deformers()[0], index)
    assert names(stack) == ["a", "b", "c"]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget_follows_the_stack(stack, widget):
    """
    The first to be evaluated is at the top. Changes from a script show, and a
    deformer with no name shows what it is.

    """
    assert shown(widget) == ["a", "b", "c"]
    stack.set_deformer_index(stack.deformers()[0], 2)
    stack.deformers()[0].set_name("bend")
    stack.deformers()[1].set_name("")
    assert shown(widget) == ["bend", "deformer", "a"]
    stack.deformers()[0].delete()
    assert shown(widget) == ["deformer", "a"]
    skinned_alive.undo()
    assert shown(widget) == ["bend", "deformer", "a"]


# ----------------------------------------------------------------------------------------------------------------------
def test_each_deformer_has_its_icon(app, stack, widget):
    """
    A skin has the icon of a skin, and the name makes room for it.

    """
    skin = app.scene().add_item("skin")
    stack.add_deformer(skin)
    process_events()
    rows = widget._list._rows
    assert [row._icon_path for row in rows] == [stack.deformers()[0].trait("deformer").icon] * 3 + [
        skin.trait("skin").icon,
    ]
    assert rows[0]._name_rect().left() > rows[0].NAME_LEFT + rows[0].ICON_SIZE.width()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget_changes_the_stack(app, stack, widget):
    """
    Moving, removing, adding and renaming are each one undo step. Removing deletes
    the deformer, and adding makes one which can be named straight away.

    """
    widget._list.activated.emit(guid_of(stack, "a"))
    widget._list._down_button.click()
    assert names(stack) == shown(widget) == ["b", "a", "c"]

    removed = guid_of(stack, "a")
    widget._list._remove_button.click()
    assert names(stack) == shown(widget) == ["b", "c"]
    assert app.scene().find_item(guid=removed) is None

    menu = widget.create_add_menu()
    assert [action.text() for action in menu.actions()] == ["Blendshape", "Skin"]
    assert not any(action.icon().isNull() for action in menu.actions())
    menu.actions()[1].trigger()
    assert shown(widget) == ["b", "c", "skin"]
    added = stack.deformers()[-1]
    assert added.has_trait("skin") and added.mesh() is stack.mesh()
    assert widget._list.active() == added.guid()
    assert widget._list._rows[-1].is_editing()

    # -- One with no bones yet leaves the mesh as it is
    assert stack.mesh().get_deformed_positions() == stack.mesh().get_vertex_positions()

    widget._list.renamed.emit(added.guid(), "twist")
    assert shown(widget) == ["b", "c", "twist"]
    widget._list.renamed.emit(added.guid(), "body")
    assert "body" in widget._message.text() and not widget._message.isHidden()
    assert shown(widget) == ["b", "c", "twist"]

    for expected in (["b", "c", ""], ["b", "c"], ["b", "a", "c"], ["a", "b", "c"]):
        skinned_alive.undo()
        assert names(stack) == expected
        assert shown(widget) == [name or "skin" for name in expected]
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_typing_a_name_starts_from_the_one_shown(stack, widget):
    """
    The list knows the rows by guid, which the user never sees. Ending without a
    change renames nothing, and nor does escape.

    """
    row = widget._list._rows[0]
    for typed, key in (("a", QtCore.Qt.Key_Return), ("other", QtCore.Qt.Key_Escape)):
        row.edit_name()
        assert row._editor.text() == "a"
        row._editor.setText(typed)
        QtTest.QTest.keyClick(row._editor, key)
        assert not row.is_editing()
    assert names(stack) == ["a", "b", "c"]
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_the_arrow_selects_the_deformer(app, stack, widget):
    """
    So that its own traits can be seen.

    """
    QtTest.QTest.mouseClick(widget._list.row_widgets(guid_of(stack, "b"))[0], QtCore.Qt.LeftButton)
    assert app.selection().last_item().name() == "b"


# ----------------------------------------------------------------------------------------------------------------------
def test_an_empty_stack(app):
    """
    One with no deformers says so.

    """
    stack = app.scene().add_item("deformer_stack").trait("deformer_stack")
    widget = stack.ui()
    assert widget._message.text() == "There are no deformers"
    widget.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget_lets_go(stack):
    """
    Once deleted it is connected to nothing.

    """
    signals = [
        stack.changed,
        *(
            deformer.trait("default").name_changed
            for deformer in stack.deformers()
        ),
    ]
    before = [
        len(signal._callables)
        for signal in signals
    ]
    widget = stack.ui()
    stack.set_deformer_index(stack.deformers()[0], 2)
    process_events()
    widget.deleteLater()
    process_events()
    assert [len(signal._callables) for signal in signals] == before


# ----------------------------------------------------------------------------------------------------------------------
def test_a_deformer_is_in_one_stack(app, stack):
    """
    Adding it to another takes it out of the first, and its mesh follows. What is
    not a deformer is refused, as is removing one which is not there.

    """
    scene = app.scene()
    other_mesh, other = scene.add_item("mesh"), scene.add_item("deformer_stack")
    other.set_parent(other_mesh)
    moved = stack.deformers()[1]

    changes = []
    on_changed = lambda: changes.append(moved.mesh())
    moved.trait("deformer").changed.connect(on_changed)
    other.add_deformer(moved)
    assert names(stack) == ["a", "c"]
    assert other.deformers() == [moved]
    assert changes[-1] is other_mesh

    # -- The deformers have the mesh of their stack, wherever a script puts it
    other.set_parent(None)
    assert changes[-1] is None

    with pytest.raises(ValueError):
        stack.add_deformer(other_mesh)
    with pytest.raises(ValueError):
        stack.remove_deformer(moved)


# ----------------------------------------------------------------------------------------------------------------------
def test_moving_past_something_else(app, stack):
    """
    A script can put other things below a stack. They are not deformers, and do
    not get in the way of the order.

    """
    stack.item().add_child(app.scene().add_item("bone"))
    stack.item().trait("hierarchical").set_child_index(stack.item().children()[-1], 1)
    assert names(stack) == ["a", "b", "c"]
    stack.set_deformer_index(stack.deformers()[0], 1)
    assert names(stack) == ["b", "a", "c"]
    stack.set_deformer_index(stack.deformers()[2], 0)
    assert names(stack) == ["c", "b", "a"]


# ----------------------------------------------------------------------------------------------------------------------
def test_saving_and_opening(app, stack, tmp_path):
    """
    The deformers are in the same order and on the same mesh. One which a script
    left in no stack can be deleted, as there is no stack to remove it from.

    """
    scene = app.scene()
    stack.set_deformer_index(stack.deformers()[0], 2)
    loose = scene.add_item("deformer")
    mesh, stack_guid = stack.mesh().guid(), stack.item().guid()
    path = str(tmp_path / "scene.sa")
    assert app.save(path)
    assert app.open(path)

    opened = app.scene()
    opened_stack = opened.find_item(stack_guid)
    assert names(opened_stack) == ["b", "c", "a"]
    assert opened_stack.deformers()[0].mesh() is opened.find_item(mesh)
    assert opened_stack.deformers()[0].deletion_lock_reason()
    assert opened.find_item(loose.guid()).mesh() is None
    assert opened.find_item(loose.guid()).deletion_lock_reason() is None
