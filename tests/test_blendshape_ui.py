"""
The widget which lists the targets of a blendshape.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtTest, QtWidgets

import skinned_alive
from skinned_alive.extensions.parameters.base import parameter_factory
from skinned_alive.testing import add_to_stack

TRIANGLE = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
RAISED = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]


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
def add_mesh(app, name, vertices=3):
    """
    Adds a mesh of one face.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_name(name)
    positions = (TRIANGLE + [[1, 1, 0]])[:vertices]
    mesh.set_faces(vertex_positions=positions, faces=[list(range(vertices))])
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def blendshape(app):
    """
    Gives a blendshape with the targets "smile" and "blink", on a mesh.

    """
    item = app.scene().add_item("blendshape")
    add_to_stack(mesh=add_mesh(app=app, name="body"), deformer=item)
    blendshape = item.trait("blendshape")
    blendshape.add_target("smile", RAISED)
    blendshape.add_target("blink", RAISED)
    skinned_alive.undo_stack().clear()
    return blendshape


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def widget(blendshape):
    """
    Gives the widget of the blendshape.

    """
    widget = blendshape.ui()
    widget.resize(260, 200)
    widget.show()
    process_events()
    yield widget
    widget.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def drag(button, pixels, steps=4):
    """
    Drags an amount sideways with the mouse.

    """
    middle = button.rect().center()
    QtTest.QTest.mousePress(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, middle)
    for step in range(1, steps + 1):
        QtTest.QTest.mouseMove(button, middle + QtCore.QPoint(pixels * step // steps, 0))
        process_events()
    QtTest.QTest.mouseRelease(
        button,
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
        middle + QtCore.QPoint(pixels, 0),
    )
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_it_follows_the_blendshape(blendshape, widget):
    """
    Changes from a script show, and so does an amount outside 0 to 1.

    """
    assert widget._list.rows() == ["smile", "blink"]
    blendshape.set_target_amount("blink", 1.5)
    blendshape.rename_target("smile", "grin")
    process_events()
    assert widget._list.rows() == ["grin", "blink"]
    assert widget._amount_button("blink").value() == 1.5
    skinned_alive.undo()
    skinned_alive.undo()
    process_events()
    assert widget._list.rows() == ["smile", "blink"]
    assert widget._amount_button("blink").value() == 0.0
    assert widget._amount_button("blink").max_value() == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_an_amount_is_one_step(blendshape, widget):
    """
    The mesh follows the drag, and one undo goes to before it. A double click
    goes back to 0, which is a step of its own.

    """
    seen = []
    on_changed = lambda *args: seen.append(blendshape.get_target_amount("smile"))
    blendshape.changed.connect(on_changed)
    button = widget._amount_button("smile")
    drag(button=button, pixels=100)
    dragged = blendshape.get_target_amount("smile")
    assert 0.0 < dragged <= 1.0 and len(set(seen)) > 2
    assert len(skinned_alive.undo_stack().undo_labels) == 1

    QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
    QtTest.QTest.mouseDClick(button, QtCore.Qt.LeftButton)
    assert blendshape.get_target_amount("smile") == 0.0
    skinned_alive.undo()
    assert blendshape.get_target_amount("smile") == dragged
    skinned_alive.undo()
    assert blendshape.get_target_amount("smile") == 0.0
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_a_driven_amount_can_not_be_dragged(blendshape, widget):
    """
    It shows the value of the driver, and can be dragged again afterwards.

    """
    driver = parameter_factory().request("float")(value=0.0)
    driver.connect(blendshape.amount_parameter("smile"))
    process_events()
    button = widget._amount_button("smile")
    assert not button.isEnabled()
    driver.set(0.5)
    process_events()
    assert button.value() == 0.5
    driver.disconnect()
    process_events()
    assert button.isEnabled() and button.value() == 0.0


# ----------------------------------------------------------------------------------------------------------------------
def test_adding_from_a_mesh(app, blendshape, widget):
    """
    Only meshes with as many vertices are offered. A name which is taken gets a
    number.

    """
    assert not widget.create_add_menu().actions()[0].isEnabled()
    add_mesh(app=app, name="smile")
    add_mesh(app=app, name="other", vertices=4)
    skinned_alive.undo_stack().clear()

    menu = widget.create_add_menu()
    assert [action.text() for action in menu.actions()] == ["Shape of smile"]
    menu.actions()[0].trigger()
    assert blendshape.targets() == widget._list.rows() == ["smile", "blink", "smile 2"]
    assert widget._list.active() == "smile 2"
    skinned_alive.undo()
    assert blendshape.targets() == ["smile", "blink"]


# ----------------------------------------------------------------------------------------------------------------------
def test_changing_the_targets(blendshape, widget):
    """
    Renaming, moving and removing are each one undo step. A name which is taken is
    refused, and says so.

    """
    widget._list.renamed.emit("smile", "blink")
    assert not widget._message.isHidden() and "blink" in widget._message.text()
    widget._list.renamed.emit("smile", "grin")
    assert widget._message.isHidden() and widget._list.active() == "grin"
    widget._list.moved.emit("grin", 1)
    assert blendshape.targets() == ["blink", "grin"]
    widget._list._remove_button.click()
    assert blendshape.targets() == widget._list.rows() == ["blink"]
    for expected in (["blink", "grin"], ["grin", "blink"], ["smile", "blink"]):
        skinned_alive.undo()
        assert blendshape.targets() == expected
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_it_warns_when_after_a_skin(app, blendshape, widget):
    """
    The warning comes and goes with the order of the stack.

    """
    assert widget._order_warning.isHidden()
    skin = app.scene().add_item("skin")
    stack = blendshape.item().parent().trait("deformer_stack")
    stack.add_deformer(skin)
    process_events()
    assert widget._order_warning.isHidden()
    stack.set_deformer_index(skin, 0)
    process_events()
    assert not widget._order_warning.isHidden()
    skinned_alive.undo()
    process_events()
    assert widget._order_warning.isHidden()


# ----------------------------------------------------------------------------------------------------------------------
def test_it_lets_go(blendshape):
    """
    Once deleted it is connected to nothing.

    """
    signals = [
        blendshape.changed,
        blendshape.item().parent().trait("deformer_stack").changed,
        blendshape.amount_parameter("smile").connection_changed,
    ]
    before = [
        len(signal._callables)
        for signal in signals
    ]
    widget = blendshape.ui()
    blendshape.set_target_amount("smile", 1.0)
    process_events()
    widget.deleteLater()
    process_events()
    assert [len(signal._callables) for signal in signals] == before
