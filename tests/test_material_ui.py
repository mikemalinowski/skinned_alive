"""
The widgets which list the materials of a mesh, and the textures of a material.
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
def show():
    """
    Gives a function which shows the widget of a trait.

    """
    widgets = []

    def create(trait):
        """
        Makes and shows the widget.

        Args:
            trait: The trait.

        Returns:
            The widget.

        """
        widget = trait.ui()
        widget.resize(260, 200)
        widget.show()
        process_events()
        widgets.append(widget)
        return widget

    yield create
    for widget in widgets:
        widget.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def material(app):
    """
    Gives a material called "cloth", whose diffuse texture has a path.

    """
    material = app.scene().add_item("material")
    material.set_name("cloth")
    material.set_diffuse_texture("cloth.png")
    skinned_alive.undo_stack().clear()
    return material


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def mesh(app, material):
    """
    Gives a mesh with the material in its first and last slots, and an empty one
    between them.

    """
    mesh = app.scene().add_item("mesh")
    for slot_material in (material, None, material):
        mesh.add_material(slot_material)
    skinned_alive.undo_stack().clear()
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
def labels(widget):
    """
    Gives what the rows of the widget of a mesh say, once it is up to date.

    """
    process_events()
    return [
        row._label
        for row in widget._list._rows
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_mesh_lists_its_materials(app, mesh, material, show):
    """
    There is a row for each slot, which follows the names, the slots and whether the
    material is still in the scene.

    """
    widget = show(mesh.trait("mesh"))
    assert labels(widget) == ["cloth", "Empty slot", "cloth"]
    assert widget._message.isHidden()

    material.set_name("silk")
    assert labels(widget) == ["silk", "Empty slot", "silk"]
    mesh.set_material(1, app.scene().add_item("material"))
    assert labels(widget) == ["silk", "Unnamed material", "silk"]

    material.delete()
    assert labels(widget) == ["Empty slot", "Unnamed material", "Empty slot"]
    skinned_alive.undo()
    assert labels(widget) == ["silk", "Unnamed material", "silk"]

    empty = show(app.scene().add_item("mesh").trait("mesh"))
    assert labels(empty) == [] and not empty._message.isHidden()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_material_is_selected_from_a_mesh(app, mesh, material, show):
    """
    Either the row or its arrow selects the material. An empty slot has nothing to
    select, and no row can be renamed.

    """
    widget = show(mesh.trait("mesh"))
    selection = app.selection()
    rows = widget._list._rows
    position = QtCore.QPoint(40, 10)

    QtTest.QTest.mouseClick(rows[1], QtCore.Qt.LeftButton, pos=position)
    assert not rows[1].widgets()[0].isEnabled()
    assert selection.last_item() is None

    QtTest.QTest.mouseClick(rows[0], QtCore.Qt.LeftButton, pos=position)
    assert selection.last_item() is material
    selection.clear()
    QtTest.QTest.mouseClick(rows[2].widgets()[0], QtCore.Qt.LeftButton)
    assert selection.last_item() is material

    QtTest.QTest.mouseDClick(rows[0], QtCore.Qt.LeftButton, pos=position)
    assert not rows[0].is_editing()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_path_can_be_typed(material, show):
    """
    Each map has its path. Typing another is one undo step, quotes round it are left
    out, and typing nothing new is not a step.

    """
    widget = show(material.trait("material"))
    fields = widget._path_fields
    assert {name: field.text() for name, field in fields.items()} == {
        "diffuse": "cloth.png",
        "normal": "",
        "specular": "",
    }

    fields["normal"].setText('"C:/textures/cloth_n.png"')
    QtTest.QTest.keyClick(fields["normal"], QtCore.Qt.Key_Return)
    assert material.normal_texture().filepath() == fields["normal"].text() == "C:/textures/cloth_n.png"
    QtTest.QTest.keyClick(fields["normal"], QtCore.Qt.Key_Return)
    assert len(skinned_alive.undo_stack().undo_labels) == 1
    skinned_alive.undo()
    process_events()
    assert material.normal_texture().filepath() == fields["normal"].text() == ""

    fields["diffuse"].clear()
    QtTest.QTest.keyClick(fields["diffuse"], QtCore.Qt.Key_Return)
    assert material.diffuse_texture().filepath() == ""


# ----------------------------------------------------------------------------------------------------------------------
def test_a_path_can_be_chosen(material, show, monkeypatch):
    """
    The window starts from the path there is, and closing it changes nothing.

    """
    widget = show(material.trait("material"))
    asked, answers = [], ["", "D:/new.png"]

    def ask(parent, title, start, file_filter):
        """
        Stands in for the file window.

        """
        asked.append((title, start))
        assert "*.png" in file_filter
        return answers.pop(0), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", ask)
    button = widget._browse_buttons["diffuse"]
    QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
    assert asked == [("Choose the Diffuse Texture", "cloth.png")]
    assert not skinned_alive.undo_stack().can_undo

    QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
    assert material.diffuse_texture().filepath() == widget._path_fields["diffuse"].text() == "D:/new.png"


# ----------------------------------------------------------------------------------------------------------------------
def test_it_follows_another_texture(app, material, show):
    """
    After a texture is replaced, the new one is followed rather than the old one.

    """
    widget = show(material.trait("material"))
    old, new = material.diffuse_texture(), app.scene().add_item("texture")
    material.set_diffuse_texture(new)
    process_events()
    assert widget._path_fields["diffuse"].text() == ""
    new.set_filepath("new.png")
    old.set_filepath("old.png")
    process_events()
    assert widget._path_fields["diffuse"].text() == "new.png"


# ----------------------------------------------------------------------------------------------------------------------
def test_they_let_go(app, mesh, material):
    """
    Once deleted the widgets are connected to nothing.

    """
    signals = [
        mesh.trait("mesh").changed,
        material.trait("material").changed,
        material.trait("default").name_changed,
        material.diffuse_texture().trait("texture").changed,
        app.scene().item_added,
        app.scene().item_removed,
    ]
    before = [
        len(signal._callables)
        for signal in signals
    ]
    widgets = [mesh.trait("mesh").ui(), material.trait("material").ui()]
    material.set_name("silk")
    material.set_diffuse_texture("silk.png")
    process_events()
    for widget in widgets:
        widget.deleteLater()
    process_events()
    assert [len(signal._callables) for signal in signals] == before
