"""
The generic widgets for panels, StackList and SearchField, driven offscreen
with no application or scene.
"""
import ast
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtGui, QtTest, QtWidgets

from skinned_alive import resources
from skinned_alive.ui.widgets import library

LEFT = QtCore.Qt.LeftButton
NO_KEYS = QtCore.Qt.NoModifier


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qt_application():
    """
    Gives the QApplication, creating one if there is none.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stack_list(qt_application):
    """
    Gives a list of four rows with the last pinned, each with a button. What it
    emits is gathered in its emitted attribute.

    """
    widget = library.StackList(
        pinned_bottom=1,
        create_widgets=lambda name: [QtWidgets.QPushButton(name)],
    )
    widget.emitted = []
    for signal_name in ("activated", "renamed", "moved", "add_requested", "remove_requested"):
        getattr(widget, signal_name).connect(
            lambda *args, signal_name=signal_name: widget.emitted.append((signal_name, *args)),
        )
    widget.set_rows(names=["a", "b", "c", "base"], active="b")
    widget.resize(260, 260)
    widget.show()
    QtWidgets.QApplication.processEvents()
    yield widget
    widget.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def drag(widget, name, target_y):
    """
    Drags a row by its name to a height in the list.

    Args:
        widget: The StackList.
        name: The row to drag.
        target_y: Where to let go of it, in the space of the rows.

    """
    row = widget._row(name=name)
    start = QtCore.QPoint(60, 12)
    end = QtCore.QPoint(60, target_y - row.y())
    QtTest.QTest.mousePress(row, LEFT, NO_KEYS, start)
    for position in ((start + end) / 2, end):
        QtTest.QTest.mouseMove(row, position)

        # -- mouseMove has no buttons, so send the move of a held button too
        QtWidgets.QApplication.sendEvent(
            row,
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove,
                QtCore.QPointF(position),
                QtCore.QPointF(row.mapToGlobal(position)),
                QtCore.Qt.NoButton,
                LEFT,
                NO_KEYS,
            ),
        )
    QtTest.QTest.mouseRelease(row, LEFT, NO_KEYS, end)


# ----------------------------------------------------------------------------------------------------------------------
def test_clicking_asks_for_a_row_to_be_active(stack_list):
    """
    The list only asks. It shows what it is given with set_rows.

    """
    QtTest.QTest.mouseClick(stack_list._row("c"), LEFT, NO_KEYS, QtCore.QPoint(60, 12))
    QtTest.QTest.mouseClick(stack_list._row("b"), LEFT, NO_KEYS, QtCore.QPoint(60, 12))
    assert stack_list.emitted == [("activated", "c")]
    assert stack_list.active() == "b"

    stack_list.set_rows(names=stack_list.rows(), active="c")
    assert stack_list.active() == "c"
    assert len(stack_list.emitted) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_clicking_with_ctrl(stack_list):
    """
    A click with ctrl held has a signal of its own, also for the active row.

    """
    ctrl_clicked = []
    stack_list.ctrl_clicked.connect(ctrl_clicked.append)
    for name in ("c", "b"):
        QtTest.QTest.mouseClick(stack_list._row(name), LEFT, QtCore.Qt.ControlModifier, QtCore.QPoint(60, 12))

    assert ctrl_clicked == ["c", "b"]
    assert stack_list.emitted == []


# ----------------------------------------------------------------------------------------------------------------------
def test_fitting_the_rows(qt_application):
    """
    A list which fits its rows is as tall as they need, so that none are cut
    off, and grows and shrinks with them.

    """
    window = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(window)
    widget = library.StackList(fits_rows=True)
    layout.addWidget(widget)
    layout.addStretch(1)
    window.resize(260, 500)
    window.show()

    heights = []
    for names in (["a"], ["a", "b", "c", "d"], ["a", "b"]):
        widget.set_rows(names=names)
        for _ in range(3):
            QtWidgets.QApplication.processEvents()
        last_row = widget._row(names[-1])
        assert last_row.visibleRegion().boundingRect().height() == last_row.height()
        assert widget._container.height() == widget._scroll_area.viewport().height()
        heights.append(widget.height())

    assert heights[0] < heights[2] < heights[1]
    window.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_rows_are_kept(stack_list):
    """
    A row which stays keeps its widgets, wherever it goes, and only new rows
    are given new ones.

    """
    widgets = {name: stack_list.row_widgets(name)[0] for name in stack_list.rows()}

    stack_list.set_rows(names=["c", "new", "a", "base"], active="b")
    assert stack_list.rows() == ["c", "new", "a", "base"]
    assert stack_list.active() is None
    for name in ("c", "a", "base"):
        assert stack_list.row_widgets(name) == [widgets[name]]

    QtWidgets.QApplication.processEvents()
    tops = [stack_list._row(name).y() for name in stack_list.rows()]
    assert tops == sorted(tops)
    with pytest.raises(KeyError):
        stack_list.row_widgets("b")
    with pytest.raises(ValueError):
        stack_list.set_rows(names=["a", "a"])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "target", "index"),
    [
        ("a", "b", 1),
        ("a", "c", 2),
        ("c", "a", 0),
        ("a", "base", 2),
        ("b", "b", None),
    ],
)
def test_dragging(stack_list, name, target, index):
    """
    A row goes where it is let go of, never below the pinned one, and nothing is
    asked for when it ends where it was.

    """
    # -- Past the middle of the target, on the side it is coming from
    rows = stack_list.rows()
    centre = stack_list._row(target).geometry().center().y()
    offset = 4 if rows.index(target) > rows.index(name) else -4
    drag(widget=stack_list, name=name, target_y=centre + offset)

    assert stack_list.emitted == ([("moved", name, index)] if index is not None else [])
    assert stack_list._drop_line.isHidden()
    assert stack_list.rows() == rows


# ----------------------------------------------------------------------------------------------------------------------
def test_the_pinned_row(stack_list):
    """
    It can be made active, and nothing else.

    """
    drag(widget=stack_list, name="base", target_y=0)
    stack_list.edit_name("base")
    assert not stack_list._row("base").is_editing()
    assert ("moved", "base", 0) not in stack_list.emitted

    stack_list.set_rows(names=stack_list.rows(), active="base")
    for button in (stack_list._remove_button, stack_list._up_button, stack_list._down_button):
        assert not button.isEnabled()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons(stack_list):
    """
    They work on the active row, and are off when they would do nothing.

    """
    for button in (
        stack_list._add_button,
        stack_list._remove_button,
        stack_list._up_button,
        stack_list._down_button,
    ):
        button.click()
    assert stack_list.emitted == [
        ("add_requested",),
        ("remove_requested", "b"),
        ("moved", "b", 0),
        ("moved", "b", 2),
    ]

    stack_list.set_rows(names=stack_list.rows(), active="a")
    assert not stack_list._up_button.isEnabled()
    stack_list.set_rows(names=stack_list.rows(), active="c")
    assert not stack_list._down_button.isEnabled()


# ----------------------------------------------------------------------------------------------------------------------
def test_renaming(stack_list):
    """
    Enter gives the new name once. Escape, an empty name and the same name
    give nothing, and the row keeps its name until set_rows.

    """
    row = stack_list._row("a")
    for text, key in (("tidy", QtCore.Qt.Key_Return), ("no", QtCore.Qt.Key_Escape), ("  ", QtCore.Qt.Key_Return)):
        QtTest.QTest.mouseDClick(row, LEFT, NO_KEYS, QtCore.QPoint(60, 12))
        assert row.is_editing()
        QtTest.QTest.keyClicks(row._editor, text)
        QtTest.QTest.keyClick(row._editor, key)
        assert not row.is_editing()

    assert [entry for entry in stack_list.emitted if entry[0] == "renamed"] == [("renamed", "a", "tidy")]
    assert row.name() == "a"


# ----------------------------------------------------------------------------------------------------------------------
def test_search_field(qt_application):
    """
    Typing is given once it pauses, clearing at once, and nothing twice.

    """
    field = library.SearchField(delay=20)
    searches = []
    field.search_changed.connect(searches.append)

    QtTest.QTest.keyClicks(field, "arm ")
    assert searches == []
    QtTest.QTest.qWait(80)
    assert searches == ["arm"]

    QtTest.QTest.keyClick(field, QtCore.Qt.Key_Return)
    QtTest.QTest.keyClick(field, QtCore.Qt.Key_Escape)
    assert searches == ["arm", ""]
    assert field.search() == field.text() == ""


# ----------------------------------------------------------------------------------------------------------------------
def test_every_icon_loads(qt_application):
    """
    Each svg gives something to draw, and is preferred over a png.

    """
    folder = os.path.dirname(resources.icon("eye"))
    names = [os.path.splitext(file_name)[0] for file_name in os.listdir(folder)]
    assert len(names) >= 14
    for name in names:
        assert resources.icon(name).endswith(f"{name}.svg")
        image = QtGui.QIcon(resources.icon(name)).pixmap(16, 16).toImage()
        assert any(
            image.pixelColor(x, y).alpha()
            for x in range(image.width())
            for y in range(image.height())
        ), name
    assert resources.app_icon().endswith("app.png")


# ----------------------------------------------------------------------------------------------------------------------
def test_the_library_knows_nothing_of_the_model():
    """
    The widgets only import Qt, each other, the supporting files and the icons.

    """
    folder = os.path.dirname(library.__file__)
    for file_name in ("panel_header.py", "search_field.py", "stack_list.py", "flat_icon_button.py"):
        with open(os.path.join(folder, file_name), encoding="utf-8") as stream:
            tree = ast.parse(stream.read())

        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            allowed = node.level == 1 or node.module == "supporting" or [name.name for name in node.names] == ["resources"]
            assert allowed, f"{file_name} imports {node.module}"
