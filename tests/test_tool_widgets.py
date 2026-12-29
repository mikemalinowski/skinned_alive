"""
The widgets which tools are made of: containers with a depth, right-click menus, and
buttons for a preference.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtGui, QtTest, QtWidgets

from skinned_alive import preferences
from skinned_alive.ui.widgets import library

COLOUR = QtGui.QColor("#e2a050")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def qt_application():
    """
    Gives the QApplication.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def setting():
    """
    Declares a preference as a tool does.

    Returns:
        A function which declares one and gives its id.

    """
    def declare(value):
        """
        Declares the preference.

        Args:
            value: Its default.

        Returns:
            Its id.

        """
        preference_id = f"internal.test.{type(value).__name__}"
        preferences.declare_preference(
            preference_id=preference_id,
            default_value=value,
            ui_type="string",
        )
        return preference_id

    return declare


# ----------------------------------------------------------------------------------------------------------------------
def show(widget):
    """
    Lays a widget out without it being seen.

    Args:
        widget: The widget.

    """
    widget.setAttribute(QtCore.Qt.WA_DontShowOnScreen)
    widget.show()
    widget.resize(widget.sizeHint())
    QtWidgets.QApplication.processEvents()
    widget.resize(widget.sizeHint())


# ----------------------------------------------------------------------------------------------------------------------
def filled(count, **kwargs):
    """
    Makes a container of 20 pixel squares.

    Args:
        count: How many.
        **kwargs: What to give the container.

    Returns:
        The container and its squares.

    """
    container = library.BorderedContainer(spacing=2, margin=3, **kwargs)
    for index in range(count):
        square = QtWidgets.QWidget()
        square.setFixedSize(20, 20)
        container.add_widget(square, label=str(index))
    show(container)
    return container, container.widgets()


# ----------------------------------------------------------------------------------------------------------------------
def places(squares):
    """
    Gives the column and row of each square.

    Args:
        squares: The squares.

    Returns:
        [(column, row)].

    """
    return [
        ((square.x() - 3) // 22, (square.y() - 3) // 22)
        for square in squares
    ]


# -- Depth
# ----------------------------------------------------------------------------------------------------------------------
def test_depth_fills_across_first():
    """
    A vertical container goes across and then down, and a horizontal one the
    other way. The last keeps its place on the left.

    """
    container, squares = filled(5, orientation=QtCore.Qt.Vertical, depth=2)
    assert places(squares) == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]
    assert (container.width(), container.height()) == (48, 70)

    container, squares = filled(5, orientation=QtCore.Qt.Horizontal, depth=2)
    assert places(squares) == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("directly", [True, False])
def test_hiding_closes_the_gap(directly):
    """
    Those after a hidden widget move up, whichever way it is hidden, and go back
    when it is shown.

    Args:
        directly: Whether to hide the widget itself.

    """
    container, squares = filled(4, orientation=QtCore.Qt.Vertical, depth=2)
    before = places(squares)

    squares[1].hide() if directly else container.hide_widget_by_label("1")
    show(container)
    assert places([squares[0], squares[2], squares[3]]) == [(0, 0), (1, 0), (0, 1)]

    squares[1].show() if directly else container.show_widget_by_label("1")
    show(container)
    assert places(squares) == before


# ----------------------------------------------------------------------------------------------------------------------
def test_the_depth_is_kept_with_one_widget():
    """
    There is room for as many as go beside each other, however few there are.

    """
    for orientation, side in ((QtCore.Qt.Vertical, "width"), (QtCore.Qt.Horizontal, "height")):
        one, two = (
            filled(count, orientation=orientation, depth=2)[0]
            for count in (1, 2)
        )
        show(one)
        show(two)
        assert getattr(one, side)() == getattr(two, side)()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_widget_over_the_whole_depth():
    """
    It has a row of its own, and removing one closes the gap.

    """
    container, squares = filled(1, orientation=QtCore.Qt.Vertical, depth=2)
    wide = QtWidgets.QWidget()
    wide.setMinimumSize(20, 10)
    container.add_widget(wide, label="wide", whole_depth=True)
    last = QtWidgets.QWidget()
    last.setFixedSize(20, 20)
    container.add_widget(last, label="last")
    show(container)
    assert wide.y() > squares[0].y() and last.y() > wide.y()
    assert wide.width() == container.width() - 6

    container.remove_widget_by_label("wide")
    show(container)
    assert places([last]) == [(1, 0)]


# -- Menus
# ----------------------------------------------------------------------------------------------------------------------
def test_any_widget_can_have_a_menu():
    """
    The menu is made again for each right-click, says why an entry can not be
    used, and calls the tool.

    """
    chosen = []
    menus = []

    def create_menu():
        """
        Makes the menu.

        """
        menu = library.ContextMenu()
        menu.add_item(label="Set Target", callback=lambda: chosen.append("set"))
        menu.add_item(label="Clear Target", callback=lambda: chosen.append("clear"), disabled_reason="none is set")
        menus.append(menu)
        return menu

    widget = QtWidgets.QWidget()
    library.add_context_menu(widget=widget, create_menu=create_menu)
    show(widget)
    for _ in range(2):
        event = QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, QtCore.QPoint(1, 1), QtCore.QPoint(1, 1))
        QtWidgets.QApplication.sendEvent(widget, event)

    assert len(menus) == 2
    set_action, clear_action = menus[1].actions()
    assert clear_action.text() == "Clear Target (none is set)" and not clear_action.isEnabled()
    set_action.trigger()
    assert chosen == ["set"]
    menus[1].close()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_button_has_options_or_a_menu():
    """
    A ColourButton shows the menu it is given, and refuses both.

    """
    made = []
    button = library.ColourButton(
        label="Match",
        colour=COLOUR,
        create_menu=lambda: made.append(library.ContextMenu()) or made[-1],
    )
    show(button)
    button.contextMenuEvent(None)
    assert len(made) == 1 and "menu" in button.toolTip()
    made[0].close()

    with pytest.raises(ValueError):
        library.ColourButton(label="Both", colour=COLOUR, create_menu=lambda: None, create_options=lambda: None)


# -- Settings
# ----------------------------------------------------------------------------------------------------------------------
def test_switch_setting(setting):
    """
    A click changes the preference, and the button follows it.

    """
    preference_id = setting(True)
    button = library.switch_setting(preference_id=preference_id, label="Selected Only", colour=COLOUR)
    assert button.isChecked()
    button.click()
    assert preferences.get_preference(preference_id) is False and not button.isChecked()
    preferences.set_preference(preference_id, True)
    assert button.isChecked()


# ----------------------------------------------------------------------------------------------------------------------
def test_choice_setting(setting):
    """
    Two choices are swapped by a click, and more are listed.

    """
    preference_id = setting("add")
    two = library.choice_setting(
        preference_id=preference_id,
        label="Mode",
        choices={"add": "Add", "remove": "Remove"},
        colour=COLOUR,
    )
    two.click()
    assert preferences.get_preference(preference_id) == "remove"
    assert two.toolTip().startswith("Mode: Remove")

    many = library.choice_setting(
        preference_id=preference_id,
        label="Mode",
        choices={"add": "Add", "remove": "Remove", "scale": "Scale"},
        colour=COLOUR,
    )
    show(many)
    many.click()
    menu = many.findChild(library.ContextMenu)
    assert preferences.get_preference(preference_id) == "remove"
    assert [action.isChecked() for action in menu.actions()] == [False, True, False]
    menu.actions()[2].trigger()
    menu.close()
    assert preferences.get_preference(preference_id) == "scale"
    assert many.active_choice() == "scale"


# ----------------------------------------------------------------------------------------------------------------------
def test_number_setting_is_stored_when_the_drag_ends(setting):
    """
    A logarithmic number doubles for so many pixels. It is only stored once let
    go of.

    """
    preference_id = setting(5.0)
    button = library.number_setting(
        preference_id=preference_id,
        label="Radius",
        colour=COLOUR,
        min_value=0.001,
        max_value=1000000.0,
        logarithmic=True,
    )
    show(button)
    middle = button.rect().center()
    end = middle + QtCore.QPoint(int(button.DOUBLING_PIXELS), 0)
    QtTest.QTest.mousePress(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, middle)
    QtTest.QTest.mouseMove(button, end)
    assert button.value() == pytest.approx(10.0)
    assert preferences.get_preference(preference_id) == 5.0
    QtTest.QTest.mouseRelease(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, end)
    assert preferences.get_preference(preference_id) == pytest.approx(10.0)

    preferences.set_preference(preference_id, 0.5)
    assert button.value() == 0.5 and button.toolTip().startswith("Radius: 0.5")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("value", "text"),
    [(5.0, "5"), (0.25, "0.25"), (0.001, "1e-3"), (0.00001, "1e-5"), (12.34, "12.3"), (12000.0, "12k"), (1e6, "1M")],
)
def test_a_number_is_short_enough(value, text):
    """
    Any size of number fits on the button.

    Args:
        value: The number.
        text: What is written.

    """
    button = library.NumberButton(label="Radius", value=value, min_value=1e-5, max_value=1e6, logarithmic=True)
    assert button.text() == text


# ----------------------------------------------------------------------------------------------------------------------
def test_settings_let_go_of_the_signal(setting):
    """
    Nothing is left listening once the buttons are deleted.

    """
    preference_id = setting(1.0)
    preferences.set_preference(preference_id, 2.0)
    button = library.number_setting(
        preference_id=preference_id,
        label="Strength",
        colour=COLOUR,
        min_value=0.0,
        max_value=10.0,
    )
    button.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    preferences.set_preference(preference_id, 3.0)


# -- Keys and double clicks on a number
# ----------------------------------------------------------------------------------------------------------------------
def drag_to(button, pixels, modifiers=QtCore.Qt.NoModifier):
    """
    Moves the mouse during a drag, with keys held.

    Args:
        button: The button, which has been pressed at 5, 5.
        pixels: How far right of the press to go.
        modifiers: The keys.

    """
    position = QtCore.QPointF(5 + pixels, 5)
    event = QtGui.QMouseEvent(
        QtCore.QEvent.MouseMove,
        position,
        button.mapToGlobal(position),
        QtCore.Qt.NoButton,
        QtCore.Qt.LeftButton,
        modifiers,
    )
    QtWidgets.QApplication.sendEvent(button, event)


# ----------------------------------------------------------------------------------------------------------------------
def test_keys_change_the_speed_of_a_drag():
    """
    Ctrl makes each pixel count for a quarter and shift for double, from when the key is
    pressed until it is let go of, without the value jumping.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    button = library.NumberButton(label="Offset", value=0.0, min_value=-100.0, max_value=100.0)
    control, shift = QtCore.Qt.ControlModifier, QtCore.Qt.ShiftModifier
    QtTest.QTest.mousePress(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(5, 5))
    values = []
    for pixels, modifiers in (
        (20, QtCore.Qt.NoModifier),
        (20, control),
        (40, control),
        (40, shift),
        (50, shift),
        (60, control | shift),
        (50, QtCore.Qt.NoModifier),
    ):
        drag_to(button=button, pixels=pixels, modifiers=modifiers)
        values.append(button.value())
    assert values == [20.0, 20.0, 25.0, 25.0, 45.0, 50.0, 40.0]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_double_click_resets_a_number():
    """
    It goes back to what it was given, but not when the first press was a drag, or when
    it was given nothing.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    left, no_keys, place = QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(5, 5)
    button = library.NumberButton(label="Offset", value=30.0, min_value=-100.0, max_value=100.0, reset_value=2.0)
    resets = []
    button.value_reset.connect(resets.append)
    assert "double-click to reset" in button.toolTip()

    QtTest.QTest.mousePress(button, left, no_keys, place)
    drag_to(button=button, pixels=20)
    QtTest.QTest.mouseRelease(button, left, no_keys, place)
    double_click = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonDblClick,
        QtCore.QPointF(place),
        button.mapToGlobal(QtCore.QPointF(place)),
        left,
        left,
        no_keys,
    )
    QtWidgets.QApplication.sendEvent(button, double_click)
    drag_to(button=button, pixels=-10)
    QtTest.QTest.mouseRelease(button, left, no_keys, place)
    assert (button.value(), resets) == (40.0, [])

    # -- The mouse gives a whole click first, which mouseDClick leaves out
    QtTest.QTest.mouseClick(button, left, no_keys, place)
    QtTest.QTest.mouseDClick(button, left, no_keys, place)
    drag_to(button=button, pixels=30)
    QtTest.QTest.mouseRelease(button, left, no_keys, place)
    assert (button.value(), resets) == (2.0, [2.0])

    plain = library.NumberButton(label="Radius", value=30.0, min_value=0.0, max_value=100.0)
    QtTest.QTest.mouseClick(plain, left, no_keys, place)
    QtTest.QTest.mouseDClick(plain, left, no_keys, place)
    QtTest.QTest.mouseRelease(plain, left, no_keys, place)
    assert plain.value() == 30.0
    assert "reset" not in plain.toolTip()
