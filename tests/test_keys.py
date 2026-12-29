"""
Tests the canonical form of key presses, the Qt key filter which gives them to
the App, and that a running interaction sees a key before the shortcuts.
"""
import os

import pytest

from skinned_alive.application import canonical_key


# -- The canonical form
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("key", "modifiers", "expected"),
    [
        ("b", [], "b"),
        ("B", [], "b"),
        ("Z", ["Shift", "Control"], "ctrl+shift+z"),
        ("z", ["meta", "shift", "alt", "ctrl"], "ctrl+alt+shift+meta+z"),
        ("z", ["Control", "Control"], "ctrl+z"),
        ("\x1a", ["Control"], "ctrl+z"),
        ("Escape", [], "escape"),
        ("Return", [], "enter"),
        ("ArrowUp", ["Shift"], "shift+up"),
        (" ", [], "space"),
        ("F5", [], "f5"),
        ("[", [], "["),
        ("Shift", ["Shift"], None),
        ("Control", ["Control"], None),
        ("", [], None),
        ("z", ["Hyper"], "z"),
    ],
)
def test_canonical_key(key, modifiers, expected):
    """
    Checks canonical_key lower cases keys, orders modifiers, names special
    keys, and gives None for a modifier pressed alone or no key.

    Args:
        key: The key pressed.
        modifiers: The modifiers held.
        expected: The canonical key, or None.

    """
    assert canonical_key(key=key, modifiers=modifiers) == expected


# -- An interaction sees keys first
# ----------------------------------------------------------------------------------------------------------------------
def test_an_interaction_sees_a_key_before_the_shortcuts(app):
    """
    Checks a running viewport interaction which uses a key stops it reaching
    the shortcuts, and that the shortcut has it once the interaction ends.

    Args:
        app: The App fixture.

    """
    offscreen = pytest.importorskip("rendercanvas.offscreen")
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(64, 64)))

    called = []
    app.shortcuts.register_shortcut(
        identifier="test.escape",
        callable_object=lambda: called.append("shortcut"),
        default_keys=["escape"],
    )

    viewport.begin_interaction(handlers={"key_down": lambda key: key == "escape"})
    assert app.handle_key("escape")
    assert called == []

    # -- Without the interaction, the shortcut has the key
    viewport.end_interaction()
    assert app.handle_key("escape")
    assert called == ["shortcut"]


# -- The Qt filter
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def qt_application():
    """
    Gives the QApplication, creating one with the offscreen platform if
    there is none yet.

    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
def key_press(key, modifiers):
    """
    Makes a Qt key press event.

    Args:
        key: The Qt key.
        modifiers: The Qt modifiers held.

    Returns:
        The QKeyEvent.

    """
    from PySide6 import QtCore, QtGui

    return QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers)


# ----------------------------------------------------------------------------------------------------------------------
def test_qt_events_become_canonical_keys(qt_application):
    """
    Checks Qt key events are turned into canonical keys, and a modifier alone
    into None.

    Args:
        qt_application: The QApplication.

    """
    from PySide6 import QtCore
    from skinned_alive.ui import from_qt_event

    Qt = QtCore.Qt
    control_shift = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier

    assert from_qt_event(key_press(Qt.Key.Key_Z, control_shift)) == "ctrl+shift+z"
    assert from_qt_event(key_press(Qt.Key.Key_B, Qt.KeyboardModifier.NoModifier)) == "b"
    assert from_qt_event(key_press(Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)) == "escape"
    assert from_qt_event(key_press(Qt.Key.Key_F2, Qt.KeyboardModifier.NoModifier)) == "f2"
    assert from_qt_event(key_press(Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier)) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_the_filter_gives_keys_to_the_app(app, qt_application):
    """
    Checks the key filter gives a key pressed on the canvas to the app's
    shortcuts once, and leaves a text field's keys to it.

    Args:
        app: The App fixture.
        qt_application: The QApplication.

    """
    from PySide6 import QtCore, QtWidgets
    from skinned_alive.ui import install_key_filter

    Qt = QtCore.Qt
    called = []
    app.shortcuts.register_shortcut(
        identifier="test.ctrl_k",
        callable_object=lambda: called.append("ctrl+k"),
        default_keys=["ctrl+k"],
    )

    window = QtWidgets.QWidget()
    canvas = QtWidgets.QWidget(window)
    canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    text = QtWidgets.QLineEdit(window)
    window.show()

    key_filter = install_key_filter(app=app)
    try:
        # -- With the canvas focused, the key is used once and goes no further
        canvas.setFocus()
        qt_application.processEvents()
        event = key_press(Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
        QtWidgets.QApplication.sendEvent(canvas, event)
        assert called == ["ctrl+k"]

        # -- A text field keeps its keys
        text.setFocus()
        qt_application.processEvents()
        QtWidgets.QApplication.sendEvent(text, key_press(Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier))
        assert called == ["ctrl+k"]

    finally:
        qt_application.removeEventFilter(key_filter)
        window.close()
        window.deleteLater()
