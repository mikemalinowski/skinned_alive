"""
Passes Qt key presses to the App, in the canonical form of
skinned_alive.application._keys.

The filter is installed on the QApplication, so it sees every key press
before any widget does. That matters for the viewport: its canvas takes focus
and handles keys itself without passing them on, so a main window would
otherwise never see them. Keys are read from the Qt key code rather than the
text, as the text of a letter pressed with ctrl is a control character.

    window = MainWindow(app)
    install_key_filter(app=app, scope=window)

Give it the widget which holds the interface as its scope. Without one it takes
the keys of every window there is, which inside another application would be the
windows of that application as well.
"""
import weakref
from typing import Any

from PySide6 import QtCore, QtWidgets

from ..application._keys import canonical_key

Qt = QtCore.Qt

# -- Qt keys which have a name rather than a character
_QT_NAMED_KEYS = {
    Qt.Key.Key_Escape: "escape",
    Qt.Key.Key_Return: "enter",
    Qt.Key.Key_Enter: "enter",
    Qt.Key.Key_Tab: "tab",
    Qt.Key.Key_Backtab: "tab",
    Qt.Key.Key_Space: "space",
    Qt.Key.Key_Backspace: "backspace",
    Qt.Key.Key_Delete: "delete",
    Qt.Key.Key_Insert: "insert",
    Qt.Key.Key_Up: "up",
    Qt.Key.Key_Down: "down",
    Qt.Key.Key_Left: "left",
    Qt.Key.Key_Right: "right",
    Qt.Key.Key_Home: "home",
    Qt.Key.Key_End: "end",
    Qt.Key.Key_PageUp: "pageup",
    Qt.Key.Key_PageDown: "pagedown",
    **{
        Qt.Key(Qt.Key.Key_F1.value + offset): f"f{offset + 1}"
        for offset in range(12)
    },
}

# -- Qt modifiers, by the names canonical_key knows
_QT_MODIFIERS = (
    (Qt.KeyboardModifier.ControlModifier, "ctrl"),
    (Qt.KeyboardModifier.AltModifier, "alt"),
    (Qt.KeyboardModifier.ShiftModifier, "shift"),
    (Qt.KeyboardModifier.MetaModifier, "meta"),
)

# -- The property of any other widget which keeps every key it is given
TAKES_KEYS = "skinned_alive_takes_keys"

# -- Widgets which take typed text, and so keep every key they are given
_TEXT_INPUT_TYPES = (
    QtWidgets.QLineEdit,
    QtWidgets.QTextEdit,
    QtWidgets.QPlainTextEdit,
    QtWidgets.QAbstractSpinBox,
)


# ----------------------------------------------------------------------------------------------------------------------
def from_qt_event(event: Any) -> str | None:
    """
    Turns a Qt key event into the canonical form.

    Args:
        event: The QKeyEvent.

    Returns:
        The key, such as "ctrl+shift+z", or None if it was only a modifier
        or is a key with no canonical form.

    """
    code = event.key()

    try:
        qt_key = Qt.Key(code)
    except ValueError:
        qt_key = None

    # -- A named key, or otherwise the character the key code stands for
    if qt_key in _QT_NAMED_KEYS:
        key = _QT_NAMED_KEYS[qt_key]
    elif 0x20 < code < 0x110000:
        key = chr(code)
    else:
        return None

    modifiers = [
        name
        for flag, name in _QT_MODIFIERS
        if event.modifiers() & flag
    ]
    return canonical_key(
        key=key,
        modifiers=modifiers,
    )


# ----------------------------------------------------------------------------------------------------------------------
def takes_text(widget: Any) -> bool:
    """
    Says whether a widget takes typed text, and so should keep its keys. One which
    wants them for something else has the property TAKES_KEYS.

    Args:
        widget: The widget with focus, or None.

    Returns:
        True if keys typed into it should not become shortcuts.

    """
    if widget is None:
        return False

    if isinstance(widget, _TEXT_INPUT_TYPES) or widget.property(TAKES_KEYS):
        return True

    return isinstance(widget, QtWidgets.QComboBox) and widget.isEditable()


# ----------------------------------------------------------------------------------------------------------------------
def is_in_scope(widget: QtWidgets.QWidget, scope: QtWidgets.QWidget | None) -> bool:
    """
    Says whether a widget belongs to the interface, rather than to another
    application which it is inside of.

    Args:
        widget: The widget.
        scope: The widget which holds the interface, or None when everything is
            part of it.

    Returns:
        True without a scope, if the widget belongs to it, or if the widget is the
        window it is in.

    """
    if scope is None or widget is scope.window():
        return True

    # -- Not isAncestorOf, as that stops at a window, and a floating panel is
    # -- one
    while widget is not None and widget is not scope:
        widget = widget.parentWidget()
    return widget is not None


# ----------------------------------------------------------------------------------------------------------------------
class KeyFilter(QtCore.QObject):
    """
    Gives every key press in the application to App.handle_key, and keeps
    the press from going any further when the App used it. App.handle_key_up is
    told when each of those keys is let go of.

    With a scope, only keys pressed in that widget are used, or in something
    which belongs to it, such as a floating panel.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app: Any, scope: QtWidgets.QWidget | None = None, parent: QtCore.QObject | None = None):
        """
        Creates the filter. Only a weak reference to the App is kept.

        Args:
            app: The App to give the keys to.
            scope: The widget whose keys to use, or None for every key. It must
                outlive the filter, as it does when it is the parent.
            parent: The Qt parent, which keeps the filter alive.

        """
        super().__init__(parent)
        self._app_reference = weakref.ref(app)
        self._scope = scope

        # -- The keys which are held, as {Qt key code: the key the App was given}
        self._held: dict[int, str] = {}

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        """
        Handles a key press the first time Qt delivers it. Qt passes a press
        to the window and then to the focus widget, and on to its parents if
        nobody accepts it, so only the delivery to the focus widget is used,
        or to the window when nothing has focus.

        Args:
            watched: The object the event is being delivered to.
            event: The event.

        Returns:
            True if the App used the key, which stops it going any further.

        """
        if event.type() == QtCore.QEvent.Type.KeyRelease and not event.isAutoRepeat():
            self._release(codes=[event.key()])
            return False

        # -- The release of a key goes to whichever window has the focus by then,
        # -- so without this it would seem to be held for ever
        if event.type() in (QtCore.QEvent.Type.ApplicationDeactivate, QtCore.QEvent.Type.WindowDeactivate):
            self._release(codes=list(self._held))
            return False

        if event.type() != QtCore.QEvent.Type.KeyPress:
            return False

        # -- Held keys repeat, which would toggle a tool on and off
        if event.isAutoRepeat():
            return False

        focus = QtWidgets.QApplication.focusWidget()
        if focus is not None:
            if watched is not focus:
                return False
        elif not (isinstance(watched, QtWidgets.QWidget) and watched.isWindow()):
            return False

        if takes_text(widget=focus) or not is_in_scope(widget=watched, scope=self._scope):
            return False

        # -- An open menu or popup has the keys until it closes
        if QtWidgets.QApplication.activePopupWidget() is not None:
            return False

        app = self._app_reference()
        key = from_qt_event(event=event)
        if app is None or key is None:
            return False

        # -- A drag in a panel, such as of a weight, has escape for itself, and
        # -- nothing should be undone or switched under it. One in a viewport is
        # -- the running interaction's, which handle_key asks first.
        canvases = [
            viewport.canvas
            for viewport in app.viewports()
        ]
        is_dragging = QtWidgets.QApplication.mouseButtons() != Qt.MouseButton.NoButton
        if is_dragging and watched not in canvases:
            return False

        self._held[event.key()] = key
        return app.handle_key(key=key)

    # ------------------------------------------------------------------------------------------------------------------
    def _release(self, codes: list[int]) -> None:
        """
        Tells the App which keys were let go of. Qt delivers a release more than
        once, and only the first counts.

        Args:
            codes: The Qt key codes. Those the App was not given are left out.

        """
        app = self._app_reference()
        for code in codes:
            key = self._held.pop(code, None)
            if app is not None and key is not None:
                app.handle_key_up(key=key)


# ----------------------------------------------------------------------------------------------------------------------
def install_key_filter(app: Any, scope: QtWidgets.QWidget | None = None) -> KeyFilter:
    """
    Installs a KeyFilter on the QApplication, which must already exist. The
    scope owns the filter, or the QApplication when there is none, and it goes
    when its owner does.

    Args:
        app: The App to give the keys to.
        scope: The widget whose keys to use, along with those of its floating
            panels, or None for the keys of every window.

    Returns:
        The filter, which can be removed again with
        QApplication.instance().removeEventFilter(filter).

    """
    application = QtWidgets.QApplication.instance()
    key_filter = KeyFilter(
        app=app,
        scope=scope,
        parent=scope or application,
    )
    application.installEventFilter(key_filter)
    return key_filter
