"""
Shows the help of whatever the mouse is on while shift is held.

A widget says what to show with properties, which any QWidget can have:

    button.setProperty("skinned_alive_tooltip", "forward_flood_axis")

    skinned_alive_tooltip       the name of a page, see skinned_alive/extensions/help/base.py
    skinned_alive_shortcuts     a list of the identifiers of shortcuts, to show their keys
    skinned_alive_status        what the tool is set to now, such as "Target: spine_02"
    skinned_alive_value         what is written beside the name, such as "0.5"
    skinned_alive_hint          what the mouse does, such as "Drag to change"
    skinned_alive_icon          the file path of an icon
    skinned_alive_colour        the QColor for this and everything in it
    skinned_alive_goes_below    True to show the help of everything in this below it,
                                such as for a row of buttons

The buttons in ui/widgets/library set the value, the hint and the icon themselves, and
the tools column sets the colour. The page of a widget is that of the nearest parent
which has one, so a tool can have a single page for all of its buttons.
"""
import html
import logging
import os
import weakref
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from .keys import is_in_scope, takes_text
from .widgets.rich_tool_tip import KeyRow, RichToolTip, RichToolTipContent
from .widgets.supporting import theme
from ..extensions.help.base import CLIP_FILES, TEXT_FILE, HelpPage, help_pages

log = logging.getLogger(__name__)

PAGE = "skinned_alive_tooltip"
SHORTCUTS = "skinned_alive_shortcuts"
STATUS = "skinned_alive_status"
VALUE = "skinned_alive_value"
HINT = "skinned_alive_hint"
ICON = "skinned_alive_icon"
COLOUR = "skinned_alive_colour"
GOES_BELOW = "skinned_alive_goes_below"

# -- What is added to a plain tool tip when there is a page
MORE = "Hold Shift for more"

# -- The events which are looked at. Every event in the application comes through here,
# -- so the rest have to be passed on quickly.
_EVENTS = frozenset(
    {
        QtCore.QEvent.KeyPress,
        QtCore.QEvent.KeyRelease,
        QtCore.QEvent.Enter,
        QtCore.QEvent.Leave,
        QtCore.QEvent.MouseButtonPress,
        QtCore.QEvent.Wheel,
        QtCore.QEvent.ToolTip,
        QtCore.QEvent.WindowDeactivate,
        QtCore.QEvent.ApplicationDeactivate,
    },
)


# ----------------------------------------------------------------------------------------------------------------------
class RichToolTips(QtCore.QObject):
    """
    Watches for shift, and opens a RichToolTip beside the widget the mouse is on. It
    goes when shift is let go of, when the mouse leaves, and for a click, a scroll or
    any other key.

    With ctrl held as well, it says which page it is and where the files are, for
    whoever is writing it.

    Only widgets inside its scope are ever shown help for, as the rest may belong to
    another application.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app: Any, scope: QtWidgets.QWidget):
        """
        Creates it. Only a weak reference to the App is kept.

        Args:
            app: The App whose shortcuts to show the keys of.
            scope: The widget which holds the interface, which owns this.

        """
        super().__init__(scope)
        self._app_reference = weakref.ref(app)
        self._scope = scope
        self._panel: RichToolTip | None = None

        self._is_shift_held = False
        self._shows_details = False

        # -- The mouse can pass over several widgets before Qt is done telling us, and
        # -- only where it ends up matters
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.update)

    # ------------------------------------------------------------------------------------------------------------------
    def panel(self) -> RichToolTip | None:
        """
        Gives what the help is shown in.

        Returns:
            The panel, or None if nothing has been shown yet.

        """
        return self._panel

    # ------------------------------------------------------------------------------------------------------------------
    def hide(self) -> None:
        """
        Hides the panel, until shift is next pressed.

        """
        self._is_shift_held = False
        self._shows_details = False
        self._timer.stop()
        if self._panel is not None:
            self._panel.hide()

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Shows the help of the widget under the mouse, or hides the panel when it has
        none.

        """
        widget = QtWidgets.QApplication.widgetAt(QtGui.QCursor.pos()) if self._is_shift_held else None
        content = self.content(widget=widget) if widget is not None else None
        if content is None:
            if self._panel is not None:
                self._panel.hide()
            return

        if self._panel is None:
            self._panel = RichToolTip(parent=self._scope)
        QtWidgets.QToolTip.hideText()
        self._panel.set_content(content=content)

        # -- Beside the whole tool, so that it does not cover the other buttons
        parents = self._parents(widget=widget)
        outermost = [
            parent
            for parent in parents
            if parent.property(PAGE)
        ][-1]
        self._panel.show_beside(
            area=QtCore.QRect(outermost.mapToGlobal(QtCore.QPoint(0, 0)), outermost.size()),
            top=widget.mapToGlobal(QtCore.QPoint(0, 0)).y(),
            goes_below=bool(_nearest(widgets=parents, name=GOES_BELOW)),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def content(self, widget: QtWidgets.QWidget) -> RichToolTipContent | None:
        """
        Gathers what to show for a widget.

        Args:
            widget: The widget, which the mouse is on.

        Returns:
            What to show, or None when it has no page or is not inside the scope.

        """
        parents = self._parents(widget=widget)
        owner, page = self._find_page(parents=parents)
        if owner is None:
            return None

        # -- These may be about one button of a tool which has a single page
        near = parents[:parents.index(owner) + 1]
        colour = _nearest(widgets=parents, name=COLOUR)
        return RichToolTipContent(
            title=self._title(owner=owner, page=page),
            colour=QtGui.QColor(colour) if colour else QtGui.QColor(theme.ACCENT),
            text=page.text if page is not None else "This page has not been written yet.",
            folder=page.folder if page is not None else "",
            clips=page.clips if page is not None else (),
            value=owner.property(VALUE) or "",
            icon_path=owner.property(ICON) or "",
            status=_nearest(widgets=near, name=STATUS) or "",
            key_rows=self._key_rows(identifiers=_nearest(widgets=near, name=SHORTCUTS) or ()),
            hint=owner.property(HINT) or "",
            details=self._details(name=owner.property(PAGE), page=page) if self._shows_details else (),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        """
        Follows the keys and the mouse. Nothing is kept from the widgets, apart from
        plain tool tips which this shows in its own way.

        Args:
            watched: The object the event is being delivered to.
            event: The event.

        Returns:
            True for a tool tip which has been dealt with.

        """
        kind = event.type()
        if kind not in _EVENTS:
            return False

        if kind == QtCore.QEvent.ToolTip:
            return self._on_tool_tip(widget=watched, event=event)
        if kind in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
            self._on_key(event=event)
        elif kind in (QtCore.QEvent.Enter, QtCore.QEvent.Leave):
            if self._is_shift_held:
                self._timer.start()

        # -- A click, a scroll, or going to another window
        elif self._is_shift_held:
            self.hide()
        return False

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _on_key(self, event: QtGui.QKeyEvent) -> None:
        """
        Shows or hides the panel for a key. Qt delivers each more than once, which
        makes no difference.

        Args:
            event: The key event.

        """
        if event.isAutoRepeat():
            return
        is_press = event.type() == QtCore.QEvent.KeyPress

        if event.key() == QtCore.Qt.Key_Shift:
            if not is_press:
                self.hide()
            elif not self._is_shift_held and self._can_start():
                self._is_shift_held = True
                self._set_shows_details(bool(event.modifiers() & QtCore.Qt.ControlModifier))
                self.update()

        elif event.key() == QtCore.Qt.Key_Control:
            if self._is_shift_held and self._shows_details != is_press:
                self._set_shows_details(is_press)
                self.update()

        # -- Shift was for a shortcut, and not for help
        elif is_press and self._is_shift_held:
            self.hide()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _can_start() -> bool:
        """
        Says whether shift is for help, rather than for typing or for a drag.

        Returns:
            True if it is.

        """
        return (
            QtWidgets.QApplication.mouseButtons() == QtCore.Qt.NoButton
            and QtWidgets.QApplication.activePopupWidget() is None
            and not takes_text(widget=QtWidgets.QApplication.focusWidget())
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _set_shows_details(self, shows_details: bool) -> None:
        """
        Chooses whether to say which page it is. The folders are looked through again
        for that, so that a page which was just added is found.

        Args:
            shows_details: Whether to.

        """
        self._shows_details = shows_details
        if shows_details:
            help_pages().reload()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_tool_tip(self, widget: QtCore.QObject, event: QtGui.QHelpEvent) -> bool:
        """
        Adds to a plain tool tip that there is more, when there is.

        Args:
            widget: What the tool tip is for.
            event: The event which asks for it.

        Returns:
            True if it has been shown, or should not be.

        """
        if not isinstance(widget, QtWidgets.QWidget):
            return False
        if self._panel is not None and self._panel.isVisible():
            return is_in_scope(widget=widget, scope=self._scope)

        text = widget.toolTip()
        if not text or self._find_page(parents=self._parents(widget=widget))[1] is None:
            return False

        # -- Qt takes a text which starts with a tag as html
        if not text.lstrip().startswith("<"):
            text = f"<p style='white-space: pre; margin: 0'>{html.escape(text)}</p>"
        QtWidgets.QToolTip.showText(
            event.globalPos(),
            f"{text}<p style='white-space: pre; margin: 0; color: {theme.TEXT_DIM.name()}'>{MORE}</p>",
            widget,
        )
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _parents(self, widget: QtWidgets.QWidget) -> list[QtWidgets.QWidget]:
        """
        Gives a widget and everything it is in, up to the scope.

        Args:
            widget: The widget.

        Returns:
            The widget, then its parents, or nothing when it is not inside the scope.

        """
        if not is_in_scope(widget=widget, scope=self._scope):
            return []

        parents = []
        while widget is not None:
            parents.append(widget)
            if widget is self._scope:
                break
            widget = widget.parentWidget()
        return parents

    # ------------------------------------------------------------------------------------------------------------------
    def _find_page(self, parents: list[QtWidgets.QWidget]) -> tuple[QtWidgets.QWidget | None, HelpPage | None]:
        """
        Finds the page to show, and which widget asked for it.

        Args:
            parents: A widget and everything it is in.

        Returns:
            The first widget whose page can be read, and its page. Both are None when
            there is none. While the details are shown the page can be None by itself,
            for the first widget which asks for one, so that it says what to call it.

        """
        named = [
            widget
            for widget in parents
            if widget.property(PAGE)
        ]
        if self._shows_details:
            named = named[:1]

        for widget in named:
            page = help_pages().page(name=widget.property(PAGE))
            if page is not None or self._shows_details:
                return widget, page
        return None, None

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _title(owner: QtWidgets.QWidget, page: HelpPage | None) -> str:
        """
        Gives the title: the heading of the page, or else the name of the widget.

        Args:
            owner: The widget which asked for the page.
            page: The page, or None when it has not been written.

        Returns:
            The title. A widget with no name gives that of the page.

        """
        if page is not None and page.heading:
            return page.heading
        return owner.accessibleName() or owner.property(PAGE).replace("_", " ").title()

    # ------------------------------------------------------------------------------------------------------------------
    def _key_rows(self, identifiers: list[str]) -> tuple[KeyRow, ...]:
        """
        Gives the keys of some shortcuts, as they are now.

        Args:
            identifiers: The identifiers of the shortcuts.

        Returns:
            A row for each key, of which only the first of a shortcut says what it does.
            Those which do not exist or have no key are left out.

        """
        app = self._app_reference()
        if app is None:
            return ()

        rows = []
        for identifier in identifiers:
            shortcut = app.shortcuts.shortcut(identifier=identifier)
            if shortcut is None:
                log.warning("A widget shows the key of '%s', which is not a shortcut", identifier)
                continue
            rows.extend(
                KeyRow(
                    keys=key_names(key=key),
                    label="" if place else shortcut.label or identifier,
                    action=shortcut.action,
                )
                for place, key in enumerate(app.shortcuts.keys(identifier=identifier))
            )
        return tuple(rows)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _details(name: str, page: HelpPage | None) -> tuple[str, ...]:
        """
        Says which page it is, for whoever is writing it.

        Args:
            name: The name of the page.
            page: The page, or None when it has not been written.

        Returns:
            The lines.

        """
        if page is None:
            return f"Page: {name}", f"There is no folder with that name which has a {TEXT_FILE}"

        clips = ", ".join(
            os.path.basename(clip)
            for clip in page.clips
        )
        lines = [
            f"Page: {name}",
            f"Folder: {page.folder}",
            f"Clip: {clips}" if clips else f"Clip: none, which could be {' or '.join(CLIP_FILES)}",
        ]
        if page.is_replacement:
            lines.append("It replaces the built in page")
        return tuple(lines)


# ----------------------------------------------------------------------------------------------------------------------
def install_rich_tool_tips(app: Any, scope: QtWidgets.QWidget) -> RichToolTips:
    """
    Starts showing help for the widgets inside another. It goes when that does.

    Args:
        app: The App whose shortcuts to show the keys of.
        scope: The widget which holds the interface.

    Returns:
        The RichToolTips.

    """
    tool_tips = RichToolTips(
        app=app,
        scope=scope,
    )
    QtWidgets.QApplication.instance().installEventFilter(tool_tips)
    return tool_tips


# ----------------------------------------------------------------------------------------------------------------------
def key_names(key: str) -> tuple[str, ...]:
    """
    Gives a key as it is written for the user.

    Args:
        key: The key in its canonical form, such as "ctrl+shift+z".

    Returns:
        The names of the keys to hold together, such as ("Ctrl", "Shift", "Z").

    """
    # -- The plus key is a plus itself
    parts = [
        part or "+"
        for part in (key[:-1] if key.endswith("+") else key).split("+")
    ]
    return tuple(
        part.capitalize()
        for part in parts
    )


# ----------------------------------------------------------------------------------------------------------------------
def _nearest(widgets: list[QtWidgets.QWidget], name: str) -> Any:
    """
    Finds the first widget with a property.

    Args:
        widgets: The widgets, in the order to look.
        name: The name of the property.

    Returns:
        Its value, or None when none of them have it.

    """
    return next(
        (
            widget.property(name)
            for widget in widgets
            if widget.property(name)
        ),
        None,
    )
