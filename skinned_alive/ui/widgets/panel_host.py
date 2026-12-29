"""
Opens, docks and closes panels, lists them in a menu, and remembers where they
were. This is the one place which knows about docks. The panels themselves are
plugins, see skinned_alive/extensions/panels/base.py.
"""
import functools
import logging
from collections.abc import Iterable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from . import library
from .library import colour_frame
from .supporting import pixmaps, qt_state, theme
from ... import preferences
from ...extensions.panels.base import Panel, Placement, panel_factory

log = logging.getLogger(__name__)

# -- The preference which holds the layout
LAYOUT_PREFERENCE = "ui.layout"

# -- The submenus which panels are in unless they say otherwise
PANELS_MENU = ("Window", "Panels")

# -- Set on the entries of the panels, to tell them from the others in a menu
ENTRY_PROPERTY = "is_panel_entry"

# -- Raise this when a layout from before can no longer be used
LAYOUT_VERSION = 1

# -- What Qt takes as no maximum size, QWIDGETSIZE_MAX, which Qt.py leaves out
NO_MAXIMUM = 16777215

# -- The panels which are open the first time, down the left. It is what save_layout
# -- stored for them, so to change it arrange the panels, close the window, and copy
# -- ui.layout from the preferences file.
DEFAULT_LAYOUT = {
    "version": LAYOUT_VERSION,
    "docks": (
        "AAAA/wAAAAH9AAAAAgAAAAAAAAE2AAAFM/wCAAAAB/sAAAAaAHAAcgBlAGYAZQByAGUAbgBjAGUAcwA6ADEBAAAEIgAAAREA"
        "AAAAAAAAAPsAAAAaAHMAawBpAG4AXwBsAGEAeQBlAHIAcwA6ADEBAAAAAAAAAB4AAAAAAAAAAPsAAAAUAGUAeABwAGwAbwBy"
        "AGUAcgA6ADEBAAAAAAAAAR4AAAB4AP////sAAAAWAGIAbwBuAGUAXwBsAGkAcwB0ADoAMQEAAAEiAAADzQAAAHgA////+wAA"
        "ACQAdAByAGEAbgBzAGYAbwByAG0AXwBsAGEAeQBlAHIAcwA6ADEBAAAE8wAAAB4AAAAeAAAAHvsAAAAQAHQAcgBhAGkAdABz"
        "ADoAMQEAAAUVAAAAHgAAAB4AAAAe+wAAABYAcwBoAG8AcgB0AGMAdQB0AHMAOgAxAwAABBAAAAGrAAAB4AAAAlgAAAADAAAA"
        "AAAAAAD8AQAAAAH7AAAAHgB3AGUAaQBnAGgAdABfAGUAZABpAHQAbwByADoAMQMAAADGAAACswAAA4QAAAJYAAAIxgAABTMA"
        "AAAEAAAABAAAAAEAAAAI/AAAAAA="
    ),
    "panels": [
        {
            "identifier": "transform_layers",
            "name": "transform_layers:1",
            "collapsed": True,
            "state": {},
        },
        {
            "identifier": "explorer",
            "name": "explorer:1",
            "collapsed": False,
            "state": {
                "filters": [
                    "mesh",
                    "bone",
                    "skin",
                ],
            },
        },
        {
            "identifier": "bone_list",
            "name": "bone_list:1",
            "collapsed": False,
            "state": {
                "case_sensitive": True,
                "heat": True,
                "heat_opacity": 1.0,
                "hide_zero_influence": False,
                "sort": "hierarchy",
            },
        },
        {
            "identifier": "traits",
            "name": "traits:1",
            "collapsed": True,
            "state": {
                "trait": None,
            },
        },
    ],
}

preferences.declare_preference(
    preference_id=LAYOUT_PREFERENCE,
    label="Panel Layout",
    default_value=DEFAULT_LAYOUT,
    ui_type=None,
    owner=__name__,
)


# ----------------------------------------------------------------------------------------------------------------------
class PanelDock(QtWidgets.QDockWidget):
    """
    The dock round one panel, with a PanelHeader as its title bar. It has a border
    in the colour of the main domain of the panel, to tell it from those beside it.
    """

    # -- The room for the border on every side of the header and panel
    BORDER_MARGIN = colour_frame.MARGIN

    # -- Emitted with the panel when the user closes it, by its header or, when
    # -- it is floating, in any other way a window can be closed
    close_requested = QtCore.Signal(object)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        panel: Panel,
        name: str,
        title: str,
        parent: QtWidgets.QWidget,
    ):
        """
        Puts the panel in a dock.

        Args:
            panel: The panel, which the dock takes ownership of.
            name: What Qt knows the dock by in a saved layout.
            title: The text for the title bar.
            parent: The main window.

        """
        super().__init__(title, parent)
        self.setObjectName(name)
        self.panel = panel
        self._title = title

        # -- The height to go back to when a floating panel is expanded
        self._expanded_height = panel.floating_size.height()

        colour = theme.domain_colour(panel.expose_to_domains)
        self._colour = colour

        self.header = library.PanelHeader(
            title=title,
            icon_path=panel.icon,
            colour=colour,
            parent=self,
        )
        self.header.close_requested.connect(self._emit_close_requested)
        panel.close_requested.connect(self._emit_close_requested)
        self.header.float_requested.connect(self._toggle_floating)
        self.header.collapse_toggled.connect(self.set_collapsed)

        # -- Qt puts the title bar and the panel right up to the edges of a dock,
        # -- so each leaves room for the border itself
        margin = self.BORDER_MARGIN
        title_bar = QtWidgets.QWidget(self)
        title_bar_layout = QtWidgets.QVBoxLayout(title_bar)
        title_bar_layout.setContentsMargins(margin, margin, margin, 0)
        title_bar_layout.addWidget(self.header)
        self.setTitleBarWidget(title_bar)
        panel.subtitle_changed.connect(self._show_title)
        self._show_title(subtitle=panel.subtitle())

        # -- The panel is inside a widget which is always shown. With the panel
        # -- itself in the dock, Qt would take the dock for empty when it is
        # -- collapsed, and forget how wide it was.
        body = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(margin, 0, margin, margin)
        layout.addWidget(panel)
        self.setWidget(body)

        # -- A floating dock is a window, which does not take the palette of the
        # -- main window by itself
        self.setPalette(theme.dark_palette())
        self.setAutoFillBackground(True)

        # -- Every dock must be floatable, as Qt docks one which is not as soon
        # -- as it is dragged. A panel which only floats has no dock areas to
        # -- go to instead, and no button to dock it.
        can_dock = panel.placement is Placement.DOCKABLE
        self.header.set_can_float(can_float=can_dock)
        self.setFeatures(
            QtWidgets.QDockWidget.DockWidgetClosable
            | QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFloatable,
        )
        if not can_dock:
            self.setAllowedAreas(QtCore.Qt.NoDockWidgetArea)

    # ------------------------------------------------------------------------------------------------------------------
    def is_collapsed(self) -> bool:
        """
        Says whether only the header is shown.

        Returns:
            True if the panel is collapsed.

        """
        return self.header.is_collapsed()

    # ------------------------------------------------------------------------------------------------------------------
    def collapsed_height(self) -> int:
        """
        Gives how tall the dock is when only the header is shown.

        Returns:
            The height of the header with the border round it.

        """
        return self.header.HEIGHT + self.BORDER_MARGIN * 2

    # ------------------------------------------------------------------------------------------------------------------
    def set_collapsed(self, collapsed: bool) -> None:
        """
        Shows only the header, or the whole panel again.

        Args:
            collapsed: True to show only the header.

        """
        self.header.set_collapsed(collapsed=collapsed)
        if collapsed == self.panel.isHidden():
            return

        width = self.width()
        if collapsed:
            self._expanded_height = self.height()

        self.panel.setVisible(not collapsed)

        # -- Once expanding has set a smallest height, Qt takes the one its own layout
        # -- sets later for ours too, and would keep the dock that tall
        self.setMinimumHeight(0)
        self.setMaximumHeight(self.collapsed_height() if collapsed else NO_MAXIMUM)

        # -- The height it had has gone to other docks, or to nothing when it is
        # -- floating, so ask for it back
        if self.isFloating():
            # -- Or it can be no smaller than what it showed before
            self.widget().layout().activate()
            self.layout().activate()
            self.setMinimumHeight(0)
            self.resize(width, self.collapsed_height() if collapsed else self._expanded_height)
        elif not collapsed:
            # -- resizeDocks does not do it, as Qt still has the dock down as a
            # -- short one. A smallest height does, for as long as it takes to
            # -- lay the window out.
            self.setMinimumHeight(self._expanded_height)
            self.parentWidget().layout().activate()
            self.setMinimumHeight(0)

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Draws the border, in place of the frame Qt gives a floating dock.

        Args:
            event: The paint event.

        """
        colour_frame.paint_colour_frame(widget=self, colour=self._colour)

    # ------------------------------------------------------------------------------------------------------------------
    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        """
        Asks for the panel to be closed when its window is.

        Args:
            event: The close event.

        """
        super().closeEvent(event)
        self._emit_close_requested()

    # ------------------------------------------------------------------------------------------------------------------
    def _show_title(self, subtitle: str) -> None:
        """
        Shows the title, with what the panel has to add to it.

        Args:
            subtitle: What to show after the title, or an empty string.

        """
        title = f"{self._title} \u00b7 {subtitle}" if subtitle else self._title
        self.header.set_title(title=title)
        self.setWindowTitle(title)

    # ------------------------------------------------------------------------------------------------------------------
    def _emit_close_requested(self) -> None:
        """
        Emits close_requested with the panel.

        """
        self.close_requested.emit(self.panel)

    # ------------------------------------------------------------------------------------------------------------------
    def _toggle_floating(self) -> None:
        """
        Floats the panel if it is docked, and docks it if it is floating.

        """
        self.setFloating(not self.isFloating())


# ----------------------------------------------------------------------------------------------------------------------
class PanelDialog(QtWidgets.QDialog):
    """
    The modal dialog round one panel whose placement is MODAL. It blocks the
    rest of the application while it is open, and is destroyed, with its
    panel, when it closes.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, panel: Panel, title: str, parent: QtWidgets.QWidget):
        """
        Puts the panel in the dialog.

        Args:
            panel: The panel, which the dialog takes ownership of.
            title: The text for the title bar.
            parent: The main window, which the dialog is centred on.

        """
        super().__init__(parent)
        self.panel = panel

        self.setWindowTitle(title)
        self.setWindowModality(QtCore.Qt.ApplicationModal)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.resize(panel.floating_size)
        if panel.icon:
            self.setWindowIcon(QtGui.QIcon(panel.icon))

        # -- A dialog is a window, which does not take the palette of the main
        # -- window by itself
        self.setPalette(theme.dark_palette())
        self.setAutoFillBackground(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)

        # -- reject closes the dialog, and so destroys it
        panel.close_requested.connect(self.reject)


# ----------------------------------------------------------------------------------------------------------------------
class PanelHost(QtCore.QObject):
    """
    Owns the panels of one main window.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, window: QtWidgets.QMainWindow, application: Any):
        """
        Sets up the docks of the window, with no panels open.

        Args:
            window: The main window, which owns this.
            application: The App the panels show.

        """
        super().__init__(window)
        self._window = window
        self._application = application

        # -- In the order they were opened
        self._docks: list[PanelDock] = []

        # -- The dialogs of the modal panels which are open. They are not part
        # -- of the layout.
        self._dialogs: list[PanelDialog] = []

        # -- {dock name: where it was}, for opening a panel where it was closed
        self._closed: dict[str, dict] = {}

        # -- Panels in one area are stacked, and never put side by side in it
        window.setDockNestingEnabled(False)

    # -- Panels
    # ------------------------------------------------------------------------------------------------------------------
    def panels(self, identifier: str | None = None) -> list[Panel]:
        """
        Gives the panels which are open, in the order they were opened.

        Args:
            identifier: Only give the panels of this kind.

        Returns:
            The panels.

        """
        return [
            holder.panel
            for holder in [*self._docks, *self._dialogs]
            if identifier is None or holder.panel.identifier == identifier
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def open(self, identifier: str, floating: bool | None = None) -> Panel | None:
        """
        Opens a panel where it was last closed, or else where the panel itself
        says. A panel which is already open, and can only be open once, is
        brought to the front.

        Args:
            identifier: The identifier of the panel.
            floating: True to float it, False to dock it, or None to leave that
                to where it was. A panel which can only float is never docked.

        Returns:
            The panel, or None if there is no such panel or it could not be
            made, which is logged.

        """
        panel_type = self._panel_type(identifier=identifier)
        if panel_type is None:
            log.warning("There is no panel called %r", identifier)
            return None

        # -- A modal panel goes in a dialog rather than a dock
        if panel_type.placement is Placement.MODAL:
            return self._open_dialog(panel_type=panel_type)

        existing = self.panels(identifier=identifier)
        if existing and not panel_type.allow_multiple:
            dock = self._dock(panel=existing[0])
            if floating is not None and panel_type.placement is Placement.DOCKABLE:
                dock.setFloating(floating)
            dock.show()
            dock.raise_()
            return existing[0]

        dock = self._create_dock(
            panel_type=panel_type,
            name=self._free_name(identifier=identifier),
        )
        if dock is None:
            return None

        self._place(
            dock=dock,
            floating=floating,
        )
        dock.show()
        dock.raise_()
        return dock.panel

    # ------------------------------------------------------------------------------------------------------------------
    def close(self, panel: Panel) -> None:
        """
        Closes a panel and destroys it. Does nothing if it is already closed.

        Args:
            panel: The panel to close.

        """
        # -- A modal panel's dialog forgets it once it has closed
        for dialog in self._dialogs:
            if dialog.panel is panel:
                dialog.reject()
                return

        dock = self._dock(panel=panel)
        if dock is None:
            return

        # -- Note where it was first, as this is lost once it leaves the window
        self._closed[dock.objectName()] = {
            "area": self._window.dockWidgetArea(dock),
            "floating": dock.isFloating(),
            "geometry": dock.geometry(),
            "collapsed": dock.is_collapsed(),
            "state": self._panel_state(panel=panel),
        }

        self._docks.remove(dock)
        self._window.removeDockWidget(dock)
        dock.deleteLater()

    # ------------------------------------------------------------------------------------------------------------------
    def toggle(self, identifier: str) -> None:
        """
        Does what the menu entry of a panel does: opens it, or closes it when it
        is open and can only be open once.

        Args:
            identifier: The identifier of the panel.

        """
        panel_type = self._panel_type(identifier=identifier)
        existing = self.panels(identifier=identifier)

        if existing and not panel_type.allow_multiple:
            self.close(panel=existing[0])
        else:
            self.open(identifier=identifier)

    # -- Menu
    # ------------------------------------------------------------------------------------------------------------------
    def populate_menu(self, menu: QtWidgets.QMenu, before: QtGui.QAction | None = None) -> None:
        """
        Puts an entry in the menus for every panel there is, where its menu_path says,
        or otherwise in Window > Panels in a submenu for its menu_group. Submenus which
        are there already are used, and what else is in them is left alone.

        Those which are open are ticked, so call this each time the menu is about to
        show. The entries from the time before are replaced.

        Args:
            menu: The menu which holds File, Window and the others.
            before: What to put anything new in that menu in front of, or None to put
                it at the end.

        """
        _remove_entries(menu=menu)
        panel_types = sorted(
            panel_factory().plugins(),
            key=lambda panel_type: list(map(str.casefold, _menu_parts(panel_type=panel_type))),
        )
        for panel_type in panel_types:
            *submenus, label = _menu_parts(panel_type=panel_type)
            owner = _submenu(menu=menu, names=submenus, before=before)
            action = QtGui.QAction(label, owner)
            action.setProperty(ENTRY_PROPERTY, True)
            owner.insertAction(before if owner is menu else None, action)
            if panel_type.icon:
                action.setIcon(_menu_icon(path=panel_type.icon, menu=owner))

            if not panel_type.allow_multiple:
                action.setCheckable(True)
                action.setChecked(bool(self.panels(identifier=panel_type.identifier)))

            # -- triggered gives whether it is ticked, which is not wanted
            toggle = functools.partial(self.toggle, panel_type.identifier)
            action.triggered.connect(lambda checked=False, toggle=toggle: toggle())

        if not panel_types:
            owner = _submenu(menu=menu, names=PANELS_MENU, before=before)
            action = owner.addAction("No panels found")
            action.setProperty(ENTRY_PROPERTY, True)
            action.setEnabled(False)

    # -- Layout
    # ------------------------------------------------------------------------------------------------------------------
    def save_layout(self) -> None:
        """
        Stores which panels are open, where they are and what each one wants to
        remember. The window is left to whoever made it.

        """
        preferences.set_preference(
            preference_id=LAYOUT_PREFERENCE,
            value={
                "version": LAYOUT_VERSION,
                "docks": qt_state.to_text(data=self._window.saveState(LAYOUT_VERSION)),
                "panels": [
                    {
                        "identifier": dock.panel.identifier,
                        "name": dock.objectName(),
                        "collapsed": dock.is_collapsed(),
                        "state": self._panel_state(panel=dock.panel),
                    }
                    for dock in self._docks
                ],
            },
        )

    # ------------------------------------------------------------------------------------------------------------------
    def restore_layout(self) -> bool:
        """
        Opens the panels which were open when the layout was saved, where they
        were. A panel which is no longer there is left out.

        Returns:
            True if there was a layout to restore.

        """
        layout = preferences.get_preference(preference_id=LAYOUT_PREFERENCE)
        if not layout or layout.get("version") != LAYOUT_VERSION:
            return False

        for entry in layout["panels"]:
            panel_type = self._panel_type(identifier=entry["identifier"])
            if panel_type is None:
                log.warning("The panel %r is no longer there, so it was not opened", entry["identifier"])
                continue

            # -- It may have been opened already
            open_names = [
                dock.objectName()
                for dock in self._docks
            ]
            if entry["name"] in open_names:
                continue

            dock = self._create_dock(
                panel_type=panel_type,
                name=entry["name"],
            )
            if dock is None:
                continue

            self._place(dock=dock)
            self._restore_panel_state(
                panel=dock.panel,
                state=entry["state"],
            )
            dock.set_collapsed(collapsed=entry["collapsed"])

        # -- Qt finds the docks by name, so they all have to be there by now
        self._window.restoreState(
            qt_state.from_text(text=layout["docks"]),
            LAYOUT_VERSION,
        )

        # -- Qt also puts back whether each was shown, and a floating panel is
        # -- hidden first when the whole application quits
        for dock in self._docks:
            if dock.panel.placement is Placement.FLOATING_ONLY and not dock.isFloating():
                dock.setFloating(True)
            dock.show()
        return True

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _panel_type(identifier: str) -> type[Panel] | None:
        """
        Finds a kind of panel.

        Args:
            identifier: The identifier of the panel.

        Returns:
            The Panel class, or None if there is none or it is disabled.

        """
        if identifier not in panel_factory().identifiers():
            return None
        return panel_factory().request(identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def _dock(self, panel: Panel) -> PanelDock | None:
        """
        Finds the dock a panel is in.

        Args:
            panel: The panel.

        Returns:
            The dock, or None if the panel is not open.

        """
        for dock in self._docks:
            if dock.panel is panel:
                return dock
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def _free_name(self, identifier: str) -> str:
        """
        Gives the first dock name which is not in use, such as "traits:2".

        Args:
            identifier: The identifier of the panel.

        Returns:
            The name.

        """
        used = {
            dock.objectName()
            for dock in self._docks
        }
        number = 1
        while f"{identifier}:{number}" in used:
            number += 1
        return f"{identifier}:{number}"

    # ------------------------------------------------------------------------------------------------------------------
    def _create_dock(self, panel_type: type[Panel], name: str) -> PanelDock | None:
        """
        Makes a panel and puts it in a dock, which is not in the window yet. A
        panel which raises is logged, so that it does not stop the others.

        Args:
            panel_type: The kind of panel.
            name: The name for the dock.

        Returns:
            The dock, or None if the panel could not be made.

        """
        try:
            panel = panel_type(application=self._application)
            header_widgets = panel.header_widgets()
        except Exception:
            log.exception("The panel %r could not be opened", panel_type.identifier)
            return None

        # -- The second copy and on are numbered, so they can be told apart
        label = panel_type.label or panel_type.identifier
        number = name.rpartition(":")[2]
        dock = PanelDock(
            panel=panel,
            name=name,
            title=label if number == "1" else f"{label} {number}",
            parent=self._window,
        )
        for widget in header_widgets:
            dock.header.add_widget(widget=widget)

        # -- Queued, so that a dock is never destroyed inside its own event, and
        # -- so that quitting saves the layout before floating panels are closed
        dock.close_requested.connect(
            self.close,
            QtCore.Qt.QueuedConnection,
        )
        self._docks.append(dock)
        return dock

    # ------------------------------------------------------------------------------------------------------------------
    def _open_dialog(self, panel_type: type[Panel]) -> Panel | None:
        """
        Makes a modal panel and shows it in a dialog, or brings the one which
        is open to the front. A panel which raises is logged, so that it does
        not stop the application.

        Args:
            panel_type: The kind of panel, whose placement is MODAL.

        Returns:
            The panel, or None if it could not be made.

        """
        for dialog in self._dialogs:
            if dialog.panel.identifier == panel_type.identifier and not panel_type.allow_multiple:
                dialog.raise_()
                return dialog.panel

        try:
            panel = panel_type(application=self._application)
        except Exception:
            log.exception("The panel %r could not be opened", panel_type.identifier)
            return None

        dialog = PanelDialog(
            panel=panel,
            title=panel_type.label or panel_type.identifier,
            parent=self._window,
        )
        dialog.finished.connect(functools.partial(self._forget_dialog, dialog))
        self._dialogs.append(dialog)

        # -- open rather than exec, so the event loop is not blocked while the
        # -- dialog is modal
        dialog.open()
        return panel

    # ------------------------------------------------------------------------------------------------------------------
    def _forget_dialog(self, dialog: PanelDialog, *args: Any) -> None:
        """
        Stops listing a modal panel once its dialog has closed.

        Args:
            dialog: The dialog which closed.
            *args: What the finished signal passes, which is not used.

        """
        if dialog in self._dialogs:
            self._dialogs.remove(dialog)

    # ------------------------------------------------------------------------------------------------------------------
    def _place(self, dock: PanelDock, floating: bool | None = None) -> None:
        """
        Puts a new dock in the window: where it was when it was last closed, or
        else where its panel says.

        Args:
            dock: The dock.
            floating: True or False to decide whether it floats, or None.

        """
        panel = dock.panel
        closed = self._closed.get(dock.objectName())
        area = panel.default_area
        if closed and closed["area"] != QtCore.Qt.NoDockWidgetArea:
            area = closed["area"]
        self._window.addDockWidget(area, dock)

        if panel.placement is Placement.FLOATING_ONLY:
            floating = True
        elif floating is None:
            floating = closed["floating"] if closed else panel.starts_floating
        dock.setFloating(floating)

        if floating:
            if closed and closed["floating"]:
                dock.setGeometry(closed["geometry"])
            else:
                dock.resize(panel.floating_size)

                # -- The main window may be inside another, and so not know its
                # -- own place on the screen
                centre = self._window.mapToGlobal(self._window.rect().center())
                dock.move(centre - dock.rect().center())

        if closed:
            self._restore_panel_state(
                panel=panel,
                state=closed["state"],
            )
            dock.set_collapsed(collapsed=closed["collapsed"])

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _panel_state(panel: Panel) -> dict:
        """
        Asks a panel what to remember. A panel which raises is logged and
        remembers nothing, so that the rest of the layout is still saved.

        Args:
            panel: The panel.

        Returns:
            Its state.

        """
        try:
            return panel.state()
        except Exception:
            log.exception("The state of the panel %r could not be saved", panel.identifier)
            return {}

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _restore_panel_state(panel: Panel, state: dict) -> None:
        """
        Gives a panel what it remembered. A panel which raises is logged and
        left as it is.

        Args:
            panel: The panel.
            state: What its state method gave.

        """
        try:
            panel.restore_state(state=state)
        except Exception:
            log.exception("The state of the panel %r could not be restored", panel.identifier)


# ----------------------------------------------------------------------------------------------------------------------
def _menu_parts(panel_type: type[Panel]) -> list[str]:
    """
    Works out where the entry of a panel goes.

    Args:
        panel_type: The panel.

    Returns:
        The names of the submenus, and then the text of the entry.

    """
    parts = [
        part.strip()
        for part in panel_type.menu_path.split("/")
        if part.strip()
    ]
    return parts or [*PANELS_MENU, panel_type.menu_group, panel_type.label or panel_type.identifier]


# ----------------------------------------------------------------------------------------------------------------------
def _menu_icon(path: str, menu: QtWidgets.QMenu) -> QtGui.QIcon:
    """
    Gives an icon in the colour of the text of a menu, as the files are black, which
    can hardly be seen on a dark one.

    Args:
        path: The path of the icon.
        menu: The menu it is for.

    Returns:
        The icon.

    """
    size = menu.style().pixelMetric(QtWidgets.QStyle.PM_SmallIconSize)
    return QtGui.QIcon(
        pixmaps.tinted_pixmap(
            path=path,
            size=QtCore.QSize(size, size),
            colour=menu.palette().color(QtGui.QPalette.WindowText),
            device_pixel_ratio=menu.devicePixelRatioF(),
        ),
    )


# ----------------------------------------------------------------------------------------------------------------------
def _submenu(menu: QtWidgets.QMenu, names: Iterable[str], before: QtGui.QAction | None) -> QtWidgets.QMenu:
    """
    Finds a submenu, and makes what is missing on the way to it.

    Args:
        menu: The menu to start from.
        names: The names of the submenus, one inside the other. Upper and lower case
            count as the same.
        before: What to put a new one in that first menu in front of, or None.

    Returns:
        The submenu, or the menu itself without any names.

    """
    owner = menu
    for name in names:
        found = next(
            (
                action.menu()
                for action in owner.actions()
                if action.menu() is not None and action.text().replace("&", "").casefold() == name.casefold()
            ),
            None,
        )
        if found is None:
            found = QtWidgets.QMenu(name, owner)
            owner.insertMenu(before if owner is menu else None, found)
        owner = found
    return owner


# ----------------------------------------------------------------------------------------------------------------------
def _remove_entries(menu: QtWidgets.QMenu) -> None:
    """
    Takes the entries of the panels out of a menu and its submenus. The submenus stay.

    Args:
        menu: The menu.

    """
    for action in menu.actions():
        if action.menu() is not None:
            _remove_entries(menu=action.menu())
        elif action.property(ENTRY_PROPERTY):
            menu.removeAction(action)
            action.deleteLater()
