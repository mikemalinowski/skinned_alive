"""
The interface of the application. All of it is in SkinnedAliveWidget, which can
be put inside another application. SkinnedAliveWindow only gives it a window.

A fixed row runs along the top, the panels dock below it, and the viewport takes
what is left, in a border of the colour of the active domain, with the tools down
its right side:

    app button | viewport settings | domains
    -----------+----------------------------
    panels     | viewport            | tools

The panels can also dock on the right and along the bottom.
"""
import logging

from Qt import QtCore, QtGui, QtWidgets

from . import library
from .domain_bar import DomainBar
from .file_menu import FileMenu
from .panel_host import PanelHost
from .supporting import qt_state, theme
from .tool_bar import ToolBar
from .viewport_bar import ViewportBar
from ..canvas import create_canvas
from ..keys import install_key_filter
from ..rich_tool_tips import install_rich_tool_tips
from ... import application, preferences, resources
from ...extensions.domains.base import domain_factory

log = logging.getLogger(__name__)

# -- The preference which holds the size and place of the window
WINDOW_PREFERENCE = "ui.window"

# -- What the shortcut for full screen is declared under
FULL_SCREEN_SHORTCUT = "window.full_screen"

# -- The size of the window the first time, once it is no longer maximised
WINDOW_SIZE = QtCore.QSize(1280, 800)

# -- How wide the app button is when there are no panels on the left to match
APP_BUTTON_MINIMUM_WIDTH = 200


# ----------------------------------------------------------------------------------------------------------------------
class SkinnedAliveWindow(QtWidgets.QMainWindow):
    """
    A window round a SkinnedAliveWidget, which remembers its size and place. The
    interface itself belongs in the widget.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app=None, parent=None):
        """
        Makes the widget, and puts the window where it was last closed.

        Args:
            app: The App to show. A new one is made when this is None.
            parent: The parent widget.

        """
        super(SkinnedAliveWindow, self).__init__(parent)
        self.setWindowTitle("Skinned Alive")
        self.setWindowIcon(QtGui.QIcon(resources.app_icon()))

        # -- Only here, as another application has its own ideas about errors
        application.log_uncaught_errors()
        self.setCentralWidget(
            SkinnedAliveWidget(
                app=app,
                parent=self,
            ),
        )

        self.resize(WINDOW_SIZE)
        geometry = preferences.get_preference(preference_id=WINDOW_PREFERENCE)
        if geometry:
            self.restoreGeometry(qt_state.from_text(text=geometry))

            # -- Closed in full screen, it still starts as a window with a title bar
            self.setWindowState(self.windowState() & ~QtCore.Qt.WindowFullScreen)
        else:
            self.setWindowState(self.windowState() | QtCore.Qt.WindowMaximized)

        # -- Here and not in the widget, as another application decides for itself
        # -- how its window is shown
        shortcuts = self.app().shortcuts
        shortcut = shortcuts.register_shortcut(
            identifier=FULL_SCREEN_SHORTCUT,
            callable_object=self.toggle_full_screen,
            default_keys=["f11"],
            label="Full screen",
        )
        self.destroyed.connect(lambda *args: shortcuts.unregister_shortcut(shortcut=shortcut))

        window_menu = self.centralWidget().window_menu
        self.full_screen_action = window_menu.addAction(
            "Full Screen",
            self.toggle_full_screen,
        )
        self.full_screen_action.setCheckable(True)
        window_menu.aboutToShow.connect(self._update_full_screen_action)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_full_screen_action(self) -> None:
        """
        Shows in the menu whether the window fills the screen, and the key which does it
        now.

        """
        # -- What follows the tab is only shown, as the App handles the keys
        key = self.app().shortcuts.key(identifier=FULL_SCREEN_SHORTCUT)
        self.full_screen_action.setText(f"Full Screen\t{key.title()}" if key else "Full Screen")
        self.full_screen_action.setChecked(self.isFullScreen())

    # ------------------------------------------------------------------------------------------------------------------
    def toggle_full_screen(self):
        """
        Fills the screen with the window, without its title bar, or goes back to how
        it was before, which can be maximised.

        """
        self.setWindowState(self.windowState() ^ QtCore.Qt.WindowFullScreen)

    # ------------------------------------------------------------------------------------------------------------------
    def app(self) -> application.App:
        """
        Gives the App shown by the window.

        Returns:
            The central widget's App.

        """
        return self.centralWidget().app

    # ------------------------------------------------------------------------------------------------------------------
    def closeEvent(self, event):
        """
        Remembers where the window and its panels are before it closes.

        Args:
            event: The close event.

        """
        self.centralWidget().save_layout()
        preferences.set_preference(
            preference_id=WINDOW_PREFERENCE,
            value=qt_state.to_text(data=self.saveGeometry()),
        )
        super(SkinnedAliveWindow, self).closeEvent(event)


# ----------------------------------------------------------------------------------------------------------------------
class SkinnedAliveWidget(QtWidgets.QWidget):
    """
    The whole interface of the application, as one widget. To use it inside
    another application, add it to a layout, and call save_layout before the
    window it is in closes, as Qt does not tell it about that:

        widget = skinned_alive.SkinnedAliveWidget()
        layout.addWidget(widget)
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app=None, parent=None):
        """
        Lays out the interface, and opens the panels which were open when the
        layout was last saved.

        Args:
            app: The App to show. A new one is made when this is None.
            parent: The parent widget.

        """
        super(SkinnedAliveWidget, self).__init__(parent)
        self.app = app or application.App()

        # -- Filled in, as what this is inside of may have other colours
        self.setPalette(theme.dark_palette())
        self.setAutoFillBackground(True)

        self.app_button = library.AppButton(
            icon=resources.app_icon(),
            root=None,
            title="Skinned Alive",
        )

        # -- Add the 3d viewport
        self.canvas = create_canvas(parent=self)
        self.viewport = self.app.add_viewport(canvas=self.canvas)
        self.canvas.destroyed.connect(lambda: self.app.remove_viewport(self.viewport))

        self.tool_bar = ToolBar(
            app=self.app,
            parent=self,
        )

        self._dock_area = self._create_dock_area()
        self.top_row = self._create_top_row()
        self.domain_bar.activated.connect(self._on_domain_activated)
        self._show_domain(identifier=self.domain_bar.active())

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.top_row)
        layout.addWidget(self._dock_area, 1)

        # -- Where the viewport starts is where the panels on the left end
        self._dock_area.centralWidget().installEventFilter(self)
        self._match_app_button()

        self.file_menu = FileMenu(
            app=self.app,
            parent=self,
        )
        self.app_button.root.addMenu(self.file_menu)

        # -- The host puts the panels in the menus each time they are shown, as it
        # -- ticks those which are open
        self.panel_host = PanelHost(
            window=self._dock_area,
            application=self.app,
        )
        self.window_menu = self.app_button.root.addMenu("Window")
        self.app_button.root.addSeparator()
        self.app_button.root.addAction("Open Log", self.open_log)

        # -- The About panel goes in this menu. Made here it is after Open Log, and not
        # -- before Window with the others.
        self.app_button.root.addMenu("About")
        self.app_button.root.aboutToShow.connect(self._add_panels_to_menus)
        self._add_panels_to_menus()

        self.panel_host.restore_layout()

        # -- Only the keys pressed in here, as this may be inside another
        # -- application which has shortcuts of its own
        install_key_filter(
            app=self.app,
            scope=self,
        )

        # -- After the shortcuts, so that it is told of a key before they take it
        self.rich_tool_tips = install_rich_tool_tips(
            app=self.app,
            scope=self,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def save_layout(self):
        """
        Remembers which panels are open and where they are, and the settings of
        the viewport, for the next time a SkinnedAliveWidget is made.

        """
        self.viewport_bar.save()
        self.panel_host.save_layout()

    # ------------------------------------------------------------------------------------------------------------------
    def open_log(self):
        """
        Opens the log of this session in whatever opens such files.

        """
        path = self.app.log_path()
        if path is None or not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path)):
            self.app.send_message(
                text=f"The log could not be opened: {path}" if path else "There is no log file",
                kind=application.MessageKind.REFUSAL,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched, event):
        """
        Keeps the app button as wide as the panels on the left.

        Args:
            watched: The widget which holds the viewport.
            event: Any event it gets.

        Returns:
            False, as every event goes on to the widget.

        """
        if event.type() in (QtCore.QEvent.Move, QtCore.QEvent.Resize):
            self._match_app_button()
        return super(SkinnedAliveWidget, self).eventFilter(watched, event)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_dock_area(self):
        """
        Makes what the panels dock in, round the viewport and the tools. Only a
        QMainWindow has docks, but it does not have to be a window.

        Returns:
            The QMainWindow.

        """
        dock_area = QtWidgets.QMainWindow(self)
        dock_area.setWindowFlags(QtCore.Qt.Widget)

        # -- The panels on the left reach the bottom, past any docked there
        dock_area.setCorner(
            QtCore.Qt.BottomLeftCorner,
            QtCore.Qt.LeftDockWidgetArea,
        )

        # -- The viewport takes all the space which the tools do not need
        centre = QtWidgets.QWidget(dock_area)
        layout = QtWidgets.QHBoxLayout(centre)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.viewport_frame = library.ColourFrame(
            widget=self.canvas,
            parent=centre,
        )
        layout.addWidget(self.viewport_frame, 1)
        layout.addWidget(self.tool_bar)
        dock_area.setCentralWidget(centre)
        return dock_area

    # ------------------------------------------------------------------------------------------------------------------
    def _create_top_row(self):
        """
        Lays out the app button, the viewport settings and the domains.

        Returns:
            The widget for the row.

        """
        row = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)

        # -- The same gap as between the panels and the viewport
        layout.setSpacing(self._separator_width())

        layout.addWidget(self.app_button)
        self.viewport_bar = ViewportBar(
            viewport=self.viewport,
            parent=row,
        )
        layout.addWidget(self.viewport_bar, 1)
        self.domain_bar = DomainBar(
            app=self.app,
            parent=row,
        )
        layout.addWidget(self.domain_bar)
        return row

    # ------------------------------------------------------------------------------------------------------------------
    def _on_domain_activated(self, identifier):
        """
        Shows the tools of the domain the user switched to, and activates the
        one it asks for, if any. Otherwise whatever is running goes on.

        Args:
            identifier: The identifier of the domain.

        """
        self._show_domain(identifier=identifier)

        tool_identifier = domain_factory().request(identifier).default_tool_activation
        if tool_identifier is None:
            return

        tool = self.app.tool(tool_identifier)
        if tool is None:
            log.warning("The domain '%s' activates the tool '%s', which does not exist", identifier, tool_identifier)
            return
        tool.activate()

    # ------------------------------------------------------------------------------------------------------------------
    def _show_domain(self, identifier):
        """
        Shows the tools of a domain, and its colour round the viewport.

        Args:
            identifier: The identifier of the domain, or None if none is active.

        """
        self.tool_bar.set_domain(identifier=identifier)
        self.viewport_frame.set_colour(
            colour=theme.domain_colour([identifier]) if identifier else None,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _separator_width(self):
        """
        Gives the gap Qt leaves between a dock and what is beside it.

        Returns:
            The width in pixels.

        """
        return self._dock_area.style().pixelMetric(
            QtWidgets.QStyle.PM_DockWidgetSeparatorExtent,
            None,
            self._dock_area,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _match_app_button(self):
        """
        Makes the app button as wide as the panels on the left, or its smallest
        width when there are none.

        """
        width = self._dock_area.centralWidget().x() - self._separator_width()
        self.app_button.setFixedWidth(max(width, APP_BUTTON_MINIMUM_WIDTH))

    # ------------------------------------------------------------------------------------------------------------------
    def _add_panels_to_menus(self):
        """
        Puts the panels in the menus. Any menu which only they need, such as Edit, goes
        between File and Window.

        """
        self.panel_host.populate_menu(
            menu=self.app_button.root,
            before=self.window_menu.menuAction(),
        )
