"""
The panel framework: finding panel plugins, opening, docking and closing them,
the menu, and putting the layout back after a restart. The panels used here
are written to a temporary plugin folder.
"""
import logging
import os

import pytest
import signalling

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import constants, preferences, resources
from skinned_alive.extensions.libraries.base import LibraryFactory
from skinned_alive.extensions.panels.base import PanelFactory, panel_factory
from skinned_alive.ui.widgets import main_window
from skinned_alive.ui.widgets.panel_host import LAYOUT_PREFERENCE, PanelDialog, PanelDock, PanelHost
from skinned_alive.ui.widgets.supporting import theme

PANELS = """
import skinned_alive
from Qt import QtCore, QtWidgets


class NotesPanel(skinned_alive.Panel):
    identifier = "notes"
    label = "Notes"
    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="panels.notes.size",
            label="Size",
            default_value=3,
            ui_type="float",
        ),
    ]

    def __init__(self, application, parent=None):
        super().__init__(application=application, parent=parent)
        self.text = ""
        self.scenes = []
        self.listen(signal=application.scene_changed, slot=self.on_scene_changed)

    def on_scene_changed(self, scene):
        self.scenes.append(scene)

    def header_widgets(self):
        return [QtWidgets.QLabel("extra")]

    def state(self):
        return {"text": self.text}

    def restore_state(self, state):
        self.text = state["text"]


class OldNotesPanel(NotesPanel):
    identifier = "notes"
    label = "Old notes"
    priority = -1


class CopiesPanel(NotesPanel):
    identifier = "copies"
    label = "Copies"
    allow_multiple = True
    default_area = QtCore.Qt.RightDockWidgetArea


class WindowPanel(NotesPanel):
    identifier = "window"
    label = "Window"
    menu_group = "Other"
    placement = skinned_alive.Placement.FLOATING_ONLY


class ModalPanel(NotesPanel):
    identifier = "modal"
    label = "Modal"
    menu_group = "Modal"
    placement = skinned_alive.Placement.MODAL


class StartsFloatingPanel(NotesPanel):
    identifier = "starts_floating"
    label = "Starts floating"
    menu_group = "Other"
    starts_floating = True


class BrokenPanel(skinned_alive.Panel):
    identifier = "broken"
    label = "Broken"
    menu_group = "Other"

    def __init__(self, application, parent=None):
        super().__init__(application=application, parent=parent)
        raise RuntimeError("broken on purpose")


class DeepPanel(NotesPanel):
    identifier = "deep"
    label = "Not shown"
    menu_path = "/Studio/ Review //Deep notes/"


class NeedsLibraryPanel(skinned_alive.Panel):
    identifier = "needs_library"
    required_libraries = ["not_there"]
"""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qt_application():
    """
    Gives the QApplication, creating one if there is none.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def plugins(tmp_path, monkeypatch, qt_application):
    """
    Puts the panels above on the plugin path, with a new factory. The usual one
    is put back afterwards.

    """
    (tmp_path / "studio_panels.py").write_text(PANELS, encoding="utf-8")
    monkeypatch.setenv(constants.PLUGIN_ENVVAR, str(tmp_path))
    monkeypatch.setattr(PanelFactory, "instance", None)
    monkeypatch.setattr(LibraryFactory, "instance", None)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def create_host(plugins, app):
    """
    Gives a function which makes a main window with a PanelHost, as starting the
    application does.

    """
    windows = []

    def create():
        """
        Makes a window of its own for each call, and shows it.

        Returns:
            The PanelHost.

        """
        window = QtWidgets.QMainWindow()
        window.setCentralWidget(QtWidgets.QWidget())
        window.resize(700, 500)
        window.show()
        windows.append(window)
        return PanelHost(
            window=window,
            application=app,
        )

    yield create
    for window in windows:
        window.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def host(create_host):
    """
    Gives a PanelHost in a window.

    """
    return create_host()


# ----------------------------------------------------------------------------------------------------------------------
def process_events():
    """
    Lets Qt do what is waiting, deleting widgets included.

    """
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
def dock_of(panel):
    """
    Gives the dock a panel is in.

    Args:
        panel: The panel.

    Returns:
        The PanelDock.

    """
    return panel.parentWidget().parentWidget()


# ----------------------------------------------------------------------------------------------------------------------
def submenu(menu, *names):
    """
    Finds a submenu.

    Args:
        menu: The menu to start from.
        *names: The names of the submenus, one inside the other.

    Returns:
        The QMenu.

    """
    for name in names:
        menu, = [action.menu() for action in menu.actions() if action.menu() and action.text() == name]
    return menu


# -- The factory
# ----------------------------------------------------------------------------------------------------------------------
def test_panels_are_found(plugins):
    """
    The highest priority wins, preferences are declared, and a panel without
    its library is disabled.

    """
    assert panel_factory().request("notes").label == "Notes"
    assert "needs_library" not in panel_factory().identifiers()
    assert preferences.get_preference("panels.notes.size") == 3


# -- Opening and closing
# ----------------------------------------------------------------------------------------------------------------------
def test_where_panels_open(host):
    """
    A panel says itself where it opens, which the caller can override unless
    the panel can only float.

    """
    window = host.parent()
    assert window.dockWidgetArea(dock_of(host.open("notes"))) == QtCore.Qt.LeftDockWidgetArea
    assert window.dockWidgetArea(dock_of(host.open("copies"))) == QtCore.Qt.RightDockWidgetArea
    assert dock_of(host.open("starts_floating")).isFloating()
    assert dock_of(host.open("copies", floating=True)).isFloating()

    # -- It has to be floatable, as Qt docks a dock which is not as soon as it
    # -- is dragged. Having no areas to go to keeps it floating.
    only_floats = dock_of(host.open("window", floating=False))
    assert only_floats.isFloating()
    assert only_floats.allowedAreas() == QtCore.Qt.NoDockWidgetArea
    assert only_floats.features() & QtWidgets.QDockWidget.DockWidgetFloatable


# ----------------------------------------------------------------------------------------------------------------------
def test_a_modal_panel_opens_in_a_dialog(host):
    """
    A modal panel is in a modal dialog rather than a dock, is listed while it
    is open, and is left out of the layout.

    """
    panel = host.open("modal")
    dialog = panel.parentWidget()
    assert isinstance(dialog, PanelDialog)
    assert dialog.isModal()
    assert host.panels(identifier="modal") == [panel]

    # -- Opening it again brings the same one forward
    assert host.open("modal") is panel

    host.save_layout()
    layout = preferences.get_preference(preference_id=LAYOUT_PREFERENCE)
    assert "modal" not in [entry["identifier"] for entry in layout["panels"]]

    host.close(panel=panel)
    process_events()
    assert host.panels(identifier="modal") == []


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["modal", "window", "notes"])
def test_a_panel_can_ask_to_be_closed(host, identifier):
    """
    request_close closes the panel in a dialog, a floating dock or a docked
    one, and never the main window.

    """
    window = host.parent()
    host.open(identifier).request_close()
    process_events()

    assert host.panels(identifier=identifier) == []
    assert window.isVisible()


# ----------------------------------------------------------------------------------------------------------------------
def test_opening_twice(host):
    """
    Most panels are only open once. One which allows it opens again, with a
    number so that they can be told apart, and a free number is used again.

    """
    notes = host.open("notes")
    assert host.open("notes") is notes
    assert host.open("notes", floating=True) is notes
    assert dock_of(notes).isFloating()

    first, second = host.open("copies"), host.open("copies")
    assert host.panels(identifier="copies") == [first, second]
    assert [dock_of(panel).header.title() for panel in (first, second)] == ["Copies", "Copies 2"]

    host.close(first)
    assert dock_of(host.open("copies")).objectName() == "copies:1"


# ----------------------------------------------------------------------------------------------------------------------
def test_a_closed_panel_stops_listening(host, app):
    """
    Closing destroys the panel and disconnects it, however it is closed.

    """
    count = len(app.scene_changed._callables)

    for close in (
        lambda panel: host.close(panel),
        lambda panel: dock_of(panel).header.close_requested.emit(),
        lambda panel: dock_of(panel).close(),
        lambda panel: host.toggle("notes"),
    ):
        panel = host.open("notes")
        destroyed = []
        panel.destroyed.connect(lambda *args, destroyed=destroyed: destroyed.append(True))
        assert len(app.scene_changed._callables) == count + 1
        app.new()
        assert panel.scenes == [app.scene()]

        close(panel)
        process_events()
        assert host.panels() == []
        assert destroyed == [True]
        assert len(app.scene_changed._callables) == count

    # -- Closing what is closed does nothing
    host.close(panel)


# ----------------------------------------------------------------------------------------------------------------------
def test_stop_listening(host, app):
    """
    A panel can stop listening to one signal and still be closed.

    """
    panel = host.open("notes")
    panel.stop_listening(signal=app.scene_changed, slot=panel.on_scene_changed)
    app.new()
    assert panel.scenes == []
    host.close(panel)
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_following_signals(host):
    """
    A slot which follows some signals leaves those it is not given any more,
    keeps the others as they are, and leaves other slots alone.

    """
    panel = host.open("notes")
    first, second, third = signalling.Signal(), signalling.Signal(), signalling.Signal()
    heard, others = [], []

    def slot(number):
        """
        Notes what was emitted.

        Args:
            number: The number of the signal.

        """
        heard.append(number)

    def other_slot(number):
        """
        Notes what was emitted, separately.

        Args:
            number: The number of the signal.

        """
        others.append(number)

    def emit_all():
        """
        Emits each signal with its number.

        Returns:
            What the following slot heard.

        """
        heard.clear()
        for number, signal in enumerate((first, second, third)):
            signal.emit(number)
        return list(heard)

    panel.listen(signal=first, slot=other_slot)
    panel.follow(signals=[first, second], slot=slot)
    assert emit_all() == [0, 1]
    panel.follow(signals=[second, third, third], slot=slot)
    panel.follow(signals=[second, third], slot=slot)
    assert emit_all() == [1, 2]
    assert others == [0, 0]

    host.close(panel)
    process_events()
    assert emit_all() == []
    assert others == [0, 0]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_subtitle_shows_in_the_title(host):
    """
    What a panel adds to its title is in its header and its window title, along
    with the number of the copy, and goes when it is emptied.

    """
    panels = [host.open("copies"), host.open("copies")]
    panels[1].set_subtitle("3 skins")
    assert dock_of(panels[0]).header.title() == "Copies"
    assert dock_of(panels[1]).header.title() == "Copies 2 \u00b7 3 skins"
    assert dock_of(panels[1]).windowTitle() == "Copies 2 \u00b7 3 skins"

    panels[1].set_subtitle("")
    assert dock_of(panels[1]).header.title() == "Copies 2"


# ----------------------------------------------------------------------------------------------------------------------
def test_opening_where_it_was_closed(host):
    """
    A panel comes back to the same place, with what it remembered.

    """
    panel = host.open("notes", floating=True)
    panel.text = "hello"
    dock_of(panel).setGeometry(60, 70, 230, 210)
    host.close(panel)
    process_events()

    panel = host.open("notes")
    assert panel.text == "hello"
    assert dock_of(panel).isFloating()
    assert dock_of(panel).geometry() == QtCore.QRect(60, 70, 230, 210)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_broken_panel_is_logged(host, caplog):
    """
    A panel which raises, or which does not exist, gives None and leaves the
    others alone.

    """
    host.open("notes")
    with caplog.at_level(logging.WARNING):
        assert host.open("broken") is None
        assert host.open("missing") is None
    assert "'broken' could not be opened" in caplog.text
    assert "no panel called 'missing'" in caplog.text
    assert len(host.panels()) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_collapsing(host):
    """
    Only the header is left, whatever the panel's smallest size, the dock stays
    as wide, and expanding brings the panel back. This is with another panel
    below it, which takes the space.

    """
    panel = host.open("notes")
    panel.setMinimumHeight(100)
    below = dock_of(host.open("copies"))
    host.parent().addDockWidget(QtCore.Qt.LeftDockWidgetArea, below)
    dock = dock_of(panel)
    host.parent().resizeDocks([dock], [260], QtCore.Qt.Horizontal)
    process_events()
    width, height = dock.width(), dock.height()

    dock.header._collapse_button.click()
    process_events()
    assert dock.is_collapsed() and not panel.isVisible()
    assert (dock.width(), dock.height()) == (width, dock.collapsed_height())

    dock.header._collapse_button.click()
    process_events()
    assert panel.isVisible()
    assert (dock.width(), dock.height()) == (width, height)

    # -- The same for a floating panel
    dock.setFloating(True)
    dock.resize(240, 300)
    for collapsed, expected in ((True, dock.collapsed_height()), (False, 300)):
        dock.set_collapsed(collapsed=collapsed)
        process_events()
        assert dock.height() == pytest.approx(expected, abs=2)
        assert dock.width() == 240


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["explorer", "traits", "bone_list"])
def test_collapsing_again_after_expanding(host, identifier):
    """
    A panel shrinks to its header each time. Those written for these
    tests always did, so this opens real ones.

    """
    host.parent().resize(1200, 1000)
    docks = {
        name: dock_of(host.open(name))
        for name in ("explorer", "traits", "bone_list")
    }
    process_events()

    dock = docks[identifier]
    for collapsed in (True, False, True, False, True):
        dock.header._collapse_button.click()
        process_events()
        assert dock.is_collapsed() == collapsed
        assert (dock.height() == dock.collapsed_height()) == collapsed

# -- The menu
# ----------------------------------------------------------------------------------------------------------------------
def test_the_menu(host):
    """
    The built in panels are listed by themselves and any other in its group, ticked
    while it is open. The entry opens and closes it. A panel with copies always opens
    another.

    """
    menu = QtWidgets.QMenu()

    def entries():
        """
        Fills the menu and reads it.

        Returns:
            The groups, as {group: {label: action}}. Those in none are in "".

        """
        host.populate_menu(menu=menu)
        found = {"": {}}
        for action in submenu(menu, "Window", "Panels").actions():
            if action.menu() is None:
                found[""][action.text()] = action
            else:
                found[action.text()] = {
                    entry.text(): entry
                    for entry in action.menu().actions()
                }
        return found

    found = entries()
    assert list(found[""]) == ["Bone List", "Explorer", "Skin Layers", "Traits", "Transform Layers", "Weight Editor"]
    assert list(found["General"]) == ["Copies", "Notes"]
    assert list(found["Other"]) == ["Broken", "Starts floating", "Window"]
    assert not found["Other"]["Window"].isChecked()

    found["Other"]["Window"].trigger()
    assert len(host.panels(identifier="window")) == 1
    found = entries()
    assert found["Other"]["Window"].isChecked()
    found["Other"]["Window"].trigger()
    assert host.panels() == []

    entries()["General"]["Copies"].trigger()
    entries()["General"]["Copies"].trigger()
    assert len(host.panels(identifier="copies")) == 2


# ----------------------------------------------------------------------------------------------------------------------
def test_the_icons_are_the_colour_of_the_menu_text(host, monkeypatch):
    """
    The files are black, which could not be seen on a dark menu.

    """
    monkeypatch.setattr(panel_factory().request("window"), "menu_path", "Notes here")
    monkeypatch.setattr(panel_factory().request("window"), "icon", resources.icon("focus_all"))
    menu = QtWidgets.QMenu()
    menu.setPalette(theme.dark_palette())
    host.populate_menu(menu=menu)

    action, = [action for action in menu.actions() if action.text() == "Notes here"]
    image = action.icon().pixmap(16, 16).toImage()
    solid = [
        image.pixelColor(x, y).lightness()
        for x in range(image.width())
        for y in range(image.height())
        if image.pixelColor(x, y).alpha() > 200
    ]
    assert solid and min(solid) == pytest.approx(theme.TEXT.lightness(), abs=3)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_menu_with_no_panels(host, monkeypatch):
    """
    It says that there are none, rather than showing nothing.

    """
    monkeypatch.setattr(panel_factory(), "plugins", list)
    menu = QtWidgets.QMenu()
    host.populate_menu(menu=menu)
    assert [action.isEnabled() for action in submenu(menu, "Window", "Panels").actions()] == [False]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_panel_says_where_it_is_in_the_menus(host):
    """
    Its submenus are made once, those which are there are used, and nothing else in
    them is touched however often the menu is shown.

    """
    menu = QtWidgets.QMenu()
    menu.addMenu("File")
    edit = menu.addMenu("&edit")
    other = edit.addAction("Something else")
    window_menu = menu.addMenu("Window")
    menu.addAction("Open Log")
    for _ in range(3):
        host.populate_menu(menu=menu, before=window_menu.menuAction())
        process_events()
        assert [action.text() for action in menu.actions()] == ["File", "&edit", "About", "Studio", "Window", "Open Log"]
        assert [action.text() for action in edit.actions()] == ["Something else", "Preferences", "Shortcuts"]
        assert edit.actions()[0] is other
        assert [action.text() for action in submenu(menu, "Studio", "Review").actions()] == ["Deep notes"]

    # -- They are nowhere else, and work as any other
    listed = [
        entry.text()
        for action in submenu(menu, "Window", "Panels").actions()
        for entry in (action.menu().actions() if action.menu() is not None else [action])
    ]
    assert "Explorer" in listed and "Notes" in listed
    assert "Preferences" not in listed and "Not shown" not in listed
    submenu(menu, "Studio", "Review").actions()[0].trigger()
    assert len(host.panels(identifier="deep")) == 1
    host.populate_menu(menu=menu)
    assert submenu(menu, "Studio", "Review").actions()[0].isChecked()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path, expected", [
    ("Notes here", []),
    ("Window/Notes here", ["Window"]),
    ("Window/Panels/General/Notes here", ["Window", "Panels", "General"]),
])
def test_a_path_can_go_anywhere(host, monkeypatch, path, expected):
    """
    An entry can be right in the first menu, or among the other panels.

    """
    monkeypatch.setattr(panel_factory().request("window"), "menu_path", path)
    menu = QtWidgets.QMenu()
    for _ in range(2):
        host.populate_menu(menu=menu)
        found = [action.text() for action in submenu(menu, *expected).actions()]
        assert found.count("Notes here") == 1


# -- The layout
# ----------------------------------------------------------------------------------------------------------------------
def describe(host):
    """
    Gives everything about the open panels which a restart should keep.

    Args:
        host: The PanelHost.

    Returns:
        A dict for each panel, by its dock's name.

    """
    process_events()
    return {
        dock.objectName(): {
            "area": host.parent().dockWidgetArea(dock),
            "floating": dock.isFloating(),
            "geometry": dock.geometry(),
            "collapsed": dock.is_collapsed(),
            "visible": dock.isVisible(),
            "text": dock.panel.text,
        }
        for dock in host._docks
    }


# ----------------------------------------------------------------------------------------------------------------------
def test_the_layout_after_a_restart(create_host):
    """
    Everything is where it was: docked in another area, floating, collapsed, and
    with what each panel remembers.

    """
    # -- With none of the panels a new user starts with
    preferences.set_preference(LAYOUT_PREFERENCE, {})
    host = create_host()
    window = host.parent()
    assert not host.restore_layout()

    notes = host.open("notes")
    notes.text = "hello"
    window.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock_of(notes))
    host.open("copies")
    dock_of(host.open("copies")).set_collapsed(collapsed=True)
    dock_of(host.open("window")).setGeometry(50, 60, 220, 200)
    process_events()
    window.resizeDocks([dock_of(notes)], [250], QtCore.Qt.Horizontal)
    before = describe(host)
    host.save_layout()
    window.close()

    # -- Read from the file, as another process would
    preferences.Preferences.store = None

    host = create_host()
    assert host.restore_layout()
    assert describe(host) == before


# ----------------------------------------------------------------------------------------------------------------------
def test_the_layout_is_kept_when_floating_panels_close_first(create_host):
    """
    Quitting closes every window, and a floating panel can be before the main
    window. It is still open the next time.

    """
    host = create_host()
    dock_of(host.open("window")).close()
    host.save_layout()

    host = create_host()
    host.restore_layout()
    assert [entry["visible"] for entry in describe(host).values()] == [True]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_layout_with_a_panel_which_is_gone(create_host, caplog):
    """
    A panel which was removed is left out, and the rest is still restored. A
    layout of another version is ignored.

    """
    host = create_host()
    host.open("notes")
    host.open("copies")
    host.save_layout()

    layout = preferences.get_preference(LAYOUT_PREFERENCE)
    layout["panels"][0]["identifier"] = "removed"
    preferences.set_preference(LAYOUT_PREFERENCE, layout)

    host = create_host()
    assert host.restore_layout()
    assert list(describe(host)) == ["copies:1"]
    assert "'removed' is no longer there" in caplog.text

    layout["version"] = 0
    preferences.set_preference(LAYOUT_PREFERENCE, layout)
    assert not create_host().restore_layout()


# ----------------------------------------------------------------------------------------------------------------------
def test_what_a_new_user_starts_with():
    """
    With nothing stored the window is maximised, with the default panels open.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert preferences.snapshot() == {}
    window = skinned_alive.SkinnedAliveWindow()
    window.show()
    process_events()
    assert window.isMaximized()

    collapsed = {
        panel.identifier: dock_of(panel).is_collapsed()
        for panel in window.centralWidget().panel_host.panels()
    }
    assert collapsed == {
        "transform_layers": True,
        "explorer": False,
        "bone_list": False,
        "traits": True,
    }
    window.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_main_window(plugins):
    """
    The menu lists the panels, and closing the window saves them along with the
    size of the window.

    """
    # -- With none of the panels a new user starts with
    preferences.set_preference(LAYOUT_PREFERENCE, {})
    window = skinned_alive.SkinnedAliveWindow()
    window.showNormal()
    window.resize(780, 560)
    widget = window.centralWidget()
    assert [menu.title() for menu in widget.app_button.menus()] == ["File", "Edit", "Studio", "Window", "About"]

    notes = widget.panel_host.open("notes")
    process_events()
    widget._dock_area.resizeDocks([dock_of(notes)], [333], QtCore.Qt.Horizontal)
    widget.app_button.root.aboutToShow.emit()
    ticked = [
        entry.text()
        for action in submenu(widget.app_button.root, "Window", "Panels").actions()
        for entry in (action.menu().actions() if action.menu() is not None else [action])
        if entry.isChecked()
    ]
    assert ticked == ["Notes"]
    window.close()
    window.deleteLater()
    process_events()

    window = skinned_alive.SkinnedAliveWindow()
    window.show()
    process_events()
    assert window.size() == QtCore.QSize(780, 560)
    panels = window.centralWidget().panel_host.panels()
    assert [panel.identifier for panel in panels] == ["notes"]
    assert dock_of(panels[0]).width() == 333
    window.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("embedded", [False, True], ids=["window", "embedded"])
def test_the_layout_of_the_interface(plugins, embedded):
    """
    The app button is as wide as the panels on the left and follows them, the
    panels are stacked, and the viewport has all the space with no panels. This
    is the same inside another application.

    """
    # -- With none of the panels a new user starts with
    preferences.set_preference(LAYOUT_PREFERENCE, {})
    if embedded:
        window = QtWidgets.QWidget()
        widget = skinned_alive.SkinnedAliveWidget()
        layout = QtWidgets.QVBoxLayout(window)
        layout.addWidget(QtWidgets.QLabel("Another application"))
        layout.addWidget(widget, 1)
    else:
        window = skinned_alive.SkinnedAliveWindow()
        widget = window.centralWidget()

    window.resize(1000, 640)
    window.showNormal()
    process_events()
    dock_area = widget._dock_area
    centre = dock_area.centralWidget()
    assert not dock_area.isWindow()
    assert centre.x() == 0
    assert widget.app_button.width() == main_window.APP_BUTTON_MINIMUM_WIDTH

    host = widget.panel_host
    docks = [dock_of(host.open(identifier)) for identifier in ("notes", "copies")]
    dock_area.addDockWidget(QtCore.Qt.LeftDockWidgetArea, docks[1])
    for width in (260, 340):
        dock_area.resizeDocks([docks[0]], [width], QtCore.Qt.Horizontal)
        process_events()
        assert docks[0].width() == widget.app_button.width() == width

    # -- One above the other, below the top row, and down to the bottom
    assert docks[0].pos() == QtCore.QPoint(0, 0)
    assert docks[1].x() == 0
    assert dock_area.y() == widget.top_row.height()
    assert docks[0].geometry().bottom() < docks[1].y()
    dock_area.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dock_of(host.open("copies")))
    process_events()
    assert docks[1].geometry().bottom() == dock_area.height() - 1

    # -- The tools are down the right of the viewport, below the row
    assert widget.top_row.width() == widget.width()
    assert widget.tool_bar.geometry().right() == centre.width() - 1
    assert widget.viewport_frame.geometry().right() + 1 == widget.tool_bar.x()

    # -- The viewport fills its border, which has the colour of the active domain
    margin = PanelDock.BORDER_MARGIN
    assert widget.canvas.geometry() == widget.viewport_frame.rect().adjusted(margin, margin, -margin, -margin)
    for identifier in ("skinning", "selection"):
        widget.domain_bar.buttons()[identifier].click()
        assert widget.viewport_frame.colour() == theme.domain_colour([identifier])
    process_events()

    # -- A panel which floats is over the middle of it, wherever that is
    floating = dock_of(host.open("window"))
    middle = dock_area.mapToGlobal(dock_area.rect().center())
    assert (floating.geometry().center() - middle).manhattanLength() <= 4

    for panel in host.panels():
        host.close(panel)
    process_events()
    assert centre.x() == 0
    assert widget.app_button.width() == main_window.APP_BUTTON_MINIMUM_WIDTH
    window.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_an_embedded_widget_restores_its_layout(plugins):
    """
    With save_layout called by what it is inside of, the panels come back where
    they were, docked and floating.

    """
    # -- With none of the panels a new user starts with
    preferences.set_preference(LAYOUT_PREFERENCE, {})
    layouts = []
    for is_restart in (False, True):
        window = QtWidgets.QWidget()
        widget = skinned_alive.SkinnedAliveWidget()
        QtWidgets.QVBoxLayout(window).addWidget(widget)
        window.resize(900, 600)
        window.show()
        process_events()

        host = widget.panel_host
        if not is_restart:
            notes = dock_of(host.open("notes"))
            dock_of(host.open("window")).setGeometry(50, 60, 220, 200)
            process_events()
            widget._dock_area.resizeDocks([notes], [310], QtCore.Qt.Horizontal)

        layouts.append(describe(host))
        widget.save_layout()
        window.deleteLater()
        process_events()

    assert layouts[0]["notes:1"]["geometry"].width() == 310
    assert layouts[1] == layouts[0]
