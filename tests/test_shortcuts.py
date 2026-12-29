"""
Tests that the shortcuts work in the interface: real key presses, given to the
window as the system would, start tools and switch domains.
"""
import functools

import pytest
from Qt import QtCore, QtTest, QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.application._shortcuts import KEYS_PREFERENCE, Shortcuts
from skinned_alive.extensions.domains.base import DomainFactory, domain_factory

DOMAINS = """
import skinned_alive

{classes}
"""

DOMAIN = """
class Domain{index}(skinned_alive.Domain):
    identifier = "extra_{index}"
    label = "Extra {index}"
    colour = "#c9e59a"
    order = {order}
"""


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
def window():
    """
    Gives the main window, shown and active.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = skinned_alive.SkinnedAliveWindow()
    window.show()
    activate(window)
    yield window
    window.close()
    window.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def activate(window):
    """
    Makes a window the one which gets the keys.

    Args:
        window: The window.

    """
    window.activateWindow()
    process_events()
    assert QtWidgets.QApplication.activeWindow() is window


# ----------------------------------------------------------------------------------------------------------------------
def press(window, key, modifiers=QtCore.Qt.NoModifier):
    """
    Presses a key as the system would, so Qt decides which widget gets it.

    Args:
        window: The window which is active.
        key: The character, or the Qt key.
        modifiers: The Qt modifiers held.

    """
    QtTest.QTest.keyClick(window.windowHandle(), key, modifiers)
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_key_starts_and_stops_a_tool(window):
    """
    W moves before anything was clicked, and Q goes back to selecting with the
    viewport focused, however often it is pressed.

    """
    select = window.app().tool("select")
    assert select.is_selecting()
    press(window, "w")
    assert window.app().tool("move").is_running()
    assert not select.is_selecting()

    window.centralWidget().canvas.setFocus()
    for _ in range(2):
        press(window, "q")
        assert select.is_selecting()
        assert not window.app().tool("move").is_running()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("is_maximised", [False, True])
def test_full_screen(window, is_maximised):
    """
    F11 fills the screen and goes back to how the window was. The menu does the same,
    and a window closed in full screen does not start in it.

    """
    if is_maximised:
        window.showMaximized()
    else:
        window.showNormal()
    process_events()
    before = window.geometry()
    press(window, QtCore.Qt.Key_F11)
    assert window.isFullScreen()
    assert window.geometry().contains(window.screen().geometry())
    press(window, QtCore.Qt.Key_F11)
    assert not window.isFullScreen()
    assert window.isMaximized() == is_maximised
    assert window.geometry() == before

    window.full_screen_action.trigger()
    process_events()
    assert window.isFullScreen()
    window.centralWidget().window_menu.aboutToShow.emit()
    assert window.full_screen_action.isChecked()
    assert window.full_screen_action.text().endswith("F11")
    window.app().shortcuts.set_keys("window.full_screen", [])
    window.centralWidget().window_menu.aboutToShow.emit()
    assert window.full_screen_action.text() == "Full Screen"
    window.close()
    other = skinned_alive.SkinnedAliveWindow()
    other.show()
    process_events()
    assert not other.isFullScreen()
    assert other.isMaximized() == is_maximised
    other.close()
    other.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_full_screen_is_only_for_our_own_window(window):
    """
    Inside another application there is no such shortcut.

    """
    assert window.app().shortcuts.key("window.full_screen") == "f11"
    widget = skinned_alive.SkinnedAliveWidget()
    assert widget.app.shortcuts.key("window.full_screen") is None
    widget.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_undo_and_redo(window):
    """
    Undo works in the window, with a panel focused.

    """
    item = window.app().scene().add_item("bone")
    panel = window.centralWidget().panel_host.open(identifier="explorer")
    panel._view.setFocus()
    press(window, "z", QtCore.Qt.ControlModifier)
    assert item not in window.app().scene().all_items()
    press(window, "y", QtCore.Qt.ControlModifier)
    assert item in window.app().scene().all_items()


# ----------------------------------------------------------------------------------------------------------------------
def test_numbers_switch_domain(window):
    """
    Each domain has the number of its place in the bar, says so in its tool tip,
    and is switched to as if it was clicked.

    """
    bar = window.centralWidget().domain_bar
    for number, (identifier, button) in reversed(list(enumerate(bar.buttons().items(), start=1))):
        press(window, str(number))
        assert bar.active() == identifier
        assert button.isChecked()
        assert f"({number})" in button.toolTip()

    # -- The last was the first domain, which goes back to selecting
    assert window.app().tool("select").is_selecting()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_numbers_follow_the_order(tmp_path, monkeypatch):
    """
    Domains which are added move the numbers of those after them. The tenth has 0
    and any more have no key.

    """
    classes = "\n".join(
        DOMAIN.format(index=index, order=index if index == 0 else 100 + index)
        for index in range(6)
    )
    (tmp_path / "studio_domains.py").write_text(DOMAINS.format(classes=classes), encoding="utf-8")
    monkeypatch.setenv(skinned_alive.constants.PLUGIN_ENVVAR, str(tmp_path))
    monkeypatch.setattr(DomainFactory, "instance", None)

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = skinned_alive.SkinnedAliveWidget()
    keys = [
        widget.app.shortcuts.key(f"domain.{domain.identifier}")
        for domain in domain_factory().domains()
    ]
    assert keys == [*"1234567890", None, None]
    assert widget.app.shortcuts.key("domain.extra_0") == "1"
    assert widget.app.shortcuts.key("domain.selection") == "2"
    assert len(widget.domain_bar.buttons()) == 12
    widget.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_text_field_keeps_its_keys(window):
    """
    Typing in a search types, and does not start tools or switch domain.

    """
    panel = window.centralWidget().panel_host.open(identifier="bone_list")
    panel._search_field.setFocus()
    press(window, "w")
    press(window, "3")
    assert panel._search_field.text() == "w3"
    assert not window.app().tool("move").is_running()
    assert window.centralWidget().domain_bar.active() == "selection"


# ----------------------------------------------------------------------------------------------------------------------
def test_a_floating_panel_has_the_shortcuts(window):
    """
    A panel in a window of its own still belongs to the interface.

    """
    panel = window.centralWidget().panel_host.open(identifier="explorer", floating=True)
    process_events()
    activate(panel.window())
    panel._view.setFocus()
    press(panel.window(), "w")
    assert window.app().tool("move").is_running()


# ----------------------------------------------------------------------------------------------------------------------
def test_another_application_keeps_its_keys(window):
    """
    Inside another application, only what is pressed in the interface is used.

    """
    host = QtWidgets.QMainWindow()
    other = QtWidgets.QPushButton("Another part")
    inside = skinned_alive.SkinnedAliveWidget()
    layout = QtWidgets.QHBoxLayout()
    layout.addWidget(other)
    layout.addWidget(inside)
    centre = QtWidgets.QWidget()
    centre.setLayout(layout)
    host.setCentralWidget(centre)
    host.show()
    activate(host)

    other.setFocus()
    press(host, "w")
    assert not inside.app.tool("move").is_running()

    inside.canvas.setFocus()
    press(host, "w")
    assert inside.app.tool("move").is_running()

    # -- Nor did the window of the other interface take it
    assert not window.app().tool("move").is_running()
    host.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_drag_in_a_panel_is_left_alone(window, monkeypatch):
    """
    With a mouse button down outside the viewport no shortcut runs, while a tool
    dragging in the viewport still gets its keys.

    """
    move = window.app().tool("move")
    panel = window.centralWidget().panel_host.open(identifier="explorer")
    monkeypatch.setattr(QtWidgets.QApplication, "mouseButtons", lambda: QtCore.Qt.MiddleButton)

    panel._view.setFocus()
    press(window, "w")
    assert not move.is_running()

    window.centralWidget().canvas.setFocus()
    press(window, "w")
    assert move.is_running()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_closed_interface_lets_go(app):
    """
    The keys of the domains go with the interface, unless a newer one on the same
    App has them.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    old = skinned_alive.SkinnedAliveWidget(app=app)
    new = skinned_alive.SkinnedAliveWidget(app=app)
    old.deleteLater()
    process_events()
    assert app.handle_key("3")
    assert new.domain_bar.active() == "skinning"

    new.deleteLater()
    process_events()
    assert not app.handle_key("3")
    assert app.shortcuts.key("domain.skinning") is None


# -- Choosing the keys
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def shortcuts():
    """
    Gives shortcuts called "one" and "two", which work at any time, and "tool.brush.size"
    and "tool.pen.size", which work while a tool runs. Each calls or does nothing.

    """
    shortcuts = Shortcuts()
    for identifier, keys in (("one", ["a", "Shift+Ctrl+A"]), ("two", ["b"])):
        shortcuts.register_shortcut(
            identifier=identifier,
            callable_object=identifier.upper,
            default_keys=keys,
            label=identifier.title(),
        )
    for tool in ("brush", "pen"):
        shortcuts.register_running_key(
            identifier=f"tool.{tool}.size",
            tool=tool,
            default_keys=["s"],
            label="Size",
        )
    return shortcuts


# ----------------------------------------------------------------------------------------------------------------------
def identifiers(shortcuts):
    """
    Gives the identifiers of some shortcuts.

    Args:
        shortcuts: The shortcuts.

    Returns:
        The identifiers.

    """
    return [
        shortcut.identifier
        for shortcut in shortcuts
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_keys_are_chosen_and_remembered(shortcuts):
    """
    What the user chooses goes in place of the defaults, and is stored on its own. No
    key is a choice too.

    """
    changes = []
    on_changed = functools.partial(changes.append, True)
    shortcuts.changed.connect(on_changed)
    try:
        assert shortcuts.keys("one") == ["a", "ctrl+shift+a"]
        assert (shortcuts.key("one"), shortcuts.key("gone")) == ("a", None)
        assert not shortcuts.is_customised("one")
        shortcuts.set_keys("one", ["Ctrl+K", "ctrl+k", "+"])
    finally:
        shortcuts.changed.disconnect(on_changed)
    assert changes == [True]
    assert preferences.get_preference(KEYS_PREFERENCE) == {"one": ["ctrl+k", "+"]}
    assert shortcuts.get_registered_callable("a") is None
    assert shortcuts.get_registered_callable("+")() == "ONE"

    shortcuts.set_keys("one", [])
    assert shortcuts.key("one") is None and shortcuts.is_customised("one")
    shortcuts.reset_keys("one")
    assert shortcuts.keys("one") == ["a", "ctrl+shift+a"]
    assert preferences.get_preference(KEYS_PREFERENCE) == {}


# ----------------------------------------------------------------------------------------------------------------------
def test_a_key_moves_to_what_it_is_given_to(shortcuts):
    """
    The choice of the user goes before a default, which comes back once they undo it. A
    key which was chosen for something else is taken from that.

    """
    assert identifiers(shortcuts.clashing("two", "a")) == ["one"]
    shortcuts.give_key("two", "a")
    assert shortcuts.keys("two") == ["b", "a"]
    assert shortcuts.keys("one") == ["ctrl+shift+a"]
    assert shortcuts.get_registered_callable("a")() == "TWO"
    shortcuts.give_key("one", "a", replaces="ctrl+shift+a")
    assert (shortcuts.keys("one"), shortcuts.keys("two")) == (["a"], ["b"])
    shortcuts.give_key("two", "a", replaces="b")
    assert (shortcuts.keys("one"), shortcuts.keys("two")) == ([], ["a"])
    shortcuts.reset_all_keys()
    assert shortcuts.keys("one") == ["a", "ctrl+shift+a"]

    # -- A plugin which comes later does not take what the user chose
    shortcuts.set_keys("two", ["x"])
    shortcuts.register_shortcut(identifier="late", callable_object=print, default_keys=["x", "y"])
    assert shortcuts.keys("late") == ["y"]


# ----------------------------------------------------------------------------------------------------------------------
def test_tools_which_run_have_keys_of_their_own(shortcuts):
    """
    Two tools can have the same key, and one of theirs can be used at other times for
    something else. Nothing here is called for them.

    """
    assert shortcuts.matches("tool.brush.size", "s") and shortcuts.matches("tool.pen.size", "s")
    assert shortcuts.clashing("tool.brush.size", "s") == []
    assert shortcuts.overlapping("tool.brush.size", "s") == []
    shortcuts.give_key("two", "s")
    assert shortcuts.keys("tool.brush.size") == ["s"]
    assert identifiers(shortcuts.overlapping("two", "s")) == ["tool.brush.size", "tool.pen.size"]
    assert identifiers(shortcuts.overlapping("tool.pen.size", "s")) == ["two"]
    shortcuts.reset_all_keys()
    assert shortcuts.get_registered_callable("s") is None


# ----------------------------------------------------------------------------------------------------------------------
def test_keys_which_can_not_be_used(shortcuts):
    """
    Escape always stops what is running, a fixed key stays, and what is not a key is
    refused. A file which was edited by hand does no harm, and the keys of a plugin
    which is gone are kept.

    """
    shortcuts.declare_key(identifier="held", key="shift", label="Held")
    for identifier, keys in (("one", ["escape"]), ("one", ["crtl+a"]), ("one", ["shift"]), ("held", ["a"]), ("no", [])):
        with pytest.raises(ValueError):
            shortcuts.set_keys(identifier, keys)
    with pytest.raises(TypeError):
        shortcuts.set_keys("one", "ab")

    preferences.set_preference(KEYS_PREFERENCE, {"one": "a", "two": ["x", 3], "gone": ["g"]})
    assert (shortcuts.keys("one"), shortcuts.keys("two")) == (["a", "ctrl+shift+a"], ["x"])
    shortcuts.set_keys("one", ["z"])
    assert preferences.get_preference(KEYS_PREFERENCE)["gone"] == ["g"]
    preferences.set_preference(KEYS_PREFERENCE, "broken")
    assert shortcuts.keys("two") == ["b"]


# ----------------------------------------------------------------------------------------------------------------------
def test_no_two_defaults_clash(window):
    """
    Nothing starts with a key which something else has at the same time.

    """
    shortcuts = window.app().shortcuts
    clashes = {
        (shortcut.identifier, key): identifiers(shortcuts.clashing(shortcut.identifier, key))
        for shortcut in shortcuts.shortcuts()
        if not shortcut.is_fixed
        for key in shortcuts.keys(shortcut.identifier)
    }
    assert not any(clashes.values()), clashes


# -- The panel
# ----------------------------------------------------------------------------------------------------------------------
def buttons_of(panel, identifier):
    """
    Gives the buttons in a row of the Shortcuts panel.

    Args:
        panel: The panel.
        identifier: The shortcut.

    Returns:
        {name, or the text of a key: button}.

    """
    process_events()
    row = panel.findChild(QtWidgets.QWidget, identifier)
    return {
        button.accessibleName() or button.text(): button
        for button in row.findChildren(QtWidgets.QAbstractButton)
    }


# ----------------------------------------------------------------------------------------------------------------------
def test_the_panel_changes_keys(window):
    """
    A key is pressed in the panel, without doing what it does, and works in the window
    at once. One which is taken is only moved when the user agrees.

    """
    app = window.app()
    shortcuts = app.shortcuts
    panel = window.centralWidget().panel_host.open(identifier="shortcuts")
    process_events()
    activate(panel.window())
    move, rotate = "tool.move.toggle", "tool.rotate.toggle"

    buttons_of(panel, move)["W"].click()
    process_events()
    press(panel.window(), "k")
    assert shortcuts.keys(move) == ["k"]
    assert not app.tool("move").is_running()
    assert "K" in buttons_of(panel, move)

    # -- Tab is a key as well, and escape gives up
    buttons_of(panel, move)["Add"].click()
    process_events()
    press(panel.window(), QtCore.Qt.Key_Tab)
    assert shortcuts.keys(move) == ["k", "tab"]
    buttons_of(panel, move)["Add"].click()
    process_events()
    press(panel.window(), QtCore.Qt.Key_Escape)
    assert "Press a key" not in [label.text() for label in panel.findChildren(QtWidgets.QLabel)]
    assert shortcuts.keys(move) == ["k", "tab"]

    # -- Taken by another
    for button, expected in ((panel._refuse_button, ["k", "tab"]), (panel._agree_button, ["e", "tab"])):
        buttons_of(panel, move)["K"].click()
        process_events()
        press(panel.window(), "e")
        assert "Rotate" in panel._message.text()
        assert shortcuts.keys(rotate) == ["e"]
        button.click()
        assert shortcuts.keys(move) == expected
    assert shortcuts.keys(rotate) == []

    # -- Used by the brush while it runs
    buttons_of(panel, rotate)["Add"].click()
    process_events()
    press(panel.window(), "t")
    assert shortcuts.keys(rotate) == ["t"]
    assert "Next mode" in panel._message.text()

    buttons_of(panel, move)["Remove tab"].click()
    assert shortcuts.keys(move) == ["e"]
    buttons_of(panel, move)["Reset"].click()
    assert shortcuts.keys(move) == ["w"]
    assert not buttons_of(panel, move)["Reset"].isEnabled()
    panel._reset_all_button.click()
    assert shortcuts.is_customised(rotate)
    panel._agree_button.click()
    assert shortcuts.keys(rotate) == ["e"]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_panel_can_be_searched(window):
    """
    Every word is looked for in what a shortcut does, where it belongs and its keys.
    What can not be changed has no buttons.

    """
    panel = window.centralWidget().panel_host.open(identifier="shortcuts")
    process_events()
    assert buttons_of(panel, "tool.weight_brush.smooth") == {}
    for text, expected in (
        ("brush mode", {"tool.weight_brush.next_mode", "tool.weight_brush.previous_mode"}),
        ("ctrl+y", {"app.redo"}),
        ("nothing like this", set()),
    ):
        panel._search_field.setText(text)
        panel._search_field.returnPressed.emit()
        process_events()
        shown = {
            shortcut.identifier
            for shortcut in window.app().shortcuts.shortcuts()
            if panel.findChild(QtWidgets.QWidget, shortcut.identifier) is not None
        }
        assert shown == expected


# ----------------------------------------------------------------------------------------------------------------------
def test_the_numbers_are_only_for_domains(window, caplog):
    """
    The keys of the domains can not be changed or given to anything else, whether they
    are chosen, stored from before, or the default of a plugin. With a modifier they
    can.

    """
    shortcuts = window.app().shortcuts
    move = "tool.move.toggle"
    for identifier, key in ((move, "1"), (move, "0"), ("domain.painting", "p")):
        with pytest.raises(ValueError):
            shortcuts.set_keys(identifier, [key])
        with pytest.raises(ValueError):
            shortcuts.give_key(identifier, key)
    shortcuts.set_keys(move, ["ctrl+1"])
    assert shortcuts.keys(move) == ["ctrl+1"]

    preferences.set_preference(
        KEYS_PREFERENCE,
        {move: ["1", "m"], "tool.rotate.toggle": ["2"], "domain.painting": ["p"]},
    )
    assert shortcuts.keys(move) == ["m"]
    assert shortcuts.keys("tool.rotate.toggle") == ["e"]
    assert shortcuts.keys("domain.painting") == ["2"]
    assert not shortcuts.is_customised("domain.painting")
    press(window, "2")
    assert window.centralWidget().domain_bar.active() == "painting"

    shortcuts.register_shortcut(identifier="late", callable_object=print, default_keys=["9", "ctrl+9"])
    assert shortcuts.keys("late") == ["ctrl+9"]
    assert "kept for the domains" in caplog.text

    # -- The panel says why, and has no buttons for a domain
    panel = window.centralWidget().panel_host.open(identifier="shortcuts")
    process_events()
    activate(panel.window())
    assert buttons_of(panel, "domain.painting") == {}
    buttons_of(panel, move)["Add"].click()
    process_events()
    press(panel.window(), "7")
    assert shortcuts.keys(move) == ["m"]
    assert "switch domains" in panel._message.text() and not panel._message.isHidden()


# ----------------------------------------------------------------------------------------------------------------------
BINDABLE = [
    "tool.weight_flood.flood",
    "tool.copy_paste_weights.copy",
    "tool.copy_paste_weights.paste",
    "tool.skin_lerp.set_first",
    "tool.skin_lerp.set_second",
    "tool.skin_lerp.clear",
    "tool.forward_flood.flood",
    "tool.tube_skin.fill_rings",
    "tool.flood_line.add",
    "tool.gradient_stroke.toggle",
    "tool.mirror_weights.all",
    "tool.mirror_weights.selected",
    "tool.move_weights_to_bone.move",
    "tool.bone_limit.apply",
    "tool.optimise_skin.optimise",
    "tool.vertex_locks.lock_selected",
    "tool.vertex_locks.unlock_selected",
    "tool.weight_files.save",
    "tool.weight_files.load",
    "tool.match.match",
    "tool.aim.aim",
    "tool.mirror_transforms.across",
    "tool.mirror_transforms.self",
    "tool.align_axis.align",
    "tool.bone_creation.create",
    "tool.build_chain.toggle",
    "tool.transform_creation.create",
    "tool.duplicate_bones.bone",
    "tool.duplicate_bones.chain",
    "tool.duplicate_mesh.duplicate",
    "tool.live_stream.toggle",
]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", BINDABLE)
def test_tools_can_be_given_keys(window, identifier):
    """
    Each has no key until the user chooses one, which its button then shows. Pressing it
    with nothing selected does no harm.

    """
    app = window.app()
    assert app.shortcuts.keys(identifier) == []
    tool = app.tool(identifier.split(".")[1])
    widget = tool.ui()
    app.shortcuts.set_keys(identifier, ["ctrl+j"])
    if tool.identifier != "skin_lerp":
        shown = [
            button.property("skinned_alive_shortcuts")
            for button in widget.findChildren(QtWidgets.QAbstractButton)
            if "(Ctrl+J)" in button.toolTip().splitlines()[0]
        ]
        assert shown == [[identifier]]
    if identifier in ("tool.weight_files.save", "tool.weight_files.load", "tool.bone_creation.create",
                      "tool.live_stream.toggle"):
        # -- These open a window or a port
        return
    assert app.handle_key("ctrl+j")


# ----------------------------------------------------------------------------------------------------------------------
def test_a_key_can_open_a_dialog(window):
    """
    A key which opens a dialog works from the keyboard, and is not typed into it.

    """
    app = window.app()
    app.shortcuts.set_keys("tool.bone_creation.create", ["j"])
    typed = []

    def accept():
        """
        Reads the name which is offered, and gives up.

        """
        dialog = QtWidgets.QApplication.activeModalWidget()
        typed.extend(field.text() for field in dialog.findChildren(QtWidgets.QLineEdit))
        dialog.reject()

    QtCore.QTimer.singleShot(200, accept)
    press(window, "j")
    assert typed and all(not text.endswith("j") for text in typed)
