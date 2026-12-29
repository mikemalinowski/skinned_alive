"""
Tests for the help which shows while shift is held: finding the pages, the panel, and
when it opens. Also checks every built in page, and that every built in tool has one.
"""
import os
import shutil

import pytest
from Qt import QtCore, QtGui, QtTest, QtWidgets

import skinned_alive
from skinned_alive.application._shortcuts import Shortcuts
from skinned_alive.extensions.domains.base import domain_factory
from skinned_alive.extensions.drawables.plugins.bone_draw.draw_style import available_draw_styles
from skinned_alive.extensions.help import base as help_base
from skinned_alive.extensions.help.base import HelpPages, help_pages
from skinned_alive.extensions.tools.base import tool_factory
from skinned_alive.testing import add_to_stack
from skinned_alive.ui import rich_tool_tips
from skinned_alive.ui.widgets.rich_tool_tip import MarkdownText, RichToolTip, RichToolTipContent, place_beside
from skinned_alive.ui.widgets.supporting import theme
from skinned_alive.ui.widgets.supporting.clip_player import ClipPlayer
from skinned_alive.ui.widgets.viewport_bar import ViewportBar

# -- The largest a built in clip can be, in bytes
LARGEST_CLIP = 3_000_000

# -- The panel never scrolls, so a page has to be short
MOST_WORDS = 120

WEBP = os.path.join(help_base.BUILT_IN_FOLDER, "forward_flood", "clip.webp")

# -- None of the built in pages has one
MP4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "clip.mp4")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def application(monkeypatch):
    """
    Gives the QApplication, with no folders of plugins and no pages found yet.

    """
    monkeypatch.delenv(skinned_alive.constants.PLUGIN_ENVVAR, raising=False)
    monkeypatch.setattr(HelpPages, "instance", None)
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def interface(application):
    """
    Gives the whole interface, shown.

    """
    widget = skinned_alive.SkinnedAliveWidget()
    widget.resize(1000, 900)
    widget.show()
    application.processEvents()
    yield widget
    widget.rich_tool_tips.hide()
    widget.close()
    widget.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def mouse(monkeypatch):
    """
    Gives a function which says which widget the mouse is on, rather than moving the
    real one.

    """
    state = {"widget": None}
    monkeypatch.setattr(QtWidgets.QApplication, "widgetAt", lambda *args: state["widget"])
    return lambda widget: state.update(widget=widget)


# ----------------------------------------------------------------------------------------------------------------------
def write_page(folder, name, text="Some help."):
    """
    Writes a page.

    Args:
        folder: The folder of pages.
        name: The name of the page.
        text: The text.

    Returns:
        The folder of the page.

    """
    page_folder = folder / name
    page_folder.mkdir(parents=True)
    (page_folder / "help.md").write_text(text, encoding="utf-8")
    return page_folder


# ----------------------------------------------------------------------------------------------------------------------
def find(widget, name):
    """
    Finds a button by what it is called.

    Args:
        widget: What to look in.
        name: The accessible name.

    Returns:
        The button.

    """
    return next(
        child
        for child in widget.findChildren(QtWidgets.QWidget)
        if child.accessibleName() == name
    )


# ----------------------------------------------------------------------------------------------------------------------
def wait_until(condition, milliseconds=5000):
    """
    Lets Qt run until something is so.

    Args:
        condition: Says whether it is.
        milliseconds: How long to wait at most.

    Returns:
        Whether it came about.

    """
    timer = QtCore.QElapsedTimer()
    timer.start()
    while not condition() and timer.elapsed() < milliseconds:
        QtTest.QTest.qWait(10)
    return condition()


# -- The built in pages
# ----------------------------------------------------------------------------------------------------------------------
def viewport_pages_used():
    """
    Finds which pages the bar over the viewport asks for, with something of every kind
    in the scene.

    Returns:
        The names of the pages.

    """
    from rendercanvas.offscreen import RenderCanvas

    app = skinned_alive.App()
    mesh, skin = app.scene().add_item("mesh"), app.scene().add_item("skin")
    mesh.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    add_to_stack(mesh=mesh, deformer=skin)
    skin.trait("skin").add_bone(app.scene().add_item("bone"))
    app.scene().add_item("transform")
    viewport = app.add_viewport(canvas=RenderCanvas(size=(100, 100)))
    viewport.sync()
    bar = ViewportBar(viewport=viewport)

    used = set()
    for draw_style in available_draw_styles():
        skinned_alive.preferences.set_preference(
            preference_id="internal.viewport.bones.draw_style",
            value=draw_style.identifier,
        )
        for button in bar.findChildren(QtWidgets.QAbstractButton):
            assert button.property(rich_tool_tips.PAGE), button.accessibleName()
            assert button.property(rich_tool_tips.COLOUR)
            used.add(button.property(rich_tool_tips.PAGE))
    assert bar.property(rich_tool_tips.GOES_BELOW)
    bar.deleteLater()

    # -- Or its shortcuts and undo history are there for the next test
    app.close()
    skinned_alive.undo_stack().clear()
    return used


# ----------------------------------------------------------------------------------------------------------------------
def pages_used():
    """
    Finds which pages the widgets of the tools ask for.

    Returns:
        {tool identifier: the names of the pages its widget asks for}.

    """
    used = {}
    app = skinned_alive.App()
    for domain in domain_factory().domains():
        for tool in app.tools():
            if domain.identifier not in tool.expose_to_domains:
                continue
            widget = tool.ui(domain=domain)
            if widget is None:
                continue
            used.setdefault(tool.identifier, set()).update(
                child.property(rich_tool_tips.PAGE)
                for child in [widget, *widget.findChildren(QtWidgets.QWidget)]
                if child.property(rich_tool_tips.PAGE)
            )
            widget.deleteLater()
    app.close()
    return used


# ----------------------------------------------------------------------------------------------------------------------
def test_every_tool_has_a_page():
    """
    There is a page with the name of each built in tool, which the tool shows. Nothing
    asks for a page which is not there, and there are none which nothing asks for.

    """
    used = set().union(*pages_used().values())
    names = set(help_pages().names())
    assert set(tool_factory().identifiers()) <= used
    used |= viewport_pages_used()
    assert used - names == set()
    assert names - used == set()


# ----------------------------------------------------------------------------------------------------------------------
def test_built_in_pages_are_sound():
    """
    Each page has text which is short enough and has no html, and at least one clip,
    all of which are small and can be played.

    """
    problems = []
    for name in help_pages().names():
        page = help_pages().page(name=name)
        if not page.text:
            problems.append(f"{name} has no text")
        if len(page.text.split()) > MOST_WORDS:
            problems.append(f"{name} is over {MOST_WORDS} words")
        if "<" in page.text:
            problems.append(f"{name} has html")
        if not page.clips:
            problems.append(f"{name} has no clip")
        for clip in page.clips:
            if os.path.getsize(clip) > LARGEST_CLIP:
                problems.append(f"{clip} is too large")
            if clip.endswith(".mp4"):
                continue
            movie = QtGui.QMovie(clip)
            if not movie.isValid() or movie.frameCount() < 2:
                problems.append(f"{clip} is not a video")
    assert not problems, "\n".join(problems)


# -- Finding pages
# ----------------------------------------------------------------------------------------------------------------------
def test_studio_pages(tmp_path, monkeypatch):
    """
    Pages are found in any folder called help, however deep. One with the name of a
    built in page replaces all of it, and the first folder listed wins.

    """
    first, second = tmp_path / "first", tmp_path / "second"
    write_page(folder=first / "help", name="forward_flood", text="# Ours\n\nStudio text.")
    write_page(folder=first / "wing" / "help", name="wing_builder")
    write_page(folder=second / "help", name="wing_builder", text="Not this one.")
    write_page(folder=second / "help", name="_draft")
    write_page(folder=second / "other", name="not_help")
    (second / "help" / "empty").mkdir()
    monkeypatch.setenv(skinned_alive.constants.PLUGIN_ENVVAR, f"{first};{second};{tmp_path / 'missing'};")

    pages = HelpPages()
    page = pages.page(name="forward_flood")
    assert (page.heading, page.text, page.clips) == ("Ours", "Studio text.", ())
    assert page.is_replacement
    assert pages.page(name="wing_builder").text == "Some help."
    assert not pages.page(name="wing_builder").is_replacement
    assert pages.page(name="tube_skin").heading == "Tube Skin"
    for name in ("_draft", "_template", "not_help", "empty"):
        assert not pages.has_page(name=name)
        assert pages.page(name=name) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_pages_follow_their_files(tmp_path, monkeypatch):
    """
    An edit shows at once, and a new page after a reload. One which can not be read is
    the same as one which is not there.

    """
    monkeypatch.setenv(skinned_alive.constants.PLUGIN_ENVVAR, str(tmp_path))
    folder = write_page(folder=tmp_path / "help", name="one", text="\ufeff# Title\nBefore")
    pages = HelpPages()
    assert pages.page(name="one").heading == "Title"

    (folder / "help.md").write_text("After", encoding="utf-8")
    assert (pages.page(name="one").heading, pages.page(name="one").text) == ("", "After")
    for clip in ("clip.webp", "clip.mp4"):
        (folder / clip).write_bytes(b"")
    assert [
        os.path.basename(clip)
        for clip in pages.page(name="one").clips
    ] == ["clip.mp4", "clip.webp"]

    write_page(folder=tmp_path / "help", name="two")
    assert not pages.has_page(name="two")
    pages.reload()
    assert pages.has_page(name="two")

    (folder / "help.md").write_bytes(b"\xff\xfe\x00")
    assert pages.page(name="one") is None


# -- The panel
# ----------------------------------------------------------------------------------------------------------------------
def test_markdown():
    """
    What is bold takes the colour, html is only text, and an image which is too wide is
    made to fit.

    """
    colour = QtGui.QColor("#d070cc")
    text = MarkdownText(
        text="Some **bold** text and <span style='color:red'>html</span>",
        folder="",
        colour=colour,
        width=300,
    )
    assert "<span style" in text.document.toPlainText()

    cursor = QtGui.QTextCursor(text.document)
    cursor.setPosition(text.document.toPlainText().index("bold") + 1)
    bold = cursor.charFormat().foreground().color()
    assert bold == theme.mixed(colour=colour, background=theme.TEXT_STRONG, amount=0.6)
    assert text.width() == 300
    assert text.height() > 10


# ----------------------------------------------------------------------------------------------------------------------
def test_images_fit(tmp_path):
    """
    An image beside the page is found, and is no wider than the text.

    """
    image = QtGui.QImage(800, 400, QtGui.QImage.Format_RGB32)
    image.fill(QtCore.Qt.red)
    assert image.save(str(tmp_path / "wide.png"))
    text = MarkdownText(
        text="![A wide image](wide.png)",
        folder=str(tmp_path),
        colour=QtGui.QColor("white"),
        width=300,
    )
    assert 150 <= text.height() < 200
    assert text.grab().toImage().pixelColor(150, 75) == QtGui.QColor(QtCore.Qt.red)


# ----------------------------------------------------------------------------------------------------------------------
def test_place_beside():
    """
    It goes to the left if there is room, then to the right, below and above. It always
    stays on the screen, and does not cover what it is for while it fits somewhere.

    """
    screen = QtCore.QRect(100, 0, 1000, 800)
    size = QtCore.QSize(300, 400)

    def place(*area, top=0, goes_below=False):
        """
        Finds where it goes.

        Args:
            *area: The x, y, width and height of what not to cover.
            top: Where its top would best be.
            goes_below: Whether to try below first.

        Returns:
            The x and the y.

        """
        point = place_beside(
            size=size,
            area=QtCore.QRect(*area),
            top=top,
            screen=screen,
            gap=8,
            goes_below=goes_below,
        )
        return point.x(), point.y()

    assert place(1000, 100, 50, 300, top=150) == (692, 150)
    assert place(1000, 100, 50, 300, top=700) == (692, 400)
    assert place(110, 100, 50, 300, top=150) == (168, 150)
    assert place(110, 100, 900, 50) == (110, 158)
    assert place(110, 700, 900, 50) == (110, 292)
    assert place(110, 100, 900, 600, top=90) == (100, 90)
    assert place(500, 100, 26, 26, top=100, goes_below=True) == (500, 134)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_panel_never_takes_over():
    """
    It is not given the focus or the mouse, and is only as tall as what it shows.

    """
    panel = RichToolTip()
    flags = panel.windowFlags()
    assert flags & QtCore.Qt.WindowDoesNotAcceptFocus
    assert flags & QtCore.Qt.WindowTransparentForInput
    assert flags & QtCore.Qt.FramelessWindowHint

    colour = QtGui.QColor("#d070cc")
    panel.set_content(RichToolTipContent(title="Short", colour=colour, text="One line."))
    short = panel.height()
    assert short > 40
    panel.set_content(RichToolTipContent(title="Long", colour=colour, text="Many words. " * 60, status="A\nB"))
    assert panel.height() > short + 60
    panel.set_content(RichToolTipContent(title="Clip", colour=colour, text="One line.", clips=(WEBP,)))
    assert panel.height() == short + RichToolTip.CLIP_SIZE.height()
    panel.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_every_page_fits(interface):
    """
    The panel of each widget of every tool has room for all of its text.

    """
    panel = RichToolTip()
    count = 0
    for domain in domain_factory().domains():
        interface.domain_bar.set_active(identifier=domain.identifier)
        for widget in interface.tool_bar.findChildren(QtWidgets.QWidget):
            if not widget.property(rich_tool_tips.PAGE):
                continue
            panel.set_content(interface.rich_tool_tips.content(widget=widget))
            text = panel.findChildren(MarkdownText)[-1]
            bottom = text.mapTo(panel, QtCore.QPoint(0, text.height())).y()
            assert bottom < panel.height(), widget.property(rich_tool_tips.PAGE)
            assert text.y() > 0
            count += 1
    assert count > 50
    panel.deleteLater()


# -- Clips
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", [WEBP, MP4])
def test_a_clip_plays(path):
    """
    A WebP and an MP4 both play, the picture changes, and stopping lets go of the file.

    """
    if path == MP4:
        pytest.importorskip("PySide6.QtMultimedia")
    player = ClipPlayer()
    player.play(paths=[path])
    assert wait_until(lambda: not player.image().isNull())
    first = player.image().copy()
    assert first.width() == (400 if path == MP4 else 832)
    assert wait_until(lambda: player.image() != first)
    assert player.path() == path

    player.stop()
    assert player.path() == ""
    assert player.image().isNull()
    player.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_clip_which_does_not_play(tmp_path):
    """
    The next is played instead, and with none left it says so.

    """
    broken = []
    for name in ("clip.mp4", "clip.gif"):
        (tmp_path / name).write_bytes(b"not a video")
        broken.append(str(tmp_path / name))
    player = ClipPlayer()
    failures = []
    player.failed.connect(lambda: failures.append(True))
    player.play(paths=[*broken, WEBP])
    assert wait_until(lambda: player.path() == WEBP)
    assert not failures

    player.play(paths=broken)
    assert wait_until(lambda: failures)
    assert player.path() == ""
    player.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_without_multimedia(monkeypatch):
    """
    With no QtMultimedia, such as inside another application, the WebP is played.

    """
    import builtins
    real_import = builtins.__import__

    def without(name, *args, **kwargs):
        """
        Imports anything but QtMultimedia.

        Args:
            name: The module.
            *args: Passed on.
            **kwargs: Passed on.

        Returns:
            The module.

        """
        from_list = args[2] if len(args) > 2 else None
        if name == "PySide6" and from_list and "QtMultimedia" in from_list:
            raise ImportError("no QtMultimedia")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without)
    player = ClipPlayer()
    player.play(paths=[MP4, WEBP])
    assert player.path() == WEBP
    player.stop()
    player.deleteLater()


# -- Shortcuts
# ----------------------------------------------------------------------------------------------------------------------
def test_declared_keys_do_nothing():
    """
    A key which was declared can be shown, and is never triggered.

    """
    shortcuts = Shortcuts()
    shortcuts.register_shortcut(identifier="go", callable_object=print, default_keys=["g"], label="Go")
    shortcuts.declare_key(identifier="size", key="shift+b", label="Size", action="hold and drag")
    assert shortcuts.shortcut(identifier="go").label == "Go"
    assert shortcuts.shortcut(identifier="size").action == "hold and drag"
    assert shortcuts.get_registered_callable("shift+b") is None
    assert shortcuts.shortcut(identifier="other") is None


# ----------------------------------------------------------------------------------------------------------------------
def test_every_shortcut_has_a_label(interface):
    """
    Each of them says what it does.

    """
    unnamed = [
        identifier
        for identifier, shortcut in interface.app.shortcuts._registry.items()
        if not shortcut.label
    ]
    assert not unnamed


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "key, names",
    [
        ("b", ("B",)),
        ("ctrl+shift+z", ("Ctrl", "Shift", "Z")),
        ("+", ("+",)),
        ("ctrl++", ("Ctrl", "+")),
    ],
)
def test_key_names(key, names):
    """
    Keys are written as they are on the keyboard.

    """
    assert rich_tool_tips.key_names(key=key) == names


# -- When it opens
# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_shown(interface):
    """
    A button shows its own page, or that of its tool, in the colour of the domain. The
    value and the keys are those in use.

    """
    interface.domain_bar.set_active(identifier="skinning")
    skinning = interface.tool_bar.tool_widgets()
    content = interface.rich_tool_tips.content
    axis = content(widget=find(widget=skinning["forward_flood"], name="Forward Axis"))
    assert (axis.title, axis.value, axis.hint) == ("Forward Axis", "+Y", "Click for a list")
    assert axis.colour == theme.domain_colour(["skinning"])
    assert axis.clips == (os.path.join(help_base.BUILT_IN_FOLDER, "forward_flood_axis", "clip.webp"),)

    # -- A button with no page has that of the tool, with no value of its own
    clear = content(widget=find(widget=skinning["flood_line"], name="Clear Line"))
    assert (clear.title, clear.value, clear.hint, clear.icon_path) == ("Flood Line", "", "", "")
    paste = content(widget=find(widget=skinning["copy_paste_weights"], name="Paste Weights"))
    assert paste.title == "Copy and Paste Weights"
    assert paste.status == "Copied: nothing"

    interface.domain_bar.set_active(identifier="painting")
    brush = interface.tool_bar.tool_widgets()["weight_brush"]
    radius = content(widget=find(widget=brush, name="Radius"))
    assert (radius.title, radius.value) == ("Radius", "2.365")
    assert radius.colour == theme.domain_colour(["painting"])
    row, = radius.key_rows
    assert (row.keys, row.action, row.label) == (("B",), "hold and drag", "Radius")

    # -- As the key is now, and not as it was when the button was made
    interface.app.shortcuts.set_keys("tool.weight_brush.toggle", ["ctrl+p"])
    keys = content(widget=find(widget=brush, name="Brush")).key_rows[0].keys
    assert keys == ("Ctrl", "P")


# ----------------------------------------------------------------------------------------------------------------------
def test_any_widget_can_have_help(interface, tmp_path, monkeypatch):
    """
    One which knows nothing about help only needs the property. Nothing outside the
    interface is shown any.

    """
    monkeypatch.setenv(skinned_alive.constants.PLUGIN_ENVVAR, str(tmp_path))
    write_page(folder=tmp_path / "help", name="my_page")
    help_pages().reload()
    inside = QtWidgets.QPushButton("Anything", interface)
    outside = QtWidgets.QPushButton("Anything")
    for button in (inside, outside):
        button.setProperty("skinned_alive_tooltip", "my_page")
    content = interface.rich_tool_tips.content(widget=inside)
    assert (content.title, content.text, content.colour) == ("My Page", "Some help.", theme.ACCENT)
    assert interface.rich_tool_tips.content(widget=outside) is None
    assert interface.rich_tool_tips.content(widget=interface.canvas) is None

    # -- One which has not been written is passed over
    inside.setProperty("skinned_alive_tooltip", "not_written")
    assert interface.rich_tool_tips.content(widget=inside) is None
    outside.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_holding_shift(interface, mouse):
    """
    It opens beside the tool when shift is pressed, follows the mouse, and goes when
    shift is let go of.

    """
    interface.domain_bar.set_active(identifier="skinning")
    QtWidgets.QApplication.processEvents()
    tool = interface.tool_bar.tool_widgets()["forward_flood"]
    button = find(widget=tool, name="Forward Flood")
    tool_tips, canvas = interface.rich_tool_tips, interface.canvas

    mouse(button)
    QtTest.QTest.keyPress(canvas, QtCore.Qt.Key_Shift)
    panel = tool_tips.panel()
    assert panel.isVisible()
    assert panel.content().title == "Forward Flood"
    area = QtCore.QRect(tool.mapToGlobal(QtCore.QPoint(0, 0)), tool.size())
    assert not panel.geometry().intersects(area)
    assert wait_until(lambda: not panel.clip_player.image().isNull())

    mouse(find(widget=tool, name="Forward Axis"))
    QtWidgets.QApplication.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Leave))
    assert wait_until(lambda: panel.content().title == "Forward Axis")
    assert panel.isVisible()

    # -- Somewhere with no help, and back
    mouse(canvas)
    QtWidgets.QApplication.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Leave))
    assert wait_until(lambda: not panel.isVisible())
    assert panel.clip_player.path() == ""
    mouse(button)
    QtWidgets.QApplication.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Leave))
    assert wait_until(panel.isVisible)

    QtTest.QTest.keyRelease(canvas, QtCore.Qt.Key_Shift)
    assert not panel.isVisible()
    QtWidgets.QApplication.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Leave))
    QtTest.QTest.qWait(30)
    assert not panel.isVisible()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dismissal", ["key", "click", "deactivate"])
def test_what_closes_it(interface, mouse, dismissal):
    """
    Using shift for something else closes it, until shift is pressed again.

    """
    interface.domain_bar.set_active(identifier="skinning")
    tool = interface.tool_bar.tool_widgets()["tube_skin"]
    mouse(tool)
    QtTest.QTest.keyPress(interface.canvas, QtCore.Qt.Key_Shift)
    panel = interface.rich_tool_tips.panel()
    assert panel.isVisible()

    if dismissal == "key":
        QtTest.QTest.keyClick(interface.canvas, QtCore.Qt.Key_X, QtCore.Qt.ShiftModifier)
    elif dismissal == "click":
        QtTest.QTest.mouseClick(tool, QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier)
    else:
        QtWidgets.QApplication.sendEvent(interface, QtCore.QEvent(QtCore.QEvent.WindowDeactivate))
    assert not panel.isVisible()

    QtTest.QTest.keyRelease(interface.canvas, QtCore.Qt.Key_Shift)
    QtTest.QTest.keyPress(interface.canvas, QtCore.Qt.Key_Shift)
    assert panel.isVisible()


# ----------------------------------------------------------------------------------------------------------------------
def test_details(interface, mouse, tmp_path, monkeypatch):
    """
    With ctrl as well it says which page it is, finds one which was just added, and says
    what to call one which is missing.

    """
    monkeypatch.setenv(skinned_alive.constants.PLUGIN_ENVVAR, str(tmp_path))
    interface.domain_bar.set_active(identifier="skinning")
    tool = interface.tool_bar.tool_widgets()["tube_skin"]
    mouse(tool)
    QtTest.QTest.keyPress(interface.canvas, QtCore.Qt.Key_Shift)
    panel = interface.rich_tool_tips.panel()
    assert panel.content().details == ()

    folder = write_page(folder=tmp_path / "help", name="tube_skin")
    QtTest.QTest.keyPress(interface.canvas, QtCore.Qt.Key_Control, QtCore.Qt.ShiftModifier)
    assert panel.content().text == "Some help."
    assert "Page: tube_skin" in panel.content().details
    assert "It replaces the built in page" in panel.content().details

    shutil.rmtree(folder)
    for button in [tool, *tool.findChildren(QtWidgets.QWidget)]:
        button.setProperty("skinned_alive_tooltip", "not_written")
    interface.rich_tool_tips.update()
    assert panel.content().details[0] == "Page: not_written"
    QtTest.QTest.keyRelease(interface.canvas, QtCore.Qt.Key_Control, QtCore.Qt.ShiftModifier)
    assert not panel.isVisible()


# ----------------------------------------------------------------------------------------------------------------------
def test_typing_does_not_open_it(interface, mouse):
    """
    Shift is for capitals while something is being typed.

    """
    interface.domain_bar.set_active(identifier="skinning")
    mouse(interface.tool_bar.tool_widgets()["tube_skin"])
    field = QtWidgets.QLineEdit(interface)
    field.show()
    interface.activateWindow()
    field.setFocus()
    if not wait_until(field.hasFocus, milliseconds=1000):
        pytest.skip("the window could not be made active")
    QtTest.QTest.keyPress(field, QtCore.Qt.Key_Shift)
    assert interface.rich_tool_tips.panel() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_plain_tool_tips(interface, monkeypatch):
    """
    A plain tool tip says that there is more when there is. The rest are left to Qt.

    """
    shown = []
    monkeypatch.setattr(QtWidgets.QToolTip, "showText", lambda *args: shown.append(args[1]))
    interface.domain_bar.set_active(identifier="skinning")
    button = find(widget=interface.tool_bar.tool_widgets()["tube_skin"], name="Tube Skin")
    button.setToolTip("Less < more")

    def ask(widget):
        """
        Asks for the tool tip of a widget.

        Args:
            widget: The widget.

        """
        QtWidgets.QApplication.sendEvent(
            widget,
            QtGui.QHelpEvent(QtCore.QEvent.ToolTip, QtCore.QPoint(1, 1), QtCore.QPoint(1, 1)),
        )

    ask(button)
    text, = shown
    assert "Less &lt; more" in text
    assert rich_tool_tips.MORE in text
    ask(next(iter(interface.domain_bar.buttons().values())))
    assert len(shown) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_it_goes_with_the_interface(application, mouse):
    """
    Closing the interface leaves nothing listening.

    """
    widget = skinned_alive.SkinnedAliveWidget()
    widget.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    other = QtWidgets.QWidget()
    QtTest.QTest.keyClick(other, QtCore.Qt.Key_Shift)
    other.deleteLater()
