"""
Tests for the column of tools, and for the widgets tools give it from ui.
"""
import pytest
from Qt import QtCore, QtWidgets
from rendercanvas.offscreen import RenderCanvas

import skinned_alive
from skinned_alive import constants
from skinned_alive.extensions.domains.base import domain_factory
from skinned_alive.extensions.tools.base import ToolFactory
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme
from skinned_alive.ui.widgets.tool_bar import ToolBar

STUDIO_TOOLS = """
from Qt import QtWidgets

import skinned_alive


class SliderTool(skinned_alive.Tool):
    identifier = "a_slider"
    expose_to_domains = ["creation"]

    def ui(self, domain=None):
        slider = QtWidgets.QSlider()
        slider.setFixedWidth(120)
        return slider


class NoWidgetTool(skinned_alive.Tool):
    identifier = "b_nothing"
    expose_to_domains = ["creation"]


class BrokenTool(skinned_alive.Tool):
    identifier = "c_broken"
    expose_to_domains = ["creation"]

    def ui(self, domain=None):
        raise RuntimeError("broken on purpose")


class LabelTool(skinned_alive.Tool):
    identifier = "d_label"
    expose_to_domains = ["creation"]

    def ui(self, domain=None):
        return QtWidgets.QLabel(domain.label)
"""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def qt_application():
    """
    Gives the QApplication, which widgets need.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def tool_bar(app, qt_application):
    """
    Gives a tool bar for the app, showing no domain yet.

    """
    widget = ToolBar(app=app)
    widget.show()
    yield widget
    widget.close()
    widget.deleteLater()
    delete_widgets(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def delete_widgets(qt_application):
    """
    Deletes the widgets which are waiting for it.

    Args:
        qt_application: The QApplication.

    """
    qt_application.processEvents()
    qt_application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    qt_application.processEvents()


# ----------------------------------------------------------------------------------------------------------------------
def buttons_of(tool_bar, tool):
    """
    Gives the buttons a tool put in the column.

    Args:
        tool_bar: The tool bar.
        tool: The identifier of the tool.

    Returns:
        {label: button}, from the top.

    """
    widget = tool_bar.tool_widgets()[tool]
    containers = [widget] if isinstance(widget, library.BorderedContainer) else [
        container
        for container in widget.findChildren(library.BorderedContainer)
    ]
    return {
        button.accessibleName(): button
        for container in containers
        for button in container.widgets()
    }


# ----------------------------------------------------------------------------------------------------------------------
def test_the_tools_of_each_domain(tool_bar):
    """
    A domain shows the widget of each of its tools, with those which are mainly
    for it first.

    """
    expected = {
        "selection": ["select", "resize_selection", "isolate", "view_focus"],
        "painting": ["weight_brush", "weight_flood"],
        "skinning": [
            "copy_paste_weights",
            "seam_copy",
            "match_sides",
            "skin_lerp",
            "forward_flood",
            "tube_skin",
            "flood_line",
            "gradient_stroke",
            "copy_weights_to_target_vertices",
            "mirror_weights",
            "move_weights_to_bone",
            "bone_limit",
            "optimise_skin",
            "add_all_bones_to_all_skins",
            "smooth_selected",
            "vertex_locks",
            "weight_files",
        ],
        "transformation": ["move", "match", "aim", "mirror_transforms", "align_axis"],
        "creation": [
            "transform_creation",
            "bone_creation",
            "build_chain",
            "duplicate_bones",
            "duplicate_mesh",
            "mid_surface",
            "create_skin",
        ],
        "connection": ["live_stream"],
    }
    assert set(expected) == {domain.identifier for domain in domain_factory().domains()}
    for identifier, wanted in expected.items():
        tool_bar.set_domain(identifier)
        assert list(tool_bar.tool_widgets()) == wanted

    tool_bar.set_domain(None)
    assert tool_bar.tool_widgets() == {}


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["painting", "skinning", None])
def test_a_tool_takes_the_colour_of_the_domain_it_is_in(app, qt_application, identifier):
    """
    The border and the buttons are in the colour of the domain the tool is given,
    or in that of its main one, which is skinning, when it is given none.

    """
    domain = domain_factory().request(identifier) if identifier else None
    widget = app.tool("smooth_selected").ui(domain=domain)
    colour = theme.domain_colour([identifier or "skinning"])
    assert widget.border_colour() == theme.mixed(colour=colour, background=theme.PANEL, amount=0.4)
    assert [button._colour for button in widget.widgets()] == [colour, colour]
    widget.deleteLater()
    delete_widgets(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_column_gives_tools_the_active_domain(app, tool_bar, monkeypatch):
    """
    A tool in two domains changes with the domain which is active.

    """
    domains = ["painting", "skinning"]
    monkeypatch.setattr(type(app.tool("smooth_selected")), "expose_to_domains", domains)
    for identifier in domains:
        tool_bar.set_domain(identifier)
        for button in buttons_of(tool_bar, "smooth_selected").values():
            assert button._colour == theme.domain_colour([identifier])


# ----------------------------------------------------------------------------------------------------------------------
def test_a_tool_decides_what_it_looks_like(tmp_path, monkeypatch, qt_application, caplog):
    """
    The column shows any widget, and is as wide as it needs. A tool with no
    widget is left out, and so is one which fails, with the reason in the log.

    """
    (tmp_path / "studio_tools.py").write_text(STUDIO_TOOLS, encoding="utf-8")
    monkeypatch.setenv(constants.PLUGIN_ENVVAR, str(tmp_path))
    monkeypatch.setattr(ToolFactory, "instance", None)

    widget = skinned_alive.SkinnedAliveWidget()
    widget.resize(1000, 600)
    widget.show()
    qt_application.processEvents()
    assert list(widget.tool_bar.tool_widgets()) == ["select", "resize_selection", "isolate", "view_focus"]
    selection_width = widget.tool_bar.width()
    assert ToolBar.MINIMUM_WIDTH <= selection_width < 120

    widget.domain_bar.buttons()["creation"].click()
    qt_application.processEvents()
    shown = widget.tool_bar.tool_widgets()

    # -- After the built in ones
    assert list(shown)[-2:] == ["a_slider", "d_label"] and "c_broken" not in shown
    assert isinstance(shown["a_slider"], QtWidgets.QSlider)
    assert shown["d_label"].text() == "Creation"
    assert shown["a_slider"].y() < shown["d_label"].y()
    assert widget.tool_bar.width() >= 120
    assert "'c_broken' failed" in caplog.text

    # -- It narrows again, down to its least width when there are no tools
    widget.domain_bar.buttons()["selection"].click()
    qt_application.processEvents()
    assert widget.tool_bar.width() == selection_width
    widget.tool_bar.set_domain(None)
    delete_widgets(qt_application)
    assert widget.tool_bar.tool_widgets() == {}
    assert widget.tool_bar.width() == ToolBar.MINIMUM_WIDTH
    widget.app.close()
    widget.deleteLater()
    delete_widgets(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_black_line_between_tools(tool_bar, qt_application):
    """
    There is a line between each two tools, but not above the first or below the last,
    and none are left behind by another domain.

    """
    for identifier in ("transformation", "painting", "transformation"):
        tool_bar.set_domain(identifier)
        delete_widgets(qt_application)
        widgets = list(tool_bar.tool_widgets().values())
        lines = tool_bar._separators
        assert len(lines) == len(widgets) - 1
        for above, line, below in zip(widgets, lines, widgets[1:]):
            assert above.geometry().bottom() < line.y() < below.y()
            assert line.height() == 1

        image = tool_bar._content.grab().toImage()
        place = lines[0].geometry().center() * image.devicePixelRatio()
        assert image.pixelColor(place).getRgb()[:3] == (0, 0, 0)

    tool_bar.set_domain(None)
    assert tool_bar._separators == []


# ----------------------------------------------------------------------------------------------------------------------
def test_a_button_runs_and_stops_its_tool(app, tool_bar):
    """
    A button is down while its tool runs, however that began, and starting one
    ends another. Changing the domain leaves it running.

    """
    app.add_viewport(canvas=RenderCanvas(size=(200, 200)))
    tool_bar.set_domain("transformation")
    move = buttons_of(tool_bar, "move")["Move"]
    rotate = buttons_of(tool_bar, "move")["Rotate"]
    assert "(W)" in move.toolTip()

    move.click()
    assert app.tool("move").is_running()
    rotate.click()
    assert (move.isChecked(), rotate.isChecked()) == (False, True)
    rotate.click()
    assert not rotate.isChecked()
    app.handle_key("w")
    assert move.isChecked()

    tool_bar.set_domain("painting")
    assert app.tool("move").is_running()
    tool_bar.set_domain("transformation")
    assert buttons_of(tool_bar, "move")["Move"].isChecked()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_button_is_not_down_when_nothing_started(tool_bar):
    """
    With no viewport a brush can not start, so its button comes up again.

    """
    tool_bar.set_domain("painting")
    button = next(
        button
        for button in tool_bar.tool_widgets()["weight_brush"].findChildren(library.ColourButton)
        if button.accessibleName() == "Brush"
    )
    button.click()
    assert not button.isChecked()


# ----------------------------------------------------------------------------------------------------------------------
def test_buttons_let_go_of_the_tools(app, tool_bar, qt_application):
    """
    A button which is gone is no longer connected to its tool.

    """
    signal = app.tool("move").running_changed
    before = len(signal._callables)
    for _ in range(3):
        tool_bar.set_domain("transformation")
        delete_widgets(qt_application)
        assert len(signal._callables) == before + 1
    tool_bar.set_domain(None)
    delete_widgets(qt_application)
    assert len(signal._callables) == before


# ----------------------------------------------------------------------------------------------------------------------
def test_the_choices_of_the_select_tool(app, tool_bar, qt_application):
    """
    One button changes the shape of a drag and another whether it selects hidden
    vertices. Both follow the tool, and let go of it once they are gone.

    """
    tool = app.tool("select")
    listening = len(tool.options_changed._callables)
    tool_bar.set_domain("selection")
    buttons = buttons_of(tool_bar, "select")
    shape, hidden = buttons["Drag Shape"], buttons["Hidden Vertices"]
    assert (shape.active_choice(), hidden.active_choice()) == ("lasso", False)

    shape.click()
    hidden.click()
    assert (tool.region_mode, tool.select_through) == ("box", True)
    assert "box" in shape.toolTip()
    assert "through" in hidden.toolTip()
    shape.click()
    hidden.click()
    assert (tool.region_mode, tool.select_through) == ("lasso", False)

    # -- However they are changed, and when the column is built again
    tool.region_mode = "box"
    tool.select_through = True
    assert (shape.active_choice(), hidden.active_choice()) == ("box", True)
    tool_bar.set_domain("selection")
    buttons = buttons_of(tool_bar, "select")
    assert (buttons["Drag Shape"].active_choice(), buttons["Hidden Vertices"].active_choice()) == ("box", True)

    tool_bar.set_domain(None)
    delete_widgets(qt_application)
    assert len(tool.options_changed._callables) == listening


# ----------------------------------------------------------------------------------------------------------------------
def open_options(button):
    """
    Right-clicks a button.

    Args:
        button: The button.

    Returns:
        The popup with its options.

    """
    button.contextMenuEvent(None)
    return button.parentWidget().findChildren(library.OptionsPopup)[-1]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_options(app, tool_bar):
    """
    A right-click shows the options as they are now, and changing them changes
    the tool.

    """
    tool_bar.set_domain("selection")
    popup = open_options(buttons_of(tool_bar, "select")["Select"])
    popup.findChild(QtWidgets.QComboBox).setCurrentIndex(1)
    popup.findChild(QtWidgets.QCheckBox).click()
    assert app.tool("select").region_mode == "box"
    assert app.tool("select").select_through
    popup.close()

    tool_bar.set_domain("transformation")
    popup = open_options(buttons_of(tool_bar, "move")["Move"])
    works_on, pivot = popup.findChildren(QtWidgets.QComboBox)
    works_on.setCurrentIndex(works_on.findData("vertices"))
    pivot.setCurrentIndex(pivot.findData("last"))
    popup.close()
    rotate = app.tool("rotate")
    assert (rotate.selection_type, rotate.pivot_position.value) == ("vertices", "last")
    popup = open_options(buttons_of(tool_bar, "move")["Rotate"])
    current = [combo_box.currentData() for combo_box in popup.findChildren(QtWidgets.QComboBox)]
    assert current == ["vertices", "last"]
    popup.close()

    # -- Locking has no options
    tool_bar.set_domain("skinning")
    button = buttons_of(tool_bar, "vertex_locks")["Lock Selected"]
    popup_count = len(tool_bar.findChildren(library.OptionsPopup))
    button.contextMenuEvent(None)
    assert len(tool_bar.findChildren(library.OptionsPopup)) == popup_count


# ----------------------------------------------------------------------------------------------------------------------
def test_the_tools_are_aligned_to_the_left(tool_bar, qt_application):
    """
    A tool which is narrower than the column starts at the same place as the others.

    """
    tool_bar.set_domain("skinning")
    qt_application.processEvents()
    shown = list(tool_bar.tool_widgets().values())
    assert len({widget.width() for widget in shown}) > 1
    assert len({widget.x() for widget in shown}) == 1
